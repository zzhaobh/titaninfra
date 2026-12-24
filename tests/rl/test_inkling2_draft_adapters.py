"""Parity at the production GRPO and shifted Grain draft entry points."""

from types import SimpleNamespace

import torch
from torch import nn

from titaninfra.config import Inkling2MTPConfig
from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
from titaninfra.rl.inkling2_draft_step import _select_anchors, train_draft_step
from titaninfra.rl.inkling2_sft_draft import sft_draft_rows
from titaninfra.rl.services.inkling2_mtp import _draft_rows

_EOS = 200006


class _PrivateHead(nn.Module):
    hidden = 2304
    block_size = 8

    def __init__(self):
        super().__init__()
        self.score = nn.Parameter(torch.linspace(0.125, 0.25, self.block_size - 1))
        basis = torch.zeros(_EOS + 1)
        basis[1:11] = torch.linspace(-1, 1, 10)
        basis[_EOS] = 0.75
        self.register_buffer("basis", basis)

    def forward(self, batch, *, embed_weight, embed_norm_weight, lm_head_weight):
        assert not batch.context_taps.requires_grad
        assert not any(weight.requires_grad for weight in (embed_weight, embed_norm_weight, lm_head_weight))
        context = batch.context_taps[:, -1, 0, 0].float()
        return (1 + context[:, None, None]) * self.score[None, :, None] * self.basis


def test_shared_single_turn_draft_rows_select_and_update_identically():
    # Shifted labels share a physical row. The prompt label is ignored,
    # offset 4 is unsupervised and offset 5 has no finite
    # behavior score. The native EOS is the final supervised label.
    labels = torch.tensor([-100, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, _EOS, -100])
    positions = torch.tensor([*range(14), -1])
    padding = positions < 0
    backbone = nn.Parameter(torch.arange(labels.numel(), dtype=torch.bfloat16).view(-1, 1, 1) / 16)
    features = backbone.detach().masked_fill(padding[:, None, None], 0).expand(-1, 4, 2304)
    tap = DraftTaps(features, positions.clone(), padding.clone())
    loss_mask = labels >= 0
    loss_mask[4] = False
    behavior = torch.full((labels.numel(),), -0.5)
    behavior[5] = float("nan")
    batch = SimpleNamespace(
        labels=labels,
        positions=positions,
        padding_mask=padding,
        loss_mask=loss_mask,
        generator_logprobs=behavior,
    )
    binary_weights = torch.tensor([0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    sft = sft_draft_rows(
        labels=labels,
        positions=positions,
        padding_mask=padding,
        taps=tap,
        loss_weights=binary_weights,
        single_turn=True,
    )
    rl = _draft_rows(batch, tap)
    for field in ("labels", "document_ids", "turn_ids", "positions", "action_mask"):
        assert torch.equal(getattr(rl, field), getattr(sft, field)), field
    assert rl.taps is sft.taps is tap.features

    options = dict(device=labels.device, hidden=2304, block_size=8, limit=12)
    rl_anchors, rl_targets = _select_anchors(rl, **options)
    sft_anchors, sft_targets = _select_anchors(sft, **options)
    assert rl_anchors.tolist() == sft_anchors.tolist() == [1, 2, 6, 7, 8, 9, 10, 11, 12]
    assert torch.equal(rl_targets.valid_mask, sft_targets.valid_mask)
    assert torch.equal(rl_targets.token_ids, sft_targets.token_ids)
    assert rl_targets.counts.tolist() == sft_targets.counts.tolist() == [9, 7, 5, 4, 3, 2, 1]
    assert rl_targets.token_ids[1, rl_targets.valid_mask[1]].tolist() == [2, 3]
    assert rl_targets.token_ids[6].tolist() == [7, 8, 9, 10, 1, 2, _EOS]
    assert not rl_targets.valid_mask[[3, 4, 5, 13, 14]].any()
    # Without the equivalent binary filter, SFT would supervise the label
    # whose behavior evidence GRPO excludes. This is an intentional difference.
    unfiltered = sft_draft_rows(
        labels=labels,
        positions=positions,
        padding_mask=padding,
        taps=tap,
        loss_weights=loss_mask,
        single_turn=True,
    )
    assert (rl.action_mask != unfiltered.action_mask).nonzero().flatten().tolist() == [5]

    config = Inkling2MTPConfig(raw_model_path="/models/Mini", anchors_per_microbatch=12, anchor_chunk_size=2)
    shared = {key: nn.Parameter(torch.ones(2)) for key in ("embed_weight", "embed_norm_weight", "lm_head_weight")}
    heads = [_PrivateHead(), _PrivateHead()]
    optimizers = [
        torch.optim.AdamW(
            h.parameters(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            weight_decay=config.weight_decay,
            foreach=False,
            fused=False,
        )
        for h in heads
    ]
    initial = heads[0].score.detach().clone()
    metrics = [
        train_draft_step(head, optimizer, [rows], config=config, **shared)
        for head, optimizer, rows in zip(heads, optimizers, (rl, sft), strict=True)
    ]
    assert metrics[0] == metrics[1]
    assert metrics[0]["mtp/updated"] == 1 and metrics[0]["mtp/loss"] > 0
    assert torch.equal(heads[0].score.grad, heads[1].score.grad)
    assert torch.count_nonzero(heads[0].score.grad) == 7
    assert torch.equal(heads[0].score, heads[1].score) and not torch.equal(heads[0].score, initial)
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(optimizers[0].state[heads[0].score][key], optimizers[1].state[heads[1].score][key])
    assert optimizers[0].state[heads[0].score]["step"].item() == 1
    assert backbone.grad is None and all(parameter.grad is None for parameter in shared.values())


def test_packed_anchor_counts_keep_original_causal_context_for_markov_head():
    from torchtitan.models.common.mtp import get_mtp_token_counts

    from titaninfra.rl.inkling2_dspark import Inkling2DSparkDecoder, packed_draft_batch

    labels = torch.tensor([-100, 11, 12, 13, 14, 15, -100, 21, 22, 23, -100])
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, -1])
    padding = positions < 0
    active = labels >= 0
    active[2] = False
    features = torch.arange(1, len(labels) + 1, dtype=torch.bfloat16)[:, None, None]
    features = features.masked_fill(padding[:, None, None], 0).expand(-1, 4, 2304)
    rows = sft_draft_rows(
        labels=labels,
        positions=positions,
        padding_mask=padding,
        taps=DraftTaps(features, positions, padding),
        loss_weights=active,
        single_turn=True,
    )
    upstream_loss, upstream_routing = get_mtp_token_counts(
        target_mask=active, positions=positions, padding_mask=padding, num_mtp_layers=7
    )
    assert upstream_loss.tolist() == [7, 7, 5, 4, 2, 1, 0, 0]
    assert upstream_routing.tolist() == [10, 8, 6, 4, 2, 1, 0, 0]

    anchors, eligible = _select_anchors(rows, device=labels.device, hidden=2304, block_size=8, limit=2)
    assert eligible.counts.tolist() == [4, 2, 0, 0, 0, 0, 0]
    assert anchors.tolist() == [3, 8]
    batch = packed_draft_batch(
        rows.labels,
        rows.action_mask,
        rows.document_ids,
        rows.turn_ids,
        rows.positions,
        rows.taps,
        anchors,
        block_size=8,
        prepared_targets=eligible,
    )
    assert batch.anchor_ids.tolist() == [13, 22]
    assert batch.anchor_positions.tolist() == [4, 3]
    assert batch.targets.counts.tolist() == [2, 1, 0, 0, 0, 0, 0]
    assert batch.targets.token_ids[0, batch.targets.valid_mask[0]].tolist() == [14, 15]
    assert batch.targets.token_ids[1, batch.targets.valid_mask[1]].tolist() == [23]
    assert batch.context_positions.tolist() == [[0, 1, 2, 3], [-1, 0, 1, 2]]
    # The masked label at physical row 2 still has a causal backbone tap.
    # The shorter prefix starts in the second document, never in the first.
    expected = torch.stack((features[:4], torch.cat((torch.zeros_like(features[:1]), features[6:9]))))
    assert torch.equal(batch.context_taps, expected)

    # Use the real decoder-to-Markov interface with no draft transformer layers.
    decoder = Inkling2DSparkDecoder(
        {
            "hidden_size": 2304,
            "block_size": 8,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5,
            "num_hidden_layers": 0,
            "markov_rank": 2,
        },
        {"rms_norm_eps": 1e-5, "unpadded_vocab_size": 32, "vocab_size": 32, "final_logit_softcapping": 30.0},
    )
    seen = []

    def capture_tail(_module, inputs):
        seen.append(inputs[1].detach())

    with decoder.markov_head.register_forward_pre_hook(capture_tail), torch.no_grad():
        logits = decoder(
            batch,
            embed_weight=torch.ones(32, 2304),
            embed_norm_weight=torch.ones(2304),
            lm_head_weight=torch.ones(32, 2304),
        )
    assert logits.shape == (2, 7, 32)
    assert len(seen) == 1 and torch.equal(seen[0], features[[3, 8]].float())
