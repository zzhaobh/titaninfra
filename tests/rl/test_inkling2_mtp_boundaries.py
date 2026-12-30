"""Check Mini's real three-layer DSpark decoder at packed supervision boundaries."""

import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from titaninfra.speculative.anchors import _select_anchors
from titaninfra.speculative.draft import DetachedDraft, DraftRows, train_draft_step
from titaninfra.speculative.dspark import Inkling2DSparkDecoder, packed_draft_batch

_HIDDEN = 16
_VOCAB = 32
_BLOCK = 8
_WINDOW = 3


def _packed_rows():
    # Two documents, a missing supervised action at row 3, a turn boundary
    # between two active rows (4 and 5), and two packed padding rows. The
    # online recipe stays single-turn; this fixture exercises the lower-level
    # target contract independently of that admission guard.
    return DraftRows(
        labels=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -100, -100]),
        action_mask=torch.tensor([0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.bool),
        document_ids=torch.tensor([0] * 8 + [1] * 4 + [-1] * 2),
        turn_ids=torch.tensor([0] * 5 + [1] * 3 + [0] * 4 + [-1] * 2),
        positions=torch.tensor([*range(8), *range(4), -1, -1]),
        taps=torch.randn(14, 4, _HIDDEN, generator=torch.Generator().manual_seed(877)),
    )


def _select_and_pack(rows, *, limit=4):
    anchors, targets = _select_anchors(rows, device=rows.labels.device, hidden=_HIDDEN, block_size=_BLOCK, limit=limit)
    return (
        anchors,
        targets,
        packed_draft_batch(
            rows.labels,
            rows.action_mask,
            rows.document_ids,
            rows.turn_ids,
            rows.positions,
            rows.taps,
            anchors,
            block_size=_BLOCK,
            prepared_targets=targets,
        ),
    )


@pytest.fixture
def decoder_and_weights():
    # Keep Mini's three local/global/local layers, grouped-query attention,
    # eight slots and Markov recurrence. Only the sizes and window are small.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(614)
        decoder = Inkling2DSparkDecoder(
            {
                "hidden_size": _HIDDEN,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "intermediate_size": 32,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1e6,
                "local_layer_ids": [0, 2],
                "sliding_window_size": _WINDOW,
                "block_size": _BLOCK,
                "max_position_embeddings": 64,
                "markov_rank": 4,
            },
            {
                "vocab_size": _VOCAB,
                "unpadded_vocab_size": _VOCAB,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
            },
        )
        weights = {
            "embed_weight": torch.randn(_VOCAB, _HIDDEN),
            "embed_norm_weight": torch.ones(_HIDDEN),
            "lm_head_weight": torch.randn(_VOCAB, _HIDDEN),
        }
    return decoder, weights


def test_selected_anchors_and_packed_context_follow_mini_not_the_upstream_destination_mask():
    from torchtitan.models.common.mtp import get_mtp_token_counts, roll_mtp_sequence

    rows = _packed_rows()
    anchors, targets, batch = _select_and_pack(rows)
    assert anchors.tolist() == [1, 5, 6, 9]
    assert batch.anchor_ids.tolist() == [2, 6, 7, 10]
    assert batch.anchor_positions.tolist() == [2, 6, 7, 2]
    assert batch.targets.counts.tolist() == [4, 1, 0, 0, 0, 0, 0]

    # Independent explicit prefix oracle, including the mask on the anchor.
    expected = [[], [], [], []]
    for expected_ids, index in zip(expected, anchors.tolist(), strict=True):
        for successor in range(index + 1, min(index + _BLOCK, len(rows.labels))):
            if (
                not rows.action_mask[successor]
                or rows.document_ids[successor] != rows.document_ids[index]
                or rows.turn_ids[successor] != rows.turn_ids[index]
            ):
                break
            expected_ids.append(rows.labels[successor].item())
    assert expected == [[3], [7, 8], [8], [11]]
    assert [
        ids[valid].tolist() for ids, valid in zip(batch.targets.token_ids, batch.targets.valid_mask, strict=True)
    ] == expected
    assert batch.context_positions.tolist() == [
        [-1, -1, -1, -1, -1, 0, 1],
        [-1, 0, 1, 2, 3, 4, 5],
        [0, 1, 2, 3, 4, 5, 6],
        [-1, -1, -1, -1, -1, 0, 1],
    ]
    for index, context, positions in zip(anchors.tolist(), batch.context_taps, batch.context_positions, strict=True):
        position = rows.positions[index].item()
        torch.testing.assert_close(context[positions >= 0], rows.taps[index - position : index + 1], atol=0, rtol=0)
        assert not context[positions < 0].any()

    padding = rows.document_ids < 0
    upstream_counts, _ = get_mtp_token_counts(
        target_mask=rows.action_mask, positions=rows.positions, padding_mask=padding, num_mtp_layers=_BLOCK - 1
    )
    assert torch.all(upstream_counts[1:] >= targets.counts)
    # TorchTitan counts valid shifted endpoints; these jumps land on an
    # active destination even though Mini disallows the intermediate gap
    # (row 2 -> 4) or a turn transition (row 4 -> 5).
    for anchor, depth in ((2, 2), (4, 1)):
        shifted = roll_mtp_sequence(
            rows.action_mask, shift=depth, positions=rows.positions, padding_mask=padding, fill_value=False
        )
        assert shifted[anchor] and not targets.valid_mask[anchor, depth - 1]


def test_three_layers_use_the_exact_local_and_global_context_masks(decoder_and_weights, monkeypatch):
    decoder, weights = decoder_and_weights
    _, _, batch = _select_and_pack(_packed_rows())
    sdpa = F.scaled_dot_product_attention
    observed = []

    def capture(q, k, v, *, attn_mask):
        observed.append(attn_mask.detach().clone())
        return sdpa(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(F, "scaled_dot_product_attention", capture)
    logits = decoder(batch, **weights)
    local_context = (batch.context_positions >= 0) & (
        batch.context_positions >= batch.anchor_positions[:, None] - _WINDOW
    )
    global_context = batch.context_positions >= 0
    assert not torch.equal(local_context, global_context)
    assert len(observed) == 3
    for actual, context in zip(observed, (local_context, global_context, local_context), strict=True):
        assert torch.equal(actual[:, 0, 0, :-_BLOCK], context)
        # All eight block slots use their fixed learned placeholders. Even
        # the invalid candidate positions remain part of native attention.
        assert actual[:, 0, 0, -_BLOCK:].all()
    assert logits.shape == (4, _BLOCK - 1, _VOCAB)
    assert torch.isfinite(logits[batch.targets.valid_mask]).all()


def test_valid_logits_ignore_invalid_labels_padding_future_and_other_document_taps(decoder_and_weights):
    decoder, weights = decoder_and_weights
    rows = _packed_rows()
    anchors, _, baseline = _select_and_pack(rows)
    baseline_logits = decoder(baseline, **weights)

    # This exercises both the post-gather left-pad mask and the invalid
    # label sanitization before the Markov embedding. Using out-of-vocab
    # fillers makes a leaked invalid label fail at the embedding boundary.
    poisoned = replace(
        baseline,
        context_taps=baseline.context_taps.masked_fill((baseline.context_positions < 0)[..., None, None], float("nan")),
        targets=replace(
            baseline.targets,
            token_ids=baseline.targets.token_ids.masked_fill(~baseline.targets.valid_mask, _VOCAB + 7),
        ),
    )
    torch.testing.assert_close(
        decoder(poisoned, **weights)[baseline.targets.valid_mask],
        baseline_logits[baseline.targets.valid_mask],
        atol=0,
        rtol=0,
    )

    # The final anchor is in document 1. The earlier document can change
    # entirely, and later causal rows can be poisoned, without contributing
    # keys to that anchor. Keep the complete batch so widths stay identical.
    taps = rows.taps.clone()
    taps[:8] *= -17
    taps[10:] = float("nan")
    labels = rows.labels.clone()
    labels[~rows.action_mask] = _VOCAB + 7
    changed_anchors, _, changed = _select_and_pack(replace(rows, labels=labels, taps=taps))
    assert torch.equal(changed_anchors, anchors)
    assert torch.equal(changed.context_taps[-1], baseline.context_taps[-1])
    valid = baseline.targets.valid_mask[-1]
    changed_logits = decoder(changed, **weights)
    torch.testing.assert_close(changed_logits[-1, valid], baseline_logits[-1, valid], atol=0, rtol=0)
    # Positive control: changing a visible tap of the same anchor must be
    # detectable. Otherwise a decoder that ignores all context would pass.
    visible = baseline.context_taps.clone()
    visible[-1, -1].mul_(-1)
    perturbed_logits = decoder(replace(baseline, context_taps=visible), **weights)
    assert not torch.allclose(perturbed_logits[-1, valid], baseline_logits[-1, valid])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_private_context_preserves_caller_storage_and_all_decoder_gradients(decoder_and_weights, dtype, monkeypatch):
    from titaninfra.speculative import dspark as inkling2_dspark

    decoder, weights = decoder_and_weights
    _, _, batch = _select_and_pack(_packed_rows())
    padding = (batch.context_positions < 0)[..., None, None]
    # Include a strided caller-owned view and sentinel values in the padding.
    storage = batch.context_taps.to(dtype).masked_fill(padding, float("nan")).transpose(-2, -1).contiguous()
    inputs = storage.transpose(-2, -1).requires_grad_()
    snapshot = inputs.detach().clone()
    version = inputs._version
    batch = replace(batch, context_taps=inputs)

    def reference(value, positions):
        return value.detach().float().masked_fill((positions < 0)[..., None, None], 0)

    def capture():
        decoder.zero_grad(set_to_none=True)
        logits = decoder(batch, **weights)
        valid = batch.targets.valid_mask
        loss = F.cross_entropy(logits[valid], batch.targets.token_ids[valid], reduction="sum")
        loss.backward()
        assert inputs.grad is None
        return {name: p.grad.clone() for name, p in decoder.named_parameters()} | {"logits": logits.detach()}

    with monkeypatch.context() as patch:
        patch.setattr(inkling2_dspark, "_private_context", reference)
        expected = capture()
    observed = capture()
    assert inputs._version == version
    torch.testing.assert_close(inputs, snapshot, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert observed["fuse_weight"].abs().sum() > 0


def test_online_draft_binds_the_resolved_optimizer_before_publication(tmp_path):
    from recipes.inkling2_mini import grpo
    from titaninfra.config.mtp import MTPConfig, resolve_mtp_optimizer
    from titaninfra.speculative.checkpoint import draft_recipe_sha256
    from titaninfra.rl.inkling2_draft_publication import DraftBinding
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft

    config = MTPConfig(raw_model_path=str(tmp_path), lr=7e-6)
    target = grpo.config.train.optimizer
    private = resolve_mtp_optimizer(config, target)
    legacy = OnlineDraft(config)
    online = OnlineDraft(config, optimizer=private)
    assert legacy.receipt(0) == OnlineDraft(config, optimizer=resolve_mtp_optimizer(config, None)).receipt(0)
    assert legacy.identity == draft_recipe_sha256(config)
    assert online.receipt(0)["recipe_sha256"] == draft_recipe_sha256(config, private) != legacy.identity
    assert online.optimizer_config.lr == online.optimizer_config.muon_lr == config.lr

    with pytest.raises(ValueError, match="resolved private optimizer"):
        OnlineDraft(config, optimizer=target)
    # A historical binding must fail before loading raw assets or exporting any decoder tensors.
    with pytest.raises(ValueError, match="recipe differs"):
        DraftBinding(tmp_path, "a" * 64, legacy.identity).export(online, 0)


def test_online_draft_probes_preserve_the_shared_update(decoder_and_weights, monkeypatch, tmp_path):
    from titaninfra.config import MTPConfig
    from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
    from titaninfra.rl.services import inkling2_mtp as service

    decoder, weights = decoder_and_weights
    policy = SimpleNamespace(
        tok_embeddings=SimpleNamespace(weight=torch.nn.Parameter(weights["embed_weight"])),
        embed_norm=SimpleNamespace(weight=torch.nn.Parameter(weights["embed_norm_weight"])),
        lm_head=SimpleNamespace(weight=torch.nn.Parameter(weights["lm_head_weight"])),
    )
    config = MTPConfig(raw_model_path=str(tmp_path), anchor_chunk_size=4)
    online = service.OnlineDraft(config, audit_gradients=True, probe_loss=True)
    shared = DetachedDraft(config)
    monkeypatch.setattr(service.Inkling2DSparkDecoder, "from_raw", staticmethod(lambda path, **kw: deepcopy(decoder)))
    for draft in (online, shared):
        draft.initialize(torch.device("cpu"))

    rows = _packed_rows()
    batch = SimpleNamespace(
        input=torch.arange(rows.labels.numel()),
        labels=rows.labels,
        positions=rows.positions,
        padding_mask=rows.document_ids < 0,
        loss_mask=rows.action_mask,
        advantages=torch.ones_like(rows.labels, dtype=torch.float32),
        generator_logprobs=torch.full(rows.labels.shape, -0.25),
    )
    # The nonfinite score breaks a run of active actions. The new document
    # at position 8 also starts a new single-turn response.
    batch.generator_logprobs[5] = -torch.inf
    active = rows.action_mask.clone()
    active[5] = False
    documents = torch.tensor([1] * 8 + [2] * 4 + [-1] * 2)
    expected = replace(rows, action_mask=active, document_ids=documents, turn_ids=documents)
    taps = [DraftTaps(rows.taps, rows.positions, batch.padding_mask)]
    witnessed = []

    def audit(decoder, optimizer, prepared, **kwargs):
        (actual,) = prepared
        assert actual.taps is rows.taps and actual.labels is rows.labels
        assert torch.equal(actual.action_mask, active)
        assert torch.equal(actual.document_ids, documents) and torch.equal(actual.turn_ids, documents)
        witnessed.append(kwargs["loss_reference"])
        return train_draft_step(decoder, optimizer, prepared, **kwargs)

    # The replay and restore audits inject the step through the service.
    monkeypatch.setattr(service, "train_draft_step", audit)
    result = online.update(policy, [[batch]], taps, expected_version=0)
    baseline = shared.update_rows(policy, lambda: [expected], expected_version=0)
    assert not taps and len(witnessed) == 1 and witnessed[0] is not None
    assert all(result[key] == value for key, value in baseline.items())
    assert set(service.DRAFT_FORWARD_KEYS) <= result.keys()
    assert result["mtp/gradient/fuse_weight/local_sha256"]
    reference = json.loads(result["diagnostics/mtp_loss_reference"])
    assert reference["counts"] == [4, 1, 0, 0, 0, 0, 0]
    assert reference["loss"] == pytest.approx(baseline["mtp/loss"], rel=1e-5)
    assert online.commit(1) == shared.commit(1) == 1
    assert online.receipt(1) == shared.receipt(1)
    actual, expected_state = online.state_dict(), shared.state_dict()
    assert actual.keys() == expected_state.keys() == {"identity", "versions", "decoder", "adamw"}
    for key in ("decoder", "identity", "versions"):
        torch.testing.assert_close(actual[key], expected_state[key], rtol=0, atol=0)
    assert actual["adamw"]["param_groups"] == expected_state["adamw"]["param_groups"]
    torch.testing.assert_close(actual["adamw"]["state"], expected_state["adamw"]["state"], rtol=0, atol=0)
    assert all(layer.weight.grad is None for layer in vars(policy).values())


def test_online_draft_rejects_multiturn_only_for_admitted_responses(monkeypatch, tmp_path):
    from titaninfra.config import MTPConfig
    from titaninfra.models.inkling2_loop import draft_taps
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft
    from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, Turn

    draft = OnlineDraft(MTPConfig(raw_model_path=str(tmp_path)))
    reply = Completion((2,), (-0.25,), "stop", 0, {"role": "assistant", "content": "2"}, "first")
    first = Turn(reply, (1,))
    partial = Turn(replace(reply, finish_reason="length"), (1,))
    last = Turn(replace(reply, request_id="last"), (1, 2, 3))
    kept = Rollout("sample", 0, RolloutStatus.COMPLETED, (first,))
    # An earlier truncated turn excludes the entire response, even if the final turn completed.
    truncated = replace(kept, turns=(partial, last))
    rejected = replace(kept, status=RolloutStatus.ERROR_INFRA, turns=(first, last))
    group = RolloutGroup("group", "sample", (kept, truncated, rejected))
    assert group.candidate_indices == (0,)
    taps = []
    monkeypatch.setattr(draft_taps, "capture_draft_taps", lambda model: nullcontext(taps))
    with draft.capture(object(), [group], expected_version=0) as actual:
        assert actual is taps
    group = replace(group, rollouts=(kept, replace(kept, turns=(first, last)), rejected))
    assert group.candidate_indices == (0, 1)
    with pytest.raises(ValueError, match="exactly one turn"):
        with draft.capture(object(), [group], expected_version=0):
            pytest.fail("an admitted multi-turn response must fail before capture")
