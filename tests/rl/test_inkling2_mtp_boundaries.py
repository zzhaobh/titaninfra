"""Check Mini's real three-layer DSpark decoder at packed supervision boundaries."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from titaninfra.rl.inkling2_draft_step import DraftRows, _select_anchors
from titaninfra.rl.inkling2_dspark import Inkling2DSparkDecoder, packed_draft_batch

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
    from titaninfra.rl import inkling2_dspark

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
