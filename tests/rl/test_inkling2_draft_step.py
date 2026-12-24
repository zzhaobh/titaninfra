from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from titaninfra.rl import inkling2_draft_step, inkling2_dspark
from titaninfra.rl.inkling2_draft_step import DraftRows, train_draft_step


class _Decoder(nn.Module):
    block_size = 5
    hidden = 2

    def __init__(self):
        super().__init__()
        self.score = nn.Parameter(torch.tensor(0.25))
        self.seen = []

    def forward(self, batch, **target_weights):
        assert not batch.context_taps.requires_grad
        assert all(not weight.requires_grad for weight in target_weights.values())
        self.seen.append(batch.anchor_ids.tolist())
        logits = torch.stack((self.score, self.score * 0))
        return logits.expand(batch.targets.token_ids.shape + (2,))


def _rows(labels, turns):
    return DraftRows(
        torch.tensor(labels),
        torch.full((len(labels),), True),
        torch.zeros(len(labels), dtype=torch.long),
        torch.tensor(turns),
        torch.arange(len(labels)),
        torch.zeros(len(labels), 4, 2, requires_grad=True),
    )


def _args(**config_overrides):
    config = dict(anchors_per_microbatch=3, anchor_chunk_size=1, mtp_scale=0.3, max_grad_norm=10.0)
    return dict(
        embed_weight=nn.Parameter(torch.ones(2, 2)),
        embed_norm_weight=nn.Parameter(torch.ones(2)),
        lm_head_weight=nn.Parameter(torch.ones(2, 2)),
        config=SimpleNamespace(**(config | config_overrides)),
    )


def test_chunked_step_reuses_selected_targets_and_fixed_scale(monkeypatch):
    decoder = _Decoder()
    optimizer = torch.optim.SGD(decoder.parameters(), lr=1.0)
    args = _args()
    rows = [_rows([0, 0, 1, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1, 1, 1]), _rows([0, 0], [0, 0])]
    build = inkling2_draft_step.build_draft_targets
    built = []

    def prepare(*args, **kwargs):
        built.append(args[0])
        return build(*args, **kwargs)

    def reject_rebuild(*args, **kwargs):
        pytest.fail("anchor chunks must reuse the prepared supervision")

    monkeypatch.setattr(inkling2_draft_step, "build_draft_targets", prepare)
    monkeypatch.setattr(inkling2_dspark, "build_draft_targets", reject_rebuild)
    score = decoder.score.detach().clone().requires_grad_()
    zero, one = -F.log_softmax(torch.stack((score, score * 0)), dim=0)
    # Selected rows in the first microbatch are 0, 2 and 6. The second adds row 0.
    means = [zero, one, zero, zero * 0]
    objective = args["config"].mtp_scale * sum(means) / 4
    objective.backward()

    metrics = train_draft_step(decoder, optimizer, rows, **args)

    assert len(built) == len(rows)
    assert all(labels is row.labels for labels, row in zip(built, rows, strict=True))
    assert decoder.seen == [[0], [1], [1], [0]]
    assert metrics["mtp/updated"] == 1
    assert metrics["mtp/loss"] == pytest.approx(objective.item())
    assert metrics["mtp/grad_norm"] == pytest.approx(score.grad.abs().item())
    for i, (count, eligible, mean) in enumerate(zip([4, 1, 1, 0], [7, 4, 2, 0], means, strict=True), start=1):
        assert metrics[f"mtp/depth-{i}/count"] == count
        assert metrics[f"mtp/depth-{i}/eligible_count"] == eligible
        assert metrics[f"mtp/depth-{i}/anchor_coverage"] == pytest.approx(count / eligible if eligible else 0)
        assert metrics[f"mtp/depth-{i}/loss/mean"] == pytest.approx(mean.item())
    torch.testing.assert_close(decoder.score, score - score.grad)
    assert all(row.taps.grad is None for row in rows)
    assert all(args[key].grad is None for key in ("embed_weight", "embed_norm_weight", "lm_head_weight"))


@pytest.mark.parametrize(("scale", "chunk"), [(0.3, 1), (0.1, 4)])
def test_mini_step_matches_torchtitan_mtp_loss_and_gradients(scale, chunk):
    """Compare the detached CE branch to upstream, including an empty seventh depth."""
    from torchtitan.components.loss import IGNORE_INDEX
    from torchtitan.models.common.mtp import MTPCrossEntropyLoss

    from titaninfra.config import Inkling2MTPConfig

    class DepthDecoder(nn.Module):
        block_size = 8
        hidden = 2

        def __init__(self):
            super().__init__()
            self.scores = nn.Parameter(torch.arange(14, dtype=torch.float32).sin().view(7, 2))

        def forward(self, batch, **target_weights):
            return self.scores.expand(batch.anchor_ids.numel(), -1, -1)

    decoder = DepthDecoder()
    optimizer = torch.optim.SGD(decoder.parameters(), lr=1.0)
    rows = [_rows([1, 0, 1, 0, 1, 0, 0], [0] * 7), _rows([0, 1, 1], [0] * 3)]
    args = _args()
    args["config"] = Inkling2MTPConfig(
        raw_model_path="/models/Mini-raw", mtp_scale=scale, anchors_per_microbatch=8, anchor_chunk_size=chunk
    )
    # Shift independently of the Mini target builder within each original
    # action row. Ignore the main term to isolate the auxiliary CE objective.
    reference = decoder.scores.detach().clone().requires_grad_()
    n = sum(len(row.labels) for row in rows)
    labels = [torch.full((n,), IGNORE_INDEX)]
    for depth in range(1, 8):
        labels.append(
            torch.cat([F.pad(row.labels[depth:], (0, min(len(row.labels), depth)), value=IGNORE_INDEX) for row in rows])
        )
    counts = torch.stack([(label != IGNORE_INDEX).sum() for label in labels])
    assert counts.tolist() == [0, 8, 6, 4, 3, 2, 1, 0]
    predictions = (reference.new_zeros((n, 2)), *(score.expand(n, -1) for score in reference))
    recipe = MTPCrossEntropyLoss.Config() if scale == 0.3 else MTPCrossEntropyLoss.Config(mtp_scale=scale)
    expected, _ = recipe.build()(predictions, tuple(labels), counts)
    expected.backward()

    actual = train_draft_step(decoder, optimizer, rows, **args)
    for depth in range(1, 8):
        key = f"mtp/depth-{depth}"
        assert actual[f"{key}/count"] == counts[depth].item()
        # TorchTitan 0.5.0 reports only the combined objective.
        depth_sum = F.cross_entropy(
            predictions[depth].detach(), labels[depth], ignore_index=IGNORE_INDEX, reduction="sum"
        )
        mean = depth_sum / counts[depth].clamp_min(1)
        assert actual[f"{key}/loss/mean"] == pytest.approx(mean.item(), abs=1e-6)
    assert actual["mtp/loss"] == pytest.approx(expected.item(), abs=1e-7)
    assert actual["mtp/clip_coefficient"] == 1
    torch.testing.assert_close(decoder.scores.grad, reference.grad, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(decoder.scores, reference - reference.grad, rtol=1e-6, atol=1e-7)
    assert torch.count_nonzero(decoder.scores.grad[-1]) == 0


def test_globally_empty_leaves_optimizer_and_existing_grad_untouched():
    decoder = _Decoder()
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=0.1)
    decoder.score.grad = torch.tensor(4.0)
    before = decoder.score.detach().clone()

    truncated = _rows([0, 1, 0, 1], [0, 0, 0, 0])
    # The upstream admission policy masks the entire truncated completion.
    truncated = replace(truncated, action_mask=torch.zeros_like(truncated.action_mask))
    metrics = train_draft_step(decoder, optimizer, [_rows([0, 1], [0, 1]), truncated], **_args())

    assert metrics["mtp/updated"] == 0
    assert metrics["mtp/loss"] == 0
    for depth in range(1, decoder.block_size):
        assert metrics[f"mtp/depth-{depth}/count"] == 0
        assert metrics[f"mtp/depth-{depth}/eligible_count"] == 0
        assert metrics[f"mtp/depth-{depth}/anchor_coverage"] == 0
    assert optimizer.state == {}
    assert decoder.score.grad.item() == 4.0
    assert torch.equal(decoder.score, before)
    assert not decoder.seen


@pytest.mark.parametrize("alias", [False, True])
def test_rejects_shared_target_weight_in_draft_optimizer(alias):
    decoder = _Decoder()
    args = _args()
    if alias:
        args["embed_weight"] = nn.Parameter(decoder.score.detach())
        params = [decoder.score]
        match = "share storage"
    else:
        params = [decoder.score, args["embed_weight"]]
        match = "own exactly"

    with pytest.raises(ValueError, match=match):
        train_draft_step(decoder, torch.optim.SGD(params, lr=0.1), [], **args)


@pytest.mark.parametrize("per_document", [None, 1])
def test_empty_rank_reduces_remote_gradients_and_steps(monkeypatch, per_document):
    decoder = _Decoder()
    optimizer = torch.optim.SGD(decoder.parameters(), lr=0.1)
    group = object()
    calls = []

    def all_reduce(value, *, op, group):
        assert group is expected_group
        calls.append((value.ndim, op))
        if op == torch.distributed.ReduceOp.MAX:
            assert value.item() == 0
        elif value.ndim == 0:
            assert value.item() == 0
            value.fill_(4.0)
        elif value.dtype == torch.long:
            assert value.tolist() == [[0] * 4, [0] * 4]
            # Synthetic remote totals span depths with and without eligible anchors.
            value.copy_(torch.tensor([[3, 2, 1, 0], [9, 6, 3, 0]]))
        else:
            value[0] = 9

    expected_group = group
    monkeypatch.setattr(inkling2_draft_step.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(inkling2_draft_step.dist, "get_world_size", lambda supplied: 2 if supplied is group else 0)
    monkeypatch.setattr(inkling2_draft_step.dist, "all_reduce", all_reduce)

    metrics = train_draft_step(
        decoder, optimizer, [], group=group, **_args(max_grad_norm=1.0, anchors_per_document=per_document)
    )

    assert len(calls) == 5
    assert metrics["mtp/updated"] == 1
    assert metrics["mtp/depth-1/count"] == 3
    assert metrics["mtp/depth-1/eligible_count"] == 9
    assert metrics["mtp/depth-1/anchor_coverage"] == pytest.approx(1 / 3)
    assert metrics["mtp/depth-2/eligible_count"] == 6
    assert metrics["mtp/depth-2/anchor_coverage"] == pytest.approx(1 / 3)
    assert metrics["mtp/depth-4/anchor_coverage"] == 0
    assert metrics["mtp/depth-1/loss/mean"] == 3.0
    assert metrics["mtp/loss"] == pytest.approx(0.225)
    assert metrics["mtp/grad_norm"] == 2.0
    assert decoder.score.item() == pytest.approx(0.15)


@pytest.mark.parametrize(("per_document", "expected"), [(1, [1, 7]), (2, [0, 3, 6, 8])])
def test_document_selection_uses_independent_midpoints_and_endpoints(per_document, expected):
    from dataclasses import replace

    rows = replace(
        _rows([0] * 11, [0] * 11),
        document_ids=torch.tensor([0] * 5 + [-1] + [1] * 4 + [2]),
        positions=torch.tensor([0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 0]),
        action_mask=torch.tensor([True] * 5 + [False] + [True] * 5),
    )
    anchors, targets = inkling2_draft_step._select_anchors(
        rows, device=torch.device("cpu"), hidden=2, block_size=5, limit=4, per_document=per_document
    )
    assert anchors.tolist() == expected
    assert targets.counts.tolist() == [7, 5, 3, 1]


def test_packed_document_selection_rejects_cap_overflow_before_optimizer_step():
    from dataclasses import replace

    rows = replace(
        _rows([0] * 8, [0] * 8),
        document_ids=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        positions=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
    )
    decoder = _Decoder()
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=0.1)
    before = decoder.score.detach().clone()

    with pytest.raises(ValueError, match="needs 4 anchors, exceeding anchors_per_microbatch=3"):
        train_draft_step(decoder, optimizer, [rows], **_args(anchors_per_document=2))
    assert not optimizer.state
    assert torch.equal(decoder.score, before)

    metrics = train_draft_step(decoder, optimizer, [rows], **_args(anchors_per_document=2, anchors_per_microbatch=4))
    assert metrics["mtp/updated"] == 1
    assert [metrics[f"mtp/depth-{depth}/count"] for depth in range(1, 5)] == [4, 2, 2, 0]
    assert [metrics[f"mtp/depth-{depth}/eligible_count"] for depth in range(1, 5)] == [6, 4, 2, 0]


def test_per_document_selection_with_no_eligible_anchors_is_empty():
    rows = _rows([0, 1], [0, 1])
    anchors, targets = inkling2_draft_step._select_anchors(
        rows, device=torch.device("cpu"), hidden=2, block_size=5, limit=4, per_document=1
    )
    assert not anchors.numel()
    assert not targets.counts.any()


def test_observing_the_draft_matches_the_masked_loss_without_changing_an_update():
    from titaninfra.monitoring.mtp_loss import draft_loss_scalar
    from titaninfra.rl.diagnostics.draft_loss import DraftLossReference

    baseline, audited = _Decoder(), _Decoder()
    rows = [_rows([0, 1, 1, 0, 0, 1], [0] * 6)]
    reference = DraftLossReference()

    def step(model, observer):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        metrics = train_draft_step(model, optimizer, rows, **_args(), loss_reference=observer)
        return metrics, optimizer.state[model.score]

    expected, before = step(baseline, None)
    observed, after = step(audited, reference)
    witness = reference.finish(depths=4, scale=0.3, device="cpu")
    assert witness["loss"] == pytest.approx(draft_loss_scalar(observed), rel=2e-6)
    assert observed == expected and len(set(witness["counts"])) > 1
    assert torch.equal(baseline.score.grad, audited.score.grad)
    assert torch.equal(baseline.score, audited.score)
    for name in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(before[name], after[name])


def test_strict_gradient_receipts_do_not_change_the_update():
    plain, traced = _Decoder(), _Decoder()
    rows = [_rows([0, 1, 1, 0, 0, 1], [0] * 6)]
    before = plain.score.detach().clone()

    def step(model, *names):
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        return train_draft_step(model, optimizer, rows, **_args(max_grad_norm=1e-5), gradient_probes=names)

    expected = step(plain)
    observed = step(traced, "score")
    assert 0 < expected["mtp/clip_coefficient"] < 1
    assert {k: v for k, v in observed.items() if not k.startswith("mtp/gradient/")} == expected
    assert torch.equal(plain.score, traced.score) and not torch.equal(before, traced.score)
    local = observed["mtp/gradient/score/local_sha256"]
    assert len(local) == 64 and observed["mtp/gradient/score/sum_sha256"] == local
    assert observed["mtp/gradient/score/clipped_sha256"] == inkling2_draft_step._gradient_digest(plain.score.grad)
    assert observed["mtp/gradient/score/clipped_sha256"] != local
    with pytest.raises(ValueError, match="all requested draft gradient probes"):
        step(traced, "missing")


def test_measured_post_clip_norm_matches_gradient_without_changing_update():
    reference, audited = _Decoder(), _Decoder()
    rows = [_rows([0, 1, 1, 0, 0, 1], [0] * 6)]

    def step(model, audit):
        return train_draft_step(
            model,
            torch.optim.SGD(model.parameters(), lr=1.0),
            rows,
            **_args(max_grad_norm=1e-5),
            audit_post_clip_norm=audit,
        )

    ordinary = step(reference, False)
    evidence = step(audited, True)
    assert "mtp/post_clip_grad_norm" not in ordinary
    assert evidence.pop("mtp/post_clip_grad_norm") == pytest.approx(audited.score.grad.double().norm().item())
    assert evidence.pop("mtp/post_clip_grad_tensors") == 1
    assert evidence == ordinary
    assert torch.equal(reference.score, audited.score)


def test_empty_rank_records_local_zero_before_sum_and_averaging(monkeypatch):
    dist = inkling2_draft_step.dist
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)

    def contribute(tensor, *, op, group):
        if op == dist.ReduceOp.SUM:
            tensor.fill_(4)

    monkeypatch.setattr(dist, "all_reduce", contribute)
    module = _Decoder()
    optimizer = torch.optim.SGD(module.parameters(), lr=1.0)
    metrics = train_draft_step(module, optimizer, [], gradient_probes=("score",), **_args())
    for stage, value in (("local", 0.0), ("sum", 4.0), ("clipped", 2.0)):
        assert metrics[f"mtp/gradient/score/{stage}_sha256"] == inkling2_draft_step._gradient_digest(
            torch.tensor(value)
        )


def test_64_anchor_step_keeps_exact_counts_and_private_gradients():
    decoder = _Decoder()
    optimizer = torch.optim.SGD(decoder.parameters(), lr=0.1)
    args = _args(anchors_per_microbatch=64, anchor_chunk_size=32)
    rows = _rows([0] * 66, [0] * 66)
    before = {key: args[key].clone() for key in ("embed_weight", "embed_norm_weight", "lm_head_weight")}
    metrics = train_draft_step(decoder, optimizer, [rows], **args)

    assert metrics["mtp/updated"] == 1
    assert [len(chunk) for chunk in decoder.seen] == [32, 32]
    # There are 65 eligible anchors. Uniform endpoints choose 0..62 and 64.
    assert [metrics[f"mtp/depth-{depth}/count"] for depth in range(1, 5)] == [64, 63, 63, 62]
    assert [metrics[f"mtp/depth-{depth}/eligible_count"] for depth in range(1, 5)] == [65, 64, 63, 62]
    assert decoder.score.grad is not None and decoder.score.grad.abs().item() > 0
    assert decoder.score.item() != 0.25
    assert rows.taps.grad is None
    for key, original in before.items():
        assert args[key].grad is None
        assert torch.equal(original, args[key])


@pytest.mark.parametrize(("limit", "chunk"), [(65, 4), (64, 33), (True, 1), (64, 1.0)])
def test_draft_kernel_rejects_out_of_bounds_even_without_pydantic(limit, chunk):
    decoder = _Decoder()
    optimizer = torch.optim.SGD(decoder.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="invalid DSpark step configuration"):
        train_draft_step(decoder, optimizer, [], **_args(anchors_per_microbatch=limit, anchor_chunk_size=chunk))
    assert not decoder.seen and decoder.score.grad is None
