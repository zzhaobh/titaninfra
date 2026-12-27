"""Contract tests for ``titaninfra.rl.diagnostics.loss_observer.LogprobULPObserver``.

The observer is a compositional wrapper over the upstream trainer loss
(``engine.loss_fn``): it forwards to the inner loss verbatim — the original
loss and metrics objects come back unchanged — and additionally recomputes
the per-token trainer logprobs under ``torch.no_grad()`` with the upstream
DAPO vocabulary, temperature and TP group. Observation reuses the loss
logits and skips the entropy calculation.

Contract pinned here:

* per call, one detached ``(trainer_logprobs, generator_logprobs,
  effective_mask)`` stash is recorded, where
  ``effective_mask = loss_mask & isfinite(generator_logprobs)``;
* ``drain()`` concatenates every stashed microbatch of the current step and
  runs :func:`titaninfra.rl.diagnostics.logprob_ulp.logprob_ulp_metrics` once, producing
  rank-local full-step exact quantiles — never an average of per-microbatch
  quantiles;
* failures are loud: draining without any observation, non-2D logits,
  shape mismatches and missing loss inputs all raise instead of fabricating
  a manifest.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics
from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver

_VOCAB = 11


class _FakeInnerLoss:
    """Minimal stand-in for the upstream DAPO/GRPO loss object.

    Records the exact call arguments and returns fixed, identifiable loss and
    metrics objects so tests can prove the wrapper forwards them verbatim.
    """

    def __init__(self, global_vocab_size: int = _VOCAB):
        self.global_vocab_size = global_vocab_size
        self.calls: list[tuple] = []
        self.last_loss = torch.tensor(1.0)
        self.last_metrics = {"loss/mean": torch.tensor(0.5)}

    def __call__(self, pred, labels, global_loss_token_counts=None, **loss_inputs):
        self.calls.append((pred, labels, global_loss_token_counts, loss_inputs))
        return self.last_loss, self.last_metrics


def _logits_labels(num_tokens: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_tokens, _VOCAB, generator=generator)
    labels = torch.randint(0, _VOCAB, (num_tokens,), generator=generator)
    return logits, labels


def _loss_inputs(num_tokens: int, *, behavior: torch.Tensor | None = None) -> dict:
    return {
        "generator_logprobs": (
            torch.randn(num_tokens, generator=torch.Generator().manual_seed(7))
            if behavior is None
            else behavior
        ),
        "temperature": torch.full((num_tokens,), 1.0),
        "advantages": torch.ones(num_tokens),
        "loss_mask": torch.ones(num_tokens, dtype=torch.bool),
    }


def _expected_trainer_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """CPU reference for compute_logprobs with a full-vocab fp32 logits grid."""
    return -F.cross_entropy(logits.float(), labels, reduction="none")


def test_observer_returns_inner_loss_and_metrics_verbatim():
    inner = _FakeInnerLoss()
    observer = LogprobULPObserver(inner)
    logits, labels = _logits_labels(5, seed=0)
    loss_inputs = _loss_inputs(5)

    loss, metrics = observer(logits, labels, None, **loss_inputs)

    # The original loss and metrics OBJECTS come back unchanged — the wrapper
    # never rebuilds, converts, or aggregates what the inner loss produced.
    assert loss is inner.last_loss
    assert metrics is inner.last_metrics
    assert inner.calls, "inner loss must be invoked on every wrapper call"
    # The inner saw exactly the engine surfaces, passed through unchanged.
    pred_seen, labels_seen, gltc_seen, kwargs_seen = inner.calls[0]
    assert pred_seen is logits
    assert labels_seen is labels
    assert gltc_seen is None
    assert kwargs_seen == loss_inputs


def test_observer_skips_redundant_entropy_with_identical_scores(monkeypatch):
    from torchtitan.components import loss

    real = loss.compute_logprobs
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs.get("return_entropy"))
        return real(*args, **kwargs)

    monkeypatch.setattr(loss, "compute_logprobs", record)
    logits, labels = _logits_labels(9, seed=1)
    temperature = torch.linspace(0.5, 1.5, 9)
    expected, _ = real(
        logits, labels, temperature=temperature, global_vocab_size=_VOCAB,
        vocab_parallel_group=None, return_entropy=True,
    )
    inputs = _loss_inputs(9, behavior=expected)
    inputs["temperature"] = temperature
    observer = LogprobULPObserver(_FakeInnerLoss())
    observer(logits, labels, global_loss_token_counts=None, **inputs)
    assert calls == [False]
    assert observer.drain()["exact_fraction"] == 1.0


def test_observer_recomputes_logprobs_bitwise_against_cross_entropy():
    """The stashed trainer logprobs match -F.cross_entropy on the same
    logits/labels/temperature: feeding them back as the behavior logprobs
    drains an all-exact manifest (abs_diff max 0, ULP distances 0)."""
    logits, labels = _logits_labels(9, seed=1)
    behavior = _expected_trainer_logprobs(logits, labels)
    observer = LogprobULPObserver(_FakeInnerLoss())
    observer(logits, labels, global_loss_token_counts=None, **_loss_inputs(9, behavior=behavior))

    manifest = observer.drain()

    assert manifest["count"] == 9
    assert manifest["exact_fraction"] == 1.0
    assert manifest["abs_diff"]["max"] == 0.0
    assert manifest["ulp"]["mean"] == 0.0
    assert manifest["ulp"]["max"] == 0.0
    assert manifest["reason"] is None
    # trainer == behavior everywhere: every per-token importance ratio is 1.0.
    ratios = manifest["importance_ratio"]
    assert ratios["mean"] == pytest.approx(1.0)
    assert ratios["max"] == pytest.approx(1.0)
    assert ratios["p50"] == pytest.approx(1.0)
    assert ratios["p99"] == pytest.approx(1.0)
    assert ratios["nonfinite_count"] == 0
    json.dumps(manifest)


def test_effective_mask_drops_nonfinite_behavior_tokens():
    """A NaN/inf behavior logprob (vLLM under CUDA graph) has no valid
    old-policy reference: it is excluded from the drained manifest exactly
    like the upstream DAPO effective_loss_mask, and so are masked-out
    tokens."""
    logits, labels = _logits_labels(6, seed=2)
    behavior = _expected_trainer_logprobs(logits, labels)
    behavior[1] = float("nan")
    behavior[4] = float("inf")
    loss_inputs = _loss_inputs(6, behavior=behavior)
    loss_inputs["loss_mask"] = torch.tensor([True, True, True, False, True, True])
    observer = LogprobULPObserver(_FakeInnerLoss())

    observer(logits, labels, None, **loss_inputs)
    manifest = observer.drain()

    # 6 tokens - 1 masked-out - 2 non-finite behavior = 3 compared tokens.
    assert manifest["count"] == 3
    assert manifest["exact_fraction"] == 1.0


def test_drain_concatenates_microbatches_into_full_step_exact_quantiles():
    """Two microbatches drain as ONE full-step distribution: the quantiles
    are the exact order statistics of the concatenated tokens, not an
    average of per-microbatch quantiles."""
    logits_a, labels_a = _logits_labels(4, seed=3)
    logits_b, labels_b = _logits_labels(4, seed=4)
    behavior_a = _expected_trainer_logprobs(logits_a, labels_a) + torch.tensor(
        [0.0, 32.0, 64.0, 128.0]
    )
    behavior_b = _expected_trainer_logprobs(logits_b, labels_b) + torch.tensor(
        [256.0, 512.0, 1024.0, 2048.0]
    )
    observer = LogprobULPObserver(_FakeInnerLoss())
    observer(logits_a, labels_a, None, **_loss_inputs(4, behavior=behavior_a))
    observer(logits_b, labels_b, None, **_loss_inputs(4, behavior=behavior_b))

    manifest = observer.drain()

    expected = logprob_ulp_metrics(
        torch.cat([_expected_trainer_logprobs(logits_a, labels_a),
                   _expected_trainer_logprobs(logits_b, labels_b)]),
        torch.cat([behavior_a, behavior_b]),
        torch.cat([torch.ones(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool)]),
    )
    assert manifest == expected
    assert manifest["ulp"]["p50"] == expected["ulp"]["p50"]
    assert manifest["count"] == 8
    # The importance_ratio tails ride the same single full-step reduction:
    # identical sub-manifest, never a per-microbatch average.
    assert manifest["importance_ratio"] == expected["importance_ratio"]
    assert manifest["importance_ratio"]["mean"] == pytest.approx(
        expected["importance_ratio"]["mean"]
    )


def test_drain_carries_the_importance_ratio_sub_manifest_locally():
    """drain() returns logprob_ulp_metrics verbatim, so the importance_ratio
    tails (exp(trainer - behavior) over the selected tokens) ride along with
    no second reduction. Seeding the stash directly keeps this test local —
    the ``_observe`` path needs torchtitan (GPU dev node only), but drain does not."""
    trainer = torch.tensor([-1.0, 0.0, -2.0], dtype=torch.float32)
    behavior = torch.tensor([-2.0, 0.0, -2.0], dtype=torch.float32)
    mask = torch.tensor([True, True, True])
    observer = LogprobULPObserver(_FakeInnerLoss())
    observer._pending.append((trainer, behavior, mask))

    manifest = observer.drain()

    expected = logprob_ulp_metrics(trainer, behavior, mask)
    assert manifest == expected
    ratios = manifest["importance_ratio"]
    # exp([-1-(-2), 0-0, -2-(-2)]) == exp([1, 0, 0]) == [e, 1, 1].
    assert ratios["mean"] == pytest.approx((math.e + 2.0) / 3)
    assert ratios["max"] == pytest.approx(math.e)
    assert ratios["p50"] == pytest.approx(1.0)
    assert ratios["nonfinite_count"] == 0
    assert ratios["nonfinite_fraction"] == 0.0
    assert ratios["quantiles_finite_only"] is False
    assert manifest["reason"] is None


def test_drain_is_single_use_and_empty_drain_is_loud():
    observer = LogprobULPObserver(_FakeInnerLoss())
    with pytest.raises(RuntimeError, match="no observation"):
        observer.drain()

    logits, labels = _logits_labels(3, seed=5)
    observer(logits, labels, None, **_loss_inputs(3, behavior=_expected_trainer_logprobs(logits, labels)))
    assert observer.drain()["count"] == 3
    with pytest.raises(RuntimeError, match="no observation"):
        observer.drain()


def test_non_2d_logits_is_loud():
    observer = LogprobULPObserver(_FakeInnerLoss())
    logits, labels = _logits_labels(4, seed=6)
    with pytest.raises(ValueError, match="2D"):
        observer(logits.unsqueeze(0), labels, None, **_loss_inputs(4))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda labels, mask, gen, temp: (labels[:-1], mask, gen, temp),  # labels length
        lambda labels, mask, gen, temp: (labels, mask[:-1], gen, temp),  # mask shape
        lambda labels, mask, gen, temp: (labels, mask, gen[:-1], temp),  # behavior shape
        lambda labels, mask, gen, temp: (labels, mask, gen, temp[:-1]),  # temperature shape
    ],
)
def test_shape_mismatches_are_loud(mutate):
    observer = LogprobULPObserver(_FakeInnerLoss())
    logits, labels = _logits_labels(5, seed=7)
    inputs = _loss_inputs(5, behavior=_expected_trainer_logprobs(logits, labels))
    new_labels, new_mask, new_gen, new_temp = mutate(
        labels, inputs["loss_mask"], inputs["generator_logprobs"], inputs["temperature"]
    )
    with pytest.raises(ValueError, match="shape"):
        observer(
            logits,
            new_labels,
            None,
            generator_logprobs=new_gen,
            temperature=new_temp,
            advantages=inputs["advantages"],
            loss_mask=new_mask,
        )


@pytest.mark.parametrize("missing", ["generator_logprobs", "temperature", "loss_mask"])
def test_missing_loss_inputs_are_loud(missing):
    observer = LogprobULPObserver(_FakeInnerLoss())
    logits, labels = _logits_labels(4, seed=8)
    inputs = _loss_inputs(4, behavior=_expected_trainer_logprobs(logits, labels))
    del inputs[missing]
    with pytest.raises(ValueError, match=missing):
        observer(logits, labels, None, **inputs)


def test_wrapper_exposes_inner_and_counts_observations():
    inner = _FakeInnerLoss(global_vocab_size=_VOCAB)
    observer = LogprobULPObserver(inner)
    assert observer.inner is inner
    assert observer.num_observations == 0
    logits, labels = _logits_labels(3, seed=9)
    observer(logits, labels, None, **_loss_inputs(3, behavior=_expected_trainer_logprobs(logits, labels)))
    assert observer.num_observations == 1
    assert observer.drain()["count"] == 3
    assert observer.num_observations == 0


def test_packed_sequences_across_microbatches():
    observer = LogprobULPObserver(_FakeInnerLoss())
    groups = []
    batches = []
    for seed in (1, 2):
        logits, labels = _logits_labels(7, seed=seed)
        behavior = _expected_trainer_logprobs(logits, labels) - torch.tensor([0, 2, 99, -2, 0, 1, 99])
        groups.append([SimpleNamespace(
            generator_logprobs=behavior,
            positions=torch.tensor([0, 1, 2, 3, 0, 1, 0]),
            padding_mask=torch.tensor([False] * 6 + [True]),
        )])
        batches.append((logits, labels, behavior))
    observer.reset(microbatch_groups=groups)
    for logits, labels, behavior in batches:
        inputs = _loss_inputs(7, behavior=behavior)
        inputs["loss_mask"] = torch.tensor([False, True, False, True, False, True, False])
        observer(logits, labels, **inputs)
    result = observer.drain()
    assert result["count"] == 6
    assert result["sequence"]["count"] == 4
    assert result["sequence"]["geometric_mask_shadow"]["rejected_count"] == 2
    assert result["sequence"]["max_abs_log_ratio"]["max"] == pytest.approx(2.0)


def test_tis_replacement_preserves_behavior_across_three_chunks():
    logits, labels = _logits_labels(7, seed=10)
    old = _expected_trainer_logprobs(logits, labels)
    behavior = old - torch.tensor([0, 1, 2, 0, -1, 0, 1])
    behavior[1] = torch.nan
    observer = LogprobULPObserver(_FakeInnerLoss())
    mb = SimpleNamespace(positions=torch.tensor([0, 1, 2, 3, 0, 1, 2]))

    def observe(chunks):
        mb.generator_logprobs = behavior
        observer.reset(microbatch_groups=[[mb]])
        mb.generator_logprobs = old
        for part in chunks:
            observer(logits[part], labels[part], **_loss_inputs(len(labels[part]), behavior=old[part]))
        return observer.drain()

    whole = observe([slice(None)])
    assert whole["count"] == 6
    assert whole["exact_fraction"] < 1.0
    assert whole["abs_diff"]["mean"] > 0
    assert whole["sequence"]["count"] == 2
    assert observe([slice(0, 3), slice(3, 6), slice(6, 7)]) == whole


def test_chunk_alignment_failures():
    observer = LogprobULPObserver(_FakeInnerLoss())
    logits, labels = _logits_labels(4, seed=11)
    behavior = torch.arange(4, dtype=torch.float32)
    mb = SimpleNamespace(generator_logprobs=behavior, positions=torch.arange(3))
    observer.reset(microbatch_groups=[[mb]])
    with pytest.raises(ValueError, match="misaligned"):
        observer(logits[:2], labels[:2], **_loss_inputs(2, behavior=behavior[2:]))
    observer(logits[:2], labels[:2], **_loss_inputs(2, behavior=behavior[:2]))
    with pytest.raises(ValueError, match="remaining"):
        observer(logits, labels, **_loss_inputs(4, behavior=behavior))
    with pytest.raises(RuntimeError, match="unconsumed"):
        observer.drain()
    observer(logits[2:], labels[2:], **_loss_inputs(2, behavior=behavior[2:]))
    with pytest.raises(ValueError, match="extra"):
        observer(logits, labels, **_loss_inputs(4, behavior=behavior))
    result = observer.drain()
    assert result["count"] == 4
    assert "sequence" not in result
    assert result["sequence_skip_reason"] == "microbatch_length_mismatch"


def test_response_origin_uses_final_coordinates_after_empty_unequal_microbatch():
    from titaninfra.config import RolloutParityConfig
    from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan

    observer = LogprobULPObserver(
        _FakeInnerLoss(), parity=RolloutParityConfig(mode="native", max_mean_abs_diff=1.0, max_exceed_fraction=1.0)
    )
    calls = []
    batches = []
    for width, delta, mask, spans in (
        (3, [5, 0, -5], [False] * 3, ()),
        (7, [6, 0.25, -0.125, 0, 0, -0.5, 0], [False, True, True, False, True, True, False],
         (PackedResponseSpan(1, 3, "request-a"), PackedResponseSpan(4, 6, "request-b"))),
    ):
        logits, labels = _logits_labels(width, seed=width)
        inputs = _loss_inputs(width, behavior=_expected_trainer_logprobs(logits, labels) - torch.tensor(delta))
        inputs["loss_mask"] = torch.tensor(mask)
        positions = torch.arange(width) if not spans else torch.tensor([0, 1, 2, 0, 1, 2, 0])
        batches.append(SimpleNamespace(
            labels=labels, **inputs, positions=positions, padding_mask=torch.full((width,), not spans, dtype=torch.bool),
            response_spans=spans,
        ))
        calls.append((logits, labels, inputs))

    observer.reset(microbatch_groups=[[batches[0]], [batches[1]]])
    for logits, labels, inputs in calls:
        for chunk in (slice(0, 2), slice(2, None)):
            observer(logits[chunk], labels[chunk], **{name: tensor[chunk] for name, tensor in inputs.items()})
    result = observer.drain()["parity"]
    first = result["first_above_tolerance"]
    maximum = result["max_abs_difference"]
    assert (first["packed_index"], first["request_id"], first["response_offset"]) == (4, "request-a", 0)
    assert (maximum["packed_index"], maximum["request_id"], maximum["response_offset"]) == (8, "request-b", 1)


def test_observed_dtypes_cover_actual_chunks_without_changing_metrics():
    observer = LogprobULPObserver(_FakeInnerLoss())
    assert observer.observed_dtypes is None
    logits, labels = _logits_labels(6, seed=42)
    behavior = _expected_trainer_logprobs(logits, labels)
    mb = SimpleNamespace(generator_logprobs=behavior, positions=torch.arange(6))
    observer.reset(microbatch_groups=[[mb]])
    # The live denominator can differ from the saved FP32 behavior under TIS.
    mb.generator_logprobs = behavior.bfloat16()
    for part, dtype in ((slice(0, 3), torch.float32), (slice(3, 6), torch.bfloat16)):
        inputs = _loss_inputs(3, behavior=mb.generator_logprobs[part])
        inputs["temperature"] = inputs["temperature"].to(dtype)
        observer(logits[part].to(dtype), labels[part], **inputs)
        assert observer.observed_dtypes is None
    result = observer.drain()
    assert result["count"] == 6 and "observed_dtypes" not in result
    snapshot = observer.observed_dtypes
    assert snapshot == {
        "logits": ("bfloat16", "float32"),
        "temperature": ("bfloat16", "float32"),
        "generator_logprobs": ("bfloat16",),
        "trainer_logprobs": ("float32",),
    }
    snapshot.clear()
    assert observer.observed_dtypes["logits"] == ("bfloat16", "float32")
    observer.reset()
    assert observer.observed_dtypes is None
    observer(logits, labels, **_loss_inputs(6))
    observer.drain()
    assert set(observer.observed_dtypes.values()) == {("float32",)}


def test_observed_dtypes_need_a_successful_nonempty_drain():
    from titaninfra.config import RolloutParityConfig

    observer = LogprobULPObserver(_FakeInnerLoss(), parity=RolloutParityConfig(mode="native"))
    logits, labels = _logits_labels(3, seed=27)
    behavior = _expected_trainer_logprobs(logits, labels)
    observer(logits, labels, **_loss_inputs(3, behavior=behavior))
    observer.drain()
    assert observer.observed_dtypes is not None
    observer(logits, labels, **_loss_inputs(3, behavior=behavior + 1))
    assert observer.observed_dtypes is None
    with pytest.raises(ValueError, match="parity failed"):
        observer.drain()
    assert observer.observed_dtypes is None
    observer = LogprobULPObserver(_FakeInnerLoss())
    inputs = _loss_inputs(3)
    inputs["loss_mask"].zero_()
    observer(logits, labels, **inputs)
    assert observer.drain()["count"] == 0
    assert observer.observed_dtypes is None
    observer._pending.append((behavior, behavior, torch.ones(3, dtype=torch.bool)))
    assert observer.drain()["count"] == 3
    assert observer.observed_dtypes is None
