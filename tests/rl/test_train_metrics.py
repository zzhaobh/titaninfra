"""Contract tests for ``titaninfra.rl.diagnostics.train_metrics`` (pure conversion helpers).

The trainer service builds its per-step manifest through these helpers; this
file pins the conversion contract itself, independent of any engine fake:

* ``coerce_scalar`` — tensor/number -> JSON-safe python scalar; non-finite
  (nan/±inf) becomes ``None`` (never silently 0); non-scalar input raises
  ``TypeError`` (fail loud, never drop a metric silently).
* ``combine_microbatch_scalars`` — combines upstream
  ``ForwardBackwardResult.loss_metrics`` (one list of dicts per microbatch
  group, one dict per microbatch) with the upstream
  ``combine_microbatch_metrics`` key rules: ``/max`` keys take the MAX,
  ``/mean``/``_mean``/``/frac``/``_frac`` keys SUM their pre-normalized
  shares, and keys with no recognized suffix keep their ordered
  per-microbatch values (returned, never masquerading as one global
  scalar). A key with ANY non-finite observation aggregates to ``None``
  and is reported in the returned non-finite key list.
* ``sum_token_count`` — safely reduces a batch token counter (int or
  tensor) to a python int; anything that is not a usable count yields
  ``None`` so the caller omits the statistic instead of inventing it.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from titaninfra.rl.diagnostics.train_metrics import (
    NONFINITE_KEYS_METRIC,
    PER_MICROBATCH_KEYS_METRIC,
    PRENORMALIZED_KEYS_METRIC,
    coerce_scalar,
    combine_microbatch_scalars,
    combine_rank_metrics,
    sum_token_count,
)

# ---------------------------------------------------------------------------
# coerce_scalar
# ---------------------------------------------------------------------------


def test_coerce_scalar_converts_numbers_and_tensors():
    assert coerce_scalar(3) == 3
    assert isinstance(coerce_scalar(3), int)
    assert coerce_scalar(2.5) == 2.5
    assert coerce_scalar(True) == 1  # bools are numeric flags, never JSON booleans here
    assert coerce_scalar(False) == 0
    assert coerce_scalar(torch.tensor(2.5)) == 2.5
    assert coerce_scalar(torch.tensor(7)) == 7


def test_coerce_scalar_nonfinite_is_none_not_zero():
    assert coerce_scalar(float("nan")) is None
    assert coerce_scalar(float("inf")) is None
    assert coerce_scalar(float("-inf")) is None
    assert coerce_scalar(torch.tensor(float("nan"))) is None
    assert coerce_scalar(torch.tensor(float("inf"))) is None


def test_coerce_scalar_rejects_non_scalars_loudly():
    for bad in ("1.0", None, object(), [1.0], (1.0,), {"a": 1}):
        with pytest.raises(TypeError):
            coerce_scalar(bad)
    with pytest.raises(TypeError):
        coerce_scalar(torch.tensor([1.0, 2.0]))  # multi-element tensor is not a scalar


def test_coerced_values_are_json_safe():
    payload = [coerce_scalar(1.5), coerce_scalar(float("nan")), coerce_scalar(3)]
    assert json.dumps(payload) == '[1.5, null, 3]'


# ---------------------------------------------------------------------------
# combine_microbatch_scalars: upstream combine_microbatch_metrics key rules
# ---------------------------------------------------------------------------


def test_combine_sums_prenormalized_mean_and_frac_keys_across_microbatches():
    loss_metrics = [
        [{"loss/mean": torch.tensor(0.5), "loss/ratio_clipped_frac": 0.1}],
        [{"loss/mean": torch.tensor(0.25), "loss/ratio_clipped_frac": 0.2}],
        [{"loss/ratio_mean": 2.0}],  # _mean suffix shares the same rule
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    # Upstream semantics: pre-normalized shares SUM within the rank (the
    # controller's cross-rank reduction consumes rank-level sums, not means).
    assert combined == pytest.approx(
        {"loss/mean": 0.75, "loss/ratio_clipped_frac": 0.3, "loss/ratio_mean": 2.0}
    )
    assert nonfinite == []
    assert per_microbatch == []


def test_combine_max_keys_take_the_max_never_the_mean():
    loss_metrics = [
        [{"bit_wise/logprob_diff/max": torch.tensor(0.7), "x/max": 3.0}],
        [{"bit_wise/logprob_diff/max": torch.tensor(0.2), "x/max": 5.0}],
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    assert combined == pytest.approx({"bit_wise/logprob_diff/max": 0.7, "x/max": 5.0})
    assert nonfinite == []
    assert per_microbatch == []


def test_combine_unknown_suffix_keys_keep_every_per_microbatch_value():
    """Keys with no recognized suffix never masquerade as a global scalar:
    the manifest carries the ordered per-microbatch values and lists the key
    explicitly."""
    loss_metrics = [
        [{"reward/std": 0.4, "timing/forward_s": 1.5}],
        [{"reward/std": 0.8, "timing/forward_s": 2.5}],
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    assert combined == {"reward/std": [0.4, 0.8], "timing/forward_s": [1.5, 2.5]}
    assert nonfinite == []
    assert per_microbatch == ["reward/std", "timing/forward_s"]
    json.dumps(combined)  # lists are JSON-safe


def test_combine_unknown_single_occurrence_still_reports_per_microbatch():
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(
        [[{"some/local_stat": 1.0}]]
    )
    assert combined == {"some/local_stat": [1.0]}
    assert per_microbatch == ["some/local_stat"]
    assert nonfinite == []


def test_combine_rules_apply_across_microbatch_groups():
    loss_metrics = [
        [{"loss/mean": 0.5, "bit_wise/logprob_diff/max": 0.1}],
        [{"loss/mean": 0.5}],
        [{"loss/mean": 1.0, "bit_wise/logprob_diff/max": 0.9}],
    ]
    combined, _, _ = combine_microbatch_scalars(loss_metrics)
    assert combined == pytest.approx({"loss/mean": 2.0, "bit_wise/logprob_diff/max": 0.9})


def test_combine_any_nonfinite_observation_contaminates_the_key():
    loss_metrics = [
        [{"loss/mean": torch.tensor(float("nan")), "trainer/entropy/mean": 0.5, "y/max": float("inf")}],
        [{"loss/mean": torch.tensor(1.0), "trainer/entropy/mean": 0.7, "y/max": 2.0}],
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    # No fabricated partial aggregate over the finite observations; the finite
    # keys combine normally.
    assert combined["loss/mean"] is None
    assert combined["trainer/entropy/mean"] == 1.2  # finite shares still sum
    assert combined["y/max"] is None
    assert nonfinite == ["loss/mean", "y/max"]
    assert per_microbatch == []


def test_combine_unknown_key_with_nonfinite_becomes_null_and_is_listed_in_both():
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(
        [[{"some/local_stat": float("nan")}, {"some/local_stat": 1.0}]]
    )
    assert combined == {"some/local_stat": None}
    assert nonfinite == ["some/local_stat"]
    assert per_microbatch == ["some/local_stat"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_all_nonfinite_observations_remain_present_when_combining_ranks(bad):
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    def rank(value):
        row = {"loss/mean": value, "bit_wise/logprob_diff/max": value, "local": value}
        values, nonfinite, local = combine_microbatch_scalars([[row, row]])
        return {
            **values,
            NONFINITE_KEYS_METRIC: nonfinite,
            PER_MICROBATCH_KEYS_METRIC: local,
            PRENORMALIZED_KEYS_METRIC: sorted(values),
        }

    rejected, other = rank(bad), rank(0.25)
    keys = ["bit_wise/logprob_diff/max", "local", "loss/mean"]
    assert [rejected[key] for key in keys] == [None, None, None]
    assert rejected[NONFINITE_KEYS_METRIC] == keys
    assert rejected[PER_MICROBATCH_KEYS_METRIC] == ["local"]
    merged = combine_rank_metrics([rejected, other])
    assert merged["rank_local_keys"] == []
    assert merged["loss/mean"] is None and merged["bit_wise/logprob_diff/max"] is None
    assert merged["local"] == [None, [0.25, 0.25]]
    assert train_scalars(merged) == {"train/missing_count": 0, "train/nonfinite_count": 2}
    json.dumps(merged, allow_nan=False)
    missing = combine_rank_metrics([{}, other])
    assert missing["rank_local_keys"] == keys
    assert train_scalars(missing) == {"train/missing_count": 2, "train/nonfinite_count": 0}


def test_nonfinite_reduction_of_finite_shares_is_never_exported_as_infinity():
    row = {"loss/mean": 1e308}
    assert combine_microbatch_scalars([[row, row]]) == ({"loss/mean": None}, ["loss/mean"], [])
    rank = {**row, PRENORMALIZED_KEYS_METRIC: ["loss/mean"]}
    combined = combine_rank_metrics([rank, rank])
    assert combined["loss/mean"] is None
    assert combined[NONFINITE_KEYS_METRIC] == ["loss/mean"]
    json.dumps(combined, allow_nan=False)


def test_combine_empty_input():
    assert combine_microbatch_scalars([]) == ({}, [], [])
    assert combine_microbatch_scalars([[], []]) == ({}, [], [])


def test_combine_rejects_non_scalar_metric_loudly():
    with pytest.raises(TypeError):
        combine_microbatch_scalars([[{"loss/mean": object()}]])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_combine_batches_one_loss_read_without_changing_scalar_results(monkeypatch, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Seven scalars per loss call, with cancellation in lower precision and
    # a float64 value that must not be narrowed in transit.
    keys = ("loss/mean", "gap/max", "rate_frac", "probe/mean", "local", "order", "precision")
    large = 2**14 if dtype == torch.float16 else 2**24
    rows = (
        (large, -4, float("nan"), 1, 1, 3, 1 + 2**-40),
        (1, -2, 2, float("inf"), 2, 1, 1),
        (-large, -3, 3, 3, float("-inf"), 2, 1),
    )
    batches = [dict(zip(keys, torch.tensor(row, dtype=dtype, device=device).unbind(), strict=True)) for row in rows]
    groups = [batches[:2], batches[2:]]
    reference = combine_microbatch_scalars(iter(groups))
    reads = []
    original_cpu = torch.Tensor.cpu

    def read(tensor):
        reads.append((tensor.dtype, tensor.shape))
        return original_cpu(tensor)

    with monkeypatch.context() as guard:
        if device == "cpu":
            # Exercise the same packing and ordered conversion without a GPU.
            guard.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        guard.setattr(torch.Tensor, "cpu", read)
        guard.setattr(torch.Tensor, "item", lambda _: pytest.fail("unexpected individual scalar read"))
        actual = combine_microbatch_scalars(groups)
    assert reads == [(dtype, (21,))]
    assert actual == reference
    metrics, nonfinite, local = actual
    assert metrics["loss/mean"] == 1 and metrics["gap/max"] == -2
    assert metrics["order"] == [3, 1, 2]
    assert nonfinite == ["local", "probe/mean", "rate_frac"]
    assert local == ["local", "order", "precision"]
    json.dumps(metrics, allow_nan=False)


def test_combine_leaves_other_inputs_on_the_scalar_path(monkeypatch):
    a = torch.tensor(1.0)
    b = torch.tensor(2.0)
    monkeypatch.setattr(torch, "stack", lambda *a, **kw: pytest.fail("ineligible scalar batch"))
    assert combine_microbatch_scalars([[{"a": a, "b": b}]])[0] == {"a": [1], "b": [2]}

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    assert combine_microbatch_scalars([[{"a": a}]])[0] == {"a": [1]}
    with monkeypatch.context() as devices:
        # Distinct CUDA indices must never be stacked or copied to each other.
        devices.setattr(torch.Tensor, "device", property(lambda t: torch.device("cuda", int(t is b))))
        assert combine_microbatch_scalars([[{"a": a, "b": b}]])[0] == {"a": [1], "b": [2]}
    for other in (b.double(), b.reshape(1), torch.nn.Parameter(b, requires_grad=False), b.clone().requires_grad_(), 2):
        assert combine_microbatch_scalars([[{"a": a, "b": other}]])[0] == {"a": [1], "b": [2]}
    with pytest.raises(TypeError, match="not a scalar"):
        combine_microbatch_scalars([[{"a": a, "b": b, "bad": torch.ones(2)}]])

    def groups():
        yield [{"a": a, "b": b, "bad": object()}]
        pytest.fail("read past an invalid metric")

    with pytest.raises(TypeError, match="not a JSON-safe scalar"):
        combine_microbatch_scalars(groups())


def test_reserved_manifest_key_names_are_distinct():
    assert NONFINITE_KEYS_METRIC != PER_MICROBATCH_KEYS_METRIC


# ---------------------------------------------------------------------------
# sum_token_count
# ---------------------------------------------------------------------------


def test_sum_token_count_accepts_ints_and_tensors():
    assert sum_token_count(12) == 12
    assert sum_token_count(torch.tensor(12)) == 12
    assert sum_token_count(torch.tensor([3, 5])) == 8  # per-objective counts sum
    assert sum_token_count(torch.tensor([3.0, 5.0])) == 8


def test_combine_rank_metrics_aggregates_only_known_suffixes_and_keeps_raw_ranks():
    ranks = [
        {
            "loss/mean": 0.25,
            "loss/ratio_clipped_frac": 0.1,
            "bit_wise/logprob_diff/max": 0.2,
            "lr/group0": 2e-6,
            "grad_norm": 3.0,
            "nonfinite_keys": [],
            "per_microbatch_keys": ["local/a"],
            "prenormalized_metric_keys": [
                "loss/mean",
                "loss/ratio_clipped_frac",
                "bit_wise/logprob_diff/max",
            ],
            "local/a": [1.0],
        },
        {
            "loss/mean": 0.5,
            "loss/ratio_clipped_frac": 0.2,
            "bit_wise/logprob_diff/max": 0.7,
            "lr/group0": 2e-6,
            "grad_norm": 4.0,
            "nonfinite_keys": [],
            "per_microbatch_keys": ["local/a"],
            "prenormalized_metric_keys": [
                "loss/mean",
                "loss/ratio_clipped_frac",
                "bit_wise/logprob_diff/max",
            ],
            "local/a": [2.0],
        },
    ]

    combined = combine_rank_metrics(ranks)

    assert combined["loss/mean"] == pytest.approx(0.75)
    assert combined["loss/ratio_clipped_frac"] == pytest.approx(0.3)
    assert combined["bit_wise/logprob_diff/max"] == pytest.approx(0.7)
    assert combined["lr/group0"] == [2e-6, 2e-6]
    assert combined["grad_norm"] == [3.0, 4.0]
    assert combined["local/a"] == [[1.0], [2.0]]
    assert combined["per_rank"] == ranks
    assert combined["rank_local_keys"] == []
    assert combined["nonfinite_keys"] == []
    assert combined["per_microbatch_keys"] == ["local/a"]


def test_combine_rank_metrics_propagates_nonfinite_and_missing_rank_evidence():
    ranks = [
        {"loss/mean": 0.25, "prenormalized_metric_keys": ["loss/mean"], "local": 1.0, "nonfinite_keys": ["x/max"]},
        {"loss/mean": None, "prenormalized_metric_keys": ["loss/mean"], "nonfinite_keys": []},
    ]

    combined = combine_rank_metrics(ranks)

    assert combined["loss/mean"] is None
    assert combined["local"] == [1.0]
    assert combined["rank_local_keys"] == ["local"]
    assert combined["nonfinite_keys"] == ["loss/mean", "x/max"]
    assert combined["per_rank"] == ranks


def test_combine_rank_metrics_does_not_sum_actual_batch_fractions():
    ranks = [
        {
            "loss/mean": 0.25,
            "train_batch/padding_frac": 0.2,
            "loss/generator_logprob_nan_frac": 0.0,
            "prenormalized_metric_keys": ["loss/mean"],
        },
        {
            "loss/mean": 0.5,
            "train_batch/padding_frac": 0.4,
            "loss/generator_logprob_nan_frac": 0.5,
            "prenormalized_metric_keys": ["loss/mean"],
        },
    ]

    combined = combine_rank_metrics(ranks)

    assert combined["loss/mean"] == pytest.approx(0.75)
    assert combined["train_batch/padding_frac"] == [0.2, 0.4]
    assert combined["loss/generator_logprob_nan_frac"] == [0.0, 0.5]
    assert combined[PRENORMALIZED_KEYS_METRIC] == ["loss/mean"]


def test_combine_rank_metrics_rejects_empty_input_and_reserved_collision():
    with pytest.raises(ValueError, match="non-empty"):
        combine_rank_metrics([])
    with pytest.raises(ValueError, match="reserved"):
        combine_rank_metrics([{"per_rank": "not an upstream aggregate"}])



@dataclass(frozen=True)
class _GRPOBatchCounts:
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor


def _grpo_loss_metrics_worker(rank, rendezvous):
    from titaninfra.config import GRPOConfig, TISConfig
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars
    from titaninfra.rl.runtime.monarch import _TrainerServiceAdapter
    from titaninfra.rl.services.old_policy import run_tis_correction_writeback
    from titaninfra.rl.services.trainer import RLTrainerService, TrainStepResult, _default_loss_config

    # Rows hold (current, old, behavior) label probabilities, advantage and original mask.
    # Rank 0 has one eligible action, rank 1 has three across two microbatches, and
    # rank 2 is padding only. TIS rejects rank 1's last action (old / behavior = 4).
    rows = (
        ([(0.60, 0.40, 0.20, 1.0, True), (0.90, 0.25, 0.10, 80.0, False)],),
        (
            [(0.20, 0.40, 0.32, -2.0, True), (0.44, 0.40, 0.50, 1.0, True)],
            [(0.52, 0.40, 0.40, -1.0, True), (0.40, 0.40, 0.10, 50.0, True)],
        ),
        ([(0.90, 0.25, 0.10, 90.0, False)],),
    )
    world_size = len(rows)
    tis = TISConfig(cap=1.5, mask_low=0.5, mask_high=3.0, replace_denominator=True)
    config = GRPOConfig(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        tis=tis,
    )
    # Use the configured token objective directly with known logits. The wrapper
    # exists to run the model head, which these fixed probabilities replace.
    loss_fn = _default_loss_config(config, global_vocab_size=2).loss_fn.build()
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        mesh = SimpleNamespace(size=lambda: world_size, get_group=lambda: dist.group.WORLD)
        groups, old_scores, known_logits = [], [], []
        for microbatch_rows in rows[rank]:
            current, old, behavior, advantage, mask = zip(*microbatch_rows, strict=True)
            current = torch.tensor(current, dtype=torch.float32)
            known_logits.append(torch.stack((current, 1 - current), dim=-1).log())
            old_scores.append([torch.tensor(old, dtype=torch.float32).log()])
            loss_mask = torch.tensor(mask)
            groups.append(
                [
                    SimpleNamespace(
                        generator_logprobs=torch.tensor(behavior, dtype=torch.float32).log(),
                        advantages=torch.tensor(advantage, dtype=torch.float32),
                        loss_mask=loss_mask,
                        loss_token_counts=loss_mask.sum().reshape(1),
                    )
                ]
            )
        engine = SimpleNamespace(
            device=torch.device("cpu"),
            forward_old_logprobs=lambda **_: old_scores,
            parallelism_context=SimpleNamespace(dp_enabled=True, get_optional_mesh=lambda _: mesh),
        )
        # The uncorrected global count is already replicated. Recount must reduce
        # retained local actions (1 + 3 + 0), rather than adding those copies.
        batch = _GRPOBatchCounts(torch.tensor([5]), torch.tensor([7]))
        corrected, _ = run_tis_correction_writeback(engine, groups, batch, tis)
        assert corrected.global_loss_token_counts.item() == 4
        assert sum(group[0].loss_token_counts.item() for group in groups) == (1, 3, 0)[rank]

        # Independent hand calculation of -min(r*A*w, clip(r)*A*w), with
        # r = current / old and w = min(old / behavior, 1.5). Total actions = 4.
        expected_terms = ((-1.2 * 1.5,), (0.8 * 2 * 1.25 - 1.1 * 0.8, 1.3), (0.0,))
        microbatch_metrics = []
        for [mb], logits, term in zip(groups, known_logits, expected_terms[rank], strict=True):
            loss, loss_metrics = loss_fn(
                logits,
                torch.zeros(len(logits), dtype=torch.long),
                global_loss_token_counts=corrected.global_loss_token_counts,
                generator_logprobs=mb.generator_logprobs,
                temperature=torch.ones(len(logits)),
                advantages=mb.advantages,
                loss_mask=mb.loss_mask,
            )
            assert loss.item() == pytest.approx(term / 4, abs=1e-6)
            assert loss_metrics["loss/mean"].item() == loss.item()
            microbatch_metrics.append([loss_metrics])
        metrics, nonfinite, per_microbatch = combine_microbatch_scalars(microbatch_metrics)
        assert nonfinite == per_microbatch == []
        metrics[PRENORMALIZED_KEYS_METRIC] = sorted(metrics)
        RLTrainerService._extract_batch_metrics(None, corrected, metrics, nonfinite)
        assert metrics["loss/mean"] == pytest.approx(sum(expected_terms[rank]) / 4, abs=1e-6)

        rank_results = [None] * world_size
        dist.all_gather_object(rank_results, TrainStepResult(policy_version=1, metrics=metrics))

        async def train_with_metrics(_groups, expected_version):
            assert expected_version == 0
            return dict(enumerate(rank_results))

        adapter = _TrainerServiceAdapter(
            SimpleNamespace(train_with_metrics=SimpleNamespace(call=train_with_metrics)), trainer_ranks=world_size,
        )
        result = asyncio.run(adapter.train_with_metrics(None, 0))
        assert result.policy_version == 1
        assert result.metrics["batch/num_loss_tokens"] == [4, 4, 4]
        assert result.metrics["loss/mean"] == pytest.approx(0.155, abs=1e-6)
        exported = train_scalars(result.metrics)
        assert exported["train/loss_mean"] == pytest.approx(0.155, abs=1e-6)
        assert exported["train/num_loss_tokens"] == 4
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_grpo_loss_mean_uses_one_global_token_denominator(tmp_path):
    torch.multiprocessing.spawn(
        _grpo_loss_metrics_worker, args=((tmp_path / "grpo-metrics").as_uri(),), nprocs=3
    )
