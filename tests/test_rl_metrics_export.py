"""Contract tests for the RL metrics exporter (unified monitoring Task 4, first slice).

Executable specification for exporting existing durable RL evidence —
``StepResult`` training/rollout/reward/admission metrics and fixed-sample
evaluation records — from the driver to the three unified sinks through one
event source:

* ``metrics.jsonl`` (the attempt's canonical event journal, owned by
  ``RunOutput``'s ``LocalLoggingSink`` — the exporter must reuse that sink,
  never open a competing writer);
* TensorBoard (``EventAccumulator`` readback);
* offline W&B (persisted ``.wandb`` history readback — never the summary or
  a bare nonempty-binary check).

Axes follow the panel contract: durable optimizer commits on
``trainer/step`` (the committed policy version), every executed step on
``rl/step_serial``, evaluations on ``eval/policy_version``. Empty and failed
steps emit serial-axis evidence only — never a fabricated training commit;
failed-but-trained metrics stay available in the JSONL event (which carries
no ``trainer/step`` axis) and are not projected as durable scalars. Missing
values are omitted, never zero-filled; rank arrays are never blindly summed.

The W&B history oracle parses the leveldb-log framing of the run's
``run-*.wandb`` transaction log and decodes records with the installed SDK's
protobuf definitions. It is an internal test oracle only — production code
never depends on private SDK internals.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
from pathlib import Path

import pytest

from tests.rl.test_rl_trainer import (
    _GROUP_SIZE,
    _NUM_PROMPTS,
    _committed,
    _empty_step,
    _evaluation,
    _FakePipelineRuntime,
    _FakeRuntime,
    _make_config,
    _pipeline_config,
    _train,
)
from tests.wandb_history import _read_wandb_history
from titaninfra.config import RLDiagnosticsConfig
from titaninfra.rl import RLTrainer
from titaninfra.rl.scheduling.controller import RunState, StepResult
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus

_SLOTS = _GROUP_SIZE * _NUM_PROMPTS


def _rank_manifest(**overrides):
    """One trainer rank's per-rank metric manifest (pre-combine shape).

    Mirrors the real ``TrainStepResult.metrics`` a trainer rank produces:
    prenormalized loss-metric keys plus plain scalars that
    ``combine_rank_metrics`` will turn into per-rank lists.
    """
    manifest = {
        "loss": 0.5,
        "loss/mean": 0.5,
        "loss/ratio_mean": 1.0,
        "loss/ratio_clipped_frac": 0.1,
        "bit_wise/logprob_diff/mean": 0.01,
        "bit_wise/logprob_diff/max": 0.5,
        "bit_wise/ratio_tokens_different/mean": 0.05,
        "trainer/entropy/mean": 1.2,
        "grad_norm": 12.0,
        "lr/adamw": 1e-5,
        "batch/num_groups": 2,
        "batch/num_loss_tokens": 100,
        "batch/num_routing_tokens": 0,
        "train_batch/num_rollout_groups": 2,
        "train_batch/num_training_samples": 4,
        "value_loss/mean": 0.3,
        "value_loss/clip_frac": 0.2,
        "critic/explained_variance": 0.8,
        "nonfinite_keys": [],
        "per_microbatch_keys": [],
        "prenormalized_metric_keys": [
            "loss/mean",
            "loss/ratio_mean",
            "loss/ratio_clipped_frac",
            "bit_wise/logprob_diff/mean",
            "bit_wise/logprob_diff/max",
            "bit_wise/ratio_tokens_different/mean",
            "trainer/entropy/mean",
            "value_loss/mean",
            "value_loss/clip_frac",
        ],
    }
    manifest.update(overrides)
    return manifest


def _combined_training_metrics(rank_overrides=({}, {})):
    """The REAL rank-combined manifest the Monarch runtime hands the facade.

    Built through the production ``combine_rank_metrics`` so the test pins
    the actual structure: prenormalized loss keys reduced to scalars,
    everything else (``loss``/``grad_norm``/``lr/*``/batch counts/
    ``critic/explained_variance``) as per-rank lists, plus the reserved
    metadata keys and ``per_rank`` records.
    """
    from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics

    return combine_rank_metrics([_rank_manifest(**override) for override in rank_overrides])


# A two-rank combined manifest with distinct per-rank values so the
# documented rank-list aggregation (max for replicated, mean for rank-local)
# is observable.
_TRAINING_METRICS = _combined_training_metrics(
    ({}, {"loss": 0.52, "loss/mean": 0.52, "grad_norm": 12.2, "critic/explained_variance": 0.82})
)


def _trained(version: int, metrics=None, **kwargs) -> StepResult:
    """A committed optimizer update carrying a real training manifest."""
    return dataclasses.replace(
        _committed(version, **kwargs),
        training_metrics=dict(_TRAINING_METRICS if metrics is None else metrics),
    )


def _attempt_dir(config) -> Path:
    paths = list((Path(config.train.dump_folder) / "logs/rl").glob("*/attempt-*"))
    assert len(paths) == 1, f"expected one attempt, got {paths}"
    return paths[0]


def _read_jsonl(attempt_dir: Path) -> list[dict]:
    path = Path(attempt_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _read_tb_scalars(attempt_dir: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tb_dir = Path(attempt_dir) / "tensorboard"
    accumulator = EventAccumulator(str(tb_dir))
    accumulator.Reload()
    return {
        tag: [(event.step, event.value) for event in accumulator.Scalars(tag)] for tag in accumulator.Tags()["scalars"]
    }


def _assert_tb_series(scalars, tag, expected):
    """Assert a TB series' steps exactly and its float32 values approximately."""
    actual = scalars[tag]
    assert [step for step, _ in actual] == [step for step, _ in expected]
    assert [value for _, value in actual] == pytest.approx([value for _, value in expected])


@pytest.fixture(autouse=True)
def _isolate_wandb_env():
    saved = {key: value for key, value in os.environ.items() if key.startswith("WANDB_")}
    for key in saved:
        os.environ.pop(key)
    yield
    for key in list(os.environ):
        if key.startswith("WANDB_"):
            os.environ.pop(key)
    os.environ.update(saved)


# ---------------------------------------------------------------------------
# Pure scalar projection (titaninfra.rl.diagnostics.metrics_projection)
# ---------------------------------------------------------------------------


def test_train_scalars_project_real_combined_manifest_with_rank_aggregation():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    metrics = dict(_TRAINING_METRICS)
    metrics["custom/unknown"] = 1.0  # unmapped: stays JSONL-only
    metrics["expert_replay/num_samples"] = 4  # not in the first-slice mapping

    # Prenormalized loss keys keep the existing cross-rank reduction (scalar);
    # every other mapped key arrives as a per-rank list and is aggregated by
    # the documented rule (max for replicated, mean for rank-local) — never
    # blindly summed.
    assert train_scalars(metrics) == {
        "train/loss": 0.51,  # mean([0.5, 0.52])
        "train/loss_mean": 1.02,  # prenormalized sum
        "train/ratio_mean": 2.0,
        "train/ratio_clipped_frac": 0.2,
        "train/logprob_diff_mean": 0.02,
        "train/logprob_diff_max": 0.5,
        "train/ratio_tokens_different_mean": 0.1,
        "train/entropy_mean": 2.4,
        "train/grad_norm": 12.2,  # max([12.0, 12.2]) — replicated global norm
        "train/lr/adamw": 1e-5,  # max — replicated scheduler LR
        "train/num_groups": 2,
        "train/num_loss_tokens": 100,
        "train/num_routing_tokens": 0,
        "train/num_rollout_groups": 2,
        "train/num_training_samples": 4,
        "critic/value_loss_mean": 0.6,  # prenormalized sum
        "critic/value_loss_clip_frac": 0.4,
        "critic/explained_variance": 0.81,  # mean([0.8, 0.82]) — rank-local
        "train/missing_count": 0,
        "train/nonfinite_count": 0,
    }


def test_train_scalars_omits_rank_local_keys_and_counts_missing():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars
    from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics

    rank1 = _rank_manifest()
    del rank1["lr/adamw"]  # one rank lacks the key -> rank-local coverage
    combined = combine_rank_metrics([_rank_manifest(), rank1])
    assert "lr/adamw" in combined["rank_local_keys"]

    scalars = train_scalars(combined)

    # An incomplete (rank-local) key is not a complete metric: it is omitted
    # from the scalar projection and counted as missing, never aggregated as
    # if every rank had reported it.
    assert "train/lr/adamw" not in scalars
    assert scalars["train/missing_count"] == 1
    assert scalars["train/nonfinite_count"] == 0
    # Complete keys are unaffected.
    assert scalars["train/grad_norm"] == 12.0


def test_train_scalars_map_each_lr_scheduler_key_under_train_lr():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    # lr/ keys arrive as per-rank lists from the real combiner; the scheduler
    # LR is replicated across ranks, so the documented max is the common value.
    combined = _combined_training_metrics(
        (
            {"lr/adamw": 1e-5, "lr/adamw/0": 1e-5, "lr/adamw/1": 2e-5},
            {"lr/adamw": 1e-5, "lr/adamw/0": 1e-5, "lr/adamw/1": 2e-5},
        )
    )
    scalars = train_scalars(combined)
    assert scalars["train/lr/adamw"] == 1e-5
    assert scalars["train/lr/adamw/0"] == 1e-5
    assert scalars["train/lr/adamw/1"] == 2e-5


def test_train_scalars_never_blindly_sum_rank_arrays():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    # A rank list is aggregated by the documented rule, never summed: the
    # grad_norm max of [12.0, 12.2] is 12.2, not 24.2.
    combined = _combined_training_metrics(({}, {"grad_norm": 12.2}))
    scalars = train_scalars(combined)
    assert scalars["train/grad_norm"] == 12.2
    assert scalars["train/grad_norm"] != 12.0 + 12.2


def test_train_scalars_drop_nonfinite_and_export_bounded_counter():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    # A non-finite rank value poisons its key: dropped from the scalar
    # projection (never an inf/nan in TB/W&B) and counted, not zero-filled.
    combined = _combined_training_metrics(({"loss": float("inf")}, {}))
    scalars = train_scalars(combined)
    assert "train/loss" not in scalars
    assert scalars["train/nonfinite_count"] == 1
    # Finite keys are unaffected.
    assert scalars["train/grad_norm"] == 12.0

    # An aggregation overflow (finite ranks, inf mean) is gated and counted.
    overflow = _combined_training_metrics(({"loss": 1e308}, {"loss": 1e308}))
    overflow_scalars = train_scalars(overflow)
    assert "train/loss" not in overflow_scalars
    assert overflow_scalars["train/nonfinite_count"] == 1

    # An upstream None (non-finite source) is counted as nonfinite.
    none_combined = _combined_training_metrics(({"loss/mean": float("nan")}, {}))
    none_scalars = train_scalars(none_combined)
    assert "train/loss_mean" not in none_scalars
    assert none_scalars["train/nonfinite_count"] >= 1


def test_reward_scalars_report_scored_missing_and_zero_variance():
    from titaninfra.rl.diagnostics.metrics_projection import reward_scalars

    rollout_metrics = {
        "num_groups": 2,
        "num_rollouts": 4,
        "rewards": {
            "per_group": [{"num_rewards": 2}, {"num_rewards": 1}],
            "mean": 0.5,
            "std": 0.5,
            "zero_variance_groups": 1,
        },
    }
    assert reward_scalars(rollout_metrics) == {
        "reward/mean": 0.5,
        "reward/std": 0.5,
        "reward/zero_variance_groups": 1,
        "reward/scored": 3,
        "reward/missing": 1,
        "reward/missing_ratio": 0.25,
        "reward/zero_variance_ratio": 0.5,
        "reward/zero_reward_group_ratio": 0.0,
    }


def test_reward_scalars_use_eligible_population_but_keep_attempt_counts():
    from titaninfra.rl.diagnostics.metrics_projection import reward_scalars, rollout_scalars

    summary = {
        "num_groups": 3,
        "num_rollouts": 6,
        "eligible_groups": 2,
        "eligible_rollouts": 3,
        "truncated": {"count": 3, "ratio": 0.5},
        "rewards": {
            "per_group": [
                {"num_rewards": 1, "rewards": [0.0], "mean": 0.0, "std": 0.0},
                {"num_rewards": 1, "rewards": [1.0], "mean": 1.0, "std": 0.0},
            ],
            "zero_variance_groups": 2,
        },
    }
    reward = reward_scalars(summary)
    assert reward["reward/scored"] == 2
    assert reward["reward/missing"] == 1
    assert reward["reward/missing_ratio"] == 1 / 3
    assert reward["reward/zero_variance_ratio"] == 1
    assert reward["reward/zero_reward_group_ratio"] == reward["reward/pass_rate"] == 0.5
    rollout = rollout_scalars(summary, status_counts={"completed": 3, "truncated_max_length": 3})
    assert rollout["rollout/num_rollouts"] == 6
    assert rollout["rollout/eligible_rollouts"] == 3
    assert rollout["rollout/eligible_groups"] == 2
    assert rollout["rollout/status_completed_ratio"] == rollout["rollout/truncated_ratio"] == 0.5


def test_truncation_projection_preserves_explicit_zero_without_fabricating_rates():
    from titaninfra.rl.diagnostics.metrics_projection import eval_scalars, reward_scalars, rollout_scalars

    summary = {
        "num_groups": 1,
        "num_rollouts": 2,
        "eligible_groups": 0,
        "eligible_rollouts": 0,
        "truncated": {"count": 2, "ratio": 1.0},
        "rewards": {"per_group": [], "mean": None, "std": None, "zero_variance_groups": 0},
    }
    assert reward_scalars(summary) == {
        "reward/scored": 0,
        "reward/missing": 0,
        "reward/zero_variance_groups": 0,
    }
    assert rollout_scalars(summary, status_counts=None)["rollout/eligible_rollouts"] == 0
    assert eval_scalars({"summary": summary, "mean_reward": None, "comparison": {"num_reward_samples": 0}}) == {
        "eval/eligible_rollouts": 0,
        "eval/eligible_groups": 0,
        "eval/truncated_count": 2,
        "eval/truncated_ratio": 1.0,
        "eval/zero_variance_groups": 0,
        "eval/num_reward_samples": 0,
    }


def test_legacy_evaluation_replays_only_the_original_panel_keys():
    from titaninfra.rl.diagnostics.metrics_projection import eval_scalars

    record = {
        "mean_reward": 0.0,
        "summary": {"truncated": {"count": 1, "ratio": 0.5}},
        "comparison": {"num_reward_samples": 1, "reward_mean": {"mean_delta": 0.0}},
    }
    assert eval_scalars(record) == {"eval/mean_reward": 0.0, "eval/delta_mean": 0.0}


def test_reward_scalars_omit_counts_when_group_evidence_is_unavailable():
    from titaninfra.rl.diagnostics.metrics_projection import reward_scalars

    assert reward_scalars({"num_rollouts": 4, "num_groups": 2}) == {}
    assert reward_scalars({"num_rollouts": 4, "num_groups": 2, "rewards": {"mean": 0.5}}) == {
        "reward/mean": 0.5,
    }


def test_thinking_scalars_keep_measured_zero_and_omit_nonfinite_values():
    from titaninfra.rl.diagnostics.metrics_projection import rollout_scalars

    summary = {
        "block_metrics": {
            "thinking/observed_turns": 4,
            "thinking/final_visible_turns": 0,
            "thinking/final_visible_rate": 0.0,
            "thinking/followed_by_action_rate": None,
            "thinking/closure_rate": float("nan"),
        },
    }
    assert rollout_scalars(summary, status_counts=None) == {
        "thinking/observed_turns": 4,
        "thinking/final_visible_turns": 0,
        "thinking/final_visible_rate": 0.0,
    }
    assert rollout_scalars({"block_metrics": None}, status_counts=None) == {}


def test_reward_scalars_omit_undefined_mean_but_keep_explicit_counts():
    from titaninfra.rl.diagnostics.metrics_projection import reward_scalars

    rollout_metrics = {
        "num_groups": 2,
        "num_rollouts": 4,
        "rewards": {
            "per_group": [{"num_rewards": 0}, {"num_rewards": 0}],
            "mean": None,
            "std": None,
            "zero_variance_groups": 0,
        },
    }
    assert reward_scalars(rollout_metrics) == {
        "reward/zero_variance_groups": 0,
        "reward/scored": 0,
        "reward/missing": 4,
        "reward/missing_ratio": 1.0,
        "reward/zero_variance_ratio": 0.0,
        "reward/zero_reward_group_ratio": 0.0,
    }


def test_admission_scalars_close_the_step_counts():
    from titaninfra.rl.diagnostics.metrics_projection import admission_scalars

    assert admission_scalars(accepted=3, excluded=1, pending=0) == {
        "admission/accepted": 3,
        "admission/excluded": 1,
        "admission/pending": 0,
        "admission/accepted_ratio": 0.75,
        "admission/excluded_ratio": 0.25,
    }


def test_rollout_scalars_cover_tokens_finish_truncation_and_status():
    from titaninfra.rl.diagnostics.metrics_projection import rollout_scalars

    rollout_metrics = {
        "num_groups": 2,
        "num_rollouts": 4,
        "finish_reasons": {"stop": 3, "length": 1},
        "truncated": {"count": 1, "ratio": 0.25},
        "empty_text": {"count": 0, "ratio": 0.0},
        "response_tokens": {"min": 3, "max": 5, "mean": 4.0},
        "policy_versions": {"min": 0, "max": 0},
    }
    assert rollout_scalars(rollout_metrics, status_counts={"completed": 3, "error_parse": 1}) == {
        "rollout/num_groups": 2,
        "rollout/num_rollouts": 4,
        "rollout/response_tokens_min": 3,
        "rollout/response_tokens_max": 5,
        "rollout/response_tokens_mean": 4.0,
        "rollout/truncated_count": 1,
        "rollout/truncated_ratio": 0.25,
        "rollout/empty_text_count": 0,
        "rollout/empty_text_ratio": 0.0,
        "rollout/finish_stop": 3,
        "rollout/finish_length": 1,
        "rollout/finish_stop_ratio": 0.75,
        "rollout/finish_length_ratio": 0.25,
        "rollout/policy_version_min": 0,
        "rollout/policy_version_max": 0,
        "rollout/status_completed": 3,
        "rollout/status_error_parse": 1,
        "rollout/status_completed_ratio": 0.75,
        "rollout/status_error_parse_ratio": 0.25,
    }
    # Without raw groups the status histogram is unavailable: omitted, not zero.
    without_status = rollout_scalars(rollout_metrics, status_counts=None)
    assert not any(key.startswith("rollout/status_") for key in without_status)
    # Empty token stats are omitted, never zero-filled.
    empty_tokens = dict(rollout_metrics, response_tokens={"min": None, "max": None, "mean": None})
    assert not any(
        key.startswith("rollout/response_tokens") for key in rollout_scalars(empty_tokens, status_counts=None)
    )


def test_status_counts_histogram_over_rollout_groups():
    from titaninfra.rl.diagnostics.metrics_projection import status_counts

    groups = [
        RolloutGroup(
            group_id="g1",
            sample_id="s1",
            rollouts=(
                Rollout(sample_id="s1", policy_version=0, status=RolloutStatus.COMPLETED, turns=(), reward=None),
                Rollout(sample_id="s1", policy_version=0, status=RolloutStatus.COMPLETED, turns=(), reward=None),
                Rollout(sample_id="s1", policy_version=0, status=RolloutStatus.ERROR_PARSE, turns=(), reward=None),
            ),
        ),
    ]
    assert status_counts(groups) == {"completed": 2, "error_parse": 1}


def test_eval_scalars_cover_summary_and_paired_delta_ci():
    from titaninfra.rl.diagnostics.metrics_projection import eval_scalars

    record = {
        "status": "ok",
        "policy_version": 2,
        "sample_ids": ["a", "b"],
        "mean_reward": 0.6,
        "rewards": {"a": 0.6, "b": 0.6},
        "scored_rewards": 4,
        "expected_rewards": 4,
        "summary": {"rewards": {"std": 0.4, "zero_variance_groups": 0}},
        "comparison": {
            "baseline_policy_version": 0,
            "reward_mean": {
                "previous_mean": 0.5,
                "current_mean": 0.6,
                "mean_delta": 0.1,
                "per_sample_delta": {"a": 0.1, "b": 0.1},
            },
            "bootstrap_ci": {"lower": -0.05, "upper": 0.2},
        },
    }
    assert eval_scalars(record) == {
        "eval/mean_reward": 0.6,
        "eval/num_samples": 2,
        "eval/scored_rewards": 4,
        "eval/expected_rewards": 4,
        "eval/reward_std": 0.4,
        "eval/zero_variance_groups": 0,
        "eval/delta_mean": 0.1,
        "eval/delta_ci_low": -0.05,
        "eval/delta_ci_high": 0.2,
        "eval/baseline_policy_version": 0,
    }


def test_eval_scalars_omit_undefined_delta_and_ci():
    from titaninfra.rl.diagnostics.metrics_projection import eval_scalars

    record = {
        "status": "ok",
        "policy_version": 2,
        "sample_ids": ["a"],
        "mean_reward": 0.6,
        "scored_rewards": 2,
        "expected_rewards": 2,
        "summary": {"rewards": {"std": None, "zero_variance_groups": 1}},
        "comparison": {
            "baseline_policy_version": 0,
            "reward_mean": {"mean_delta": None},
            "bootstrap_ci": {"lower": None, "upper": None},
        },
    }
    scalars = eval_scalars(record)
    assert "eval/delta_mean" not in scalars
    assert "eval/delta_ci_low" not in scalars
    assert "eval/delta_ci_high" not in scalars
    assert "eval/reward_std" not in scalars
    assert scalars["eval/baseline_policy_version"] == 0


def test_axis_for_metrics_assigns_one_axis_and_rejects_mixed_or_unknown():
    from titaninfra.rl.diagnostics.metrics_projection import (
        EVAL_AXIS,
        STEP_AXIS,
        TRAINER_AXIS,
        axis_for_metrics,
    )

    assert axis_for_metrics({"train/loss": 1.0, "critic/explained_variance": 0.5}) == TRAINER_AXIS
    assert axis_for_metrics({"reward/mean": 0.5, "admission/accepted": 4, "rollout/num_rollouts": 4}) == STEP_AXIS
    assert axis_for_metrics({"eval/mean_reward": 0.5}) == EVAL_AXIS
    with pytest.raises(ValueError, match="exactly one axis"):
        axis_for_metrics({"train/loss": 1.0, "reward/mean": 0.5})
    with pytest.raises(ValueError, match="no RL namespace"):
        axis_for_metrics({"mystery/key": 1.0})
    with pytest.raises(ValueError, match="no metrics"):
        axis_for_metrics({})


# ---------------------------------------------------------------------------
# Driver integration: one event source to JSONL + TensorBoard + offline W&B
# ---------------------------------------------------------------------------


def _run(config, runtime):
    return RLTrainer(config, runtime_factory=lambda config, path: runtime).run()


@pytest.mark.parametrize("startup", ["missing", "observed", "unexpected"])
def test_worker_performance_does_not_advance_training_history(tmp_path, startup):
    from types import SimpleNamespace

    from titaninfra.monitoring.experiment import performance_hparams

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1, accelerator_graph="off"))
    runtime = _FakeRuntime([_trained(1)])
    observed = performance_hparams(
        config.model,
        config.train,
        rl=config,
        trainer_config=SimpleNamespace(
            training=SimpleNamespace(
                disable_accelerator_graphs=True,
                accelerator_graph_per_microbatch_group=False,
                preprocess_microbatch_groups_lazily=False,
            ),
            parallelism=config.model.to_torchtitan_parallelism_config(),
            precision=SimpleNamespace(
                param_dtype=config.model.torchtitan_dtype(),
                dtype=config.model.torchtitan_param_dtype(),
                reduce_dtype=config.model.torchtitan_reduce_dtype(),
            ),
        ),
    )
    if startup != "missing":
        runtime.trainer_performance = observed
    if startup == "unexpected":
        observed["resolved"]["untrusted"] = "unverified-worker-string"
        with pytest.raises(ValueError):
            _run(config, runtime)
    else:
        _run(config, runtime)
    assert runtime.close_calls == 1
    attempt = _attempt_dir(config)
    manifest = json.loads((attempt / "run.json").read_text())
    assert manifest["performance"]["execution_source"] == "recipe"
    assert "unverified-worker-string" not in json.dumps(manifest)
    if startup == "observed":
        assert manifest["trainer_performance"] == observed
        assert observed["execution_source"] == "trainer_config"
    else:
        assert "trainer_performance" not in manifest
    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_step"]
    assert len(events) == (0 if startup == "unexpected" else 1)


@pytest.mark.parametrize("queued", [False, True], ids=["inline", "queued"])
def test_committed_steps_export_same_event_to_jsonl_tb_and_offline_wandb(tmp_path, queued):
    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path,
            steps=2,
            enable_wandb=True,
            logging={
                "save_weights": not queued,
                "rl": RLDiagnosticsConfig(record_rollouts=True, block_metrics=True, metric_queue={} if queued else None),
            },
        ),
    )
    thinking = {"thinking/observed_turns": _SLOTS, "thinking/closure_rate": 0.5}

    class RuntimeWithThinking(_FakeRuntime):
        def run_step(self, samples, *, include_groups=False):
            result = super().run_step(samples, include_groups=include_groups)
            if result.committed_version == 1:
                summary = {**result.rollout_metrics, "block_metrics": thinking, "excluded_by_reason": {"length": 0}}
                result = dataclasses.replace(result, rollout_metrics=summary, phase_seconds={"rollout": 2.25}, policy_age=0)
            return result

    draft = {"mtp/loss": 0.25, "mtp/updated": 1, "mtp/depth-1/count": 8}
    first = _combined_training_metrics(
        (draft, {**draft, "loss": 0.52, "loss/mean": 0.52, "grad_norm": 12.2, "critic/explained_variance": 0.82})
    )
    runtime = RuntimeWithThinking([_trained(1, metrics=first), _trained(2)], record_rollouts=True)

    result = _run(config, runtime)
    attempt = _attempt_dir(config)

    # --- JSONL canonical journal: one event per executed step. ---
    events = _read_jsonl(attempt)
    step_events = [event for event in events if event.get("event") == "rl_step"]
    assert len(step_events) == 2
    for serial, event in enumerate(step_events):
        assert event["rl/step_serial"] == serial
        assert event["trainer/step"] == serial + 1
        assert event["state"] == "committed"
        assert event["optimizer_updated"] is True
        assert event["committed_version"] == serial + 1
        assert event["admission"] == {"accepted": _SLOTS, "excluded": 0, "pending": 0}
        # The JSONL journal faithfully preserves the original rank arrays.
        assert event["training_metrics"]["loss"] == [0.5, 0.52]
        assert event["training_metrics"]["grad_norm"] == [12.0, 12.2]
        assert event["rollout_metrics"]["num_rollouts"] == _SLOTS
        assert event["status_counts"] == {"completed": _SLOTS}
        # The journal lives in the RunOutput-owned sink: same file, no
        # competing writer (a second LocalLoggingSink would fail its lock).
        assert event["run_id"] and event["attempt"] == 1 and event["task"] == "rl"

    assert step_events[0]["mtp/loss"] == 0.25
    assert step_events[0]["training_metrics"]["mtp/loss"] == [0.25, 0.25]
    assert "mtp/loss" not in step_events[1]
    assert step_events[0]["rollout_metrics"]["block_metrics"] == thinking
    assert step_events[0]["phase_seconds"] == {"rollout": 2.25}
    assert step_events[0]["policy_age"] == 0
    assert "phase_seconds" not in step_events[1] and "policy_age" not in step_events[1]

    # --- TensorBoard: durable scalars on trainer/step, rollout on serial. ---
    scalars = _read_tb_scalars(attempt)
    _assert_tb_series(scalars, "train/loss", [(1, 0.51), (2, 0.51)])  # rank-mean
    _assert_tb_series(scalars, "mtp/loss", [(1, 0.25)])
    _assert_tb_series(scalars, "train/grad_norm", [(1, 12.2), (2, 12.2)])  # rank-max
    _assert_tb_series(scalars, "train/lr/adamw", [(1, 1e-5), (2, 1e-5)])
    _assert_tb_series(scalars, "critic/explained_variance", [(1, 0.81), (2, 0.81)])  # rank-mean
    _assert_tb_series(scalars, "train/missing_count", [(1, 0), (2, 0)])
    _assert_tb_series(scalars, "train/nonfinite_count", [(1, 0), (2, 0)])
    _assert_tb_series(scalars, "reward/mean", [(0, 0.5), (1, 0.5)])
    _assert_tb_series(scalars, "reward/scored", [(0, _SLOTS), (1, _SLOTS)])
    _assert_tb_series(scalars, "admission/accepted", [(0, _SLOTS), (1, _SLOTS)])
    _assert_tb_series(scalars, "rollout/num_rollouts", [(0, _SLOTS), (1, _SLOTS)])
    _assert_tb_series(scalars, "rollout/status_completed", [(0, _SLOTS), (1, _SLOTS)])
    _assert_tb_series(scalars, "rollout/finish_stop", [(0, _SLOTS), (1, _SLOTS)])

    _assert_tb_series(scalars, "thinking/closure_rate", [(0, 0.5)])
    _assert_tb_series(scalars, "rollout/phase_rollout_seconds", [(0, 2.25)])
    _assert_tb_series(scalars, "rollout/policy_age", [(0, 0)])
    _assert_tb_series(scalars, "admission/excluded_length", [(0, 0)])

    # --- Offline W&B: persisted history rows carry exactly one true axis. ---
    rows = _read_wandb_history(attempt)
    train_rows = [row for row in rows if "train/loss" in row]
    serial_rows = [row for row in rows if "reward/mean" in row]
    assert [row["trainer/step"] for row in train_rows] == [1, 2]
    assert [(row["trainer/step"], row["mtp/loss"]) for row in rows if "mtp/loss" in row] == [(1, 0.25)]
    assert [row["rl/step_serial"] for row in serial_rows] == [0, 1]
    # A serial-axis row never carries a fabricated trainer/step commit.
    for row in serial_rows:
        assert "trainer/step" not in row
    for row in train_rows:
        assert "rl/step_serial" not in row
    assert [row["train/loss"] for row in train_rows] == [0.51, 0.51]
    assert [row["critic/explained_variance"] for row in train_rows] == [0.81, 0.81]
    assert [row["reward/mean"] for row in serial_rows] == [0.5, 0.5]

    assert serial_rows[0]["thinking/closure_rate"] == 0.5
    assert serial_rows[0]["rollout/phase_rollout_seconds"] == 2.25
    assert serial_rows[0]["rollout/policy_age"] == serial_rows[0]["admission/excluded_length"] == 0
    assert "admission/excluded_length" not in serial_rows[1]
    assert "thinking/closure_rate" not in serial_rows[1]

    # The driver state records the real exporter, not the Task2 placeholder.
    state = json.loads((attempt / "run.json").read_text())
    assert state["wandb"]["exporter"] != "pending_task4"
    assert state["wandb"]["enabled"] is True
    assert state["wandb"]["effective_run_id"]
    assert (attempt / "wandb_state.json").is_file()
    assert result.final_policy_version == 2


def test_empty_step_exports_serial_evidence_without_fabricated_commit(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path, steps=2, enable_wandb=True,
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    draft = {"mtp/loss": 0.25, "mtp/updated": 1, "mtp/depth-1/count": 8}
    empty = dataclasses.replace(_empty_step(0), training_metrics=_combined_training_metrics((draft, draft)))
    runtime = _FakeRuntime([empty, _trained(1), _trained(2)], record_rollouts=True)

    _run(config, runtime)
    attempt = _attempt_dir(config)

    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_step"]
    assert [event["rl/step_serial"] for event in events] == [0, 1, 2]
    empty, committed = events[0], events[1:]
    assert empty["state"] == "committed" and empty["optimizer_updated"] is False
    assert "trainer/step" not in empty  # no fabricated training commit
    assert "mtp/loss" not in empty
    assert empty["training_metrics"]["mtp/loss"] == [0.25, 0.25]
    assert empty["admission"] == {"accepted": 0, "excluded": _SLOTS, "pending": 0}
    assert empty["rollout_metrics"]["num_rollouts"] == _SLOTS
    for event in committed:
        assert event["optimizer_updated"] is True and "trainer/step" in event

    scalars = _read_tb_scalars(attempt)
    # The empty step contributes serial-axis evidence only.
    _assert_tb_series(scalars, "reward/mean", [(0, 0.5), (1, 0.5), (2, 0.5)])
    _assert_tb_series(scalars, "admission/excluded", [(0, _SLOTS), (1, 0), (2, 0)])
    _assert_tb_series(scalars, "train/loss", [(1, 0.51), (2, 0.51)])

    rows = _read_wandb_history(attempt)
    serial_rows = [row for row in rows if "rl/step_serial" in row]
    assert [row["rl/step_serial"] for row in serial_rows] == [0, 1, 2]
    for row in serial_rows:
        assert "trainer/step" not in row


def test_failed_but_trained_step_keeps_metrics_available_but_not_durable(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path, steps=2, enable_wandb=True,
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    failed = StepResult(
        state=RunState.FAILED,
        committed_version=1,
        accepted=_SLOTS,
        excluded=0,
        pending=0,
        optimizer_updated=False,
        error="publish died after the optimizer step",
        trained_version=2,
        rewards={},
        training_metrics={
            **_TRAINING_METRICS,
            "mtp/loss": [0.25, 0.25],
            "mtp/updated": [1, 1],
            "mtp/depth-1/count": [8, 8],
        },
    )
    runtime = _FakeRuntime([_trained(1), failed], record_rollouts=True)

    with pytest.raises(RuntimeError, match="publish died"):
        _run(config, runtime)
    attempt = _attempt_dir(config)

    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_step"]
    assert len(events) == 2
    committed, failed_event = events
    assert committed["trainer/step"] == 1
    # Failed-but-trained: the training manifest stays available in the
    # journal, but the event carries no durable trainer/step axis.
    assert failed_event["state"] == "failed"
    assert failed_event["trained_version"] == 2
    assert "published_version" not in failed_event
    assert "checkpoint_saved" not in failed_event
    assert failed_event["optimizer_updated"] is False
    assert "trainer/step" not in failed_event
    assert "mtp/loss" not in failed_event
    assert failed_event["training_metrics"]["mtp/loss"] == [0.25, 0.25]
    # The rank arrays stay available verbatim in the journal.
    assert failed_event["training_metrics"]["loss"] == [0.5, 0.52]
    assert failed_event["error"] == "publish died after the optimizer step"
    assert failed_event["admission"] == {"accepted": _SLOTS, "excluded": 0, "pending": 0}

    scalars = _read_tb_scalars(attempt)
    # The failed step's training metrics never enter the durable train series.
    assert "mtp/loss" not in scalars
    _assert_tb_series(scalars, "train/loss", [(1, 0.51)])
    # Its resolved rollout/admission facts still land on the serial axis.
    _assert_tb_series(scalars, "admission/accepted", [(0, _SLOTS), (1, _SLOTS)])

    rows = _read_wandb_history(attempt)
    train_rows = [row for row in rows if "train/loss" in row]
    assert [row["trainer/step"] for row in train_rows] == [1]


def test_evaluation_exports_summary_delta_and_ci_on_policy_version_axis(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=2, enable_wandb=True),
        evaluation=_evaluation(sample_count=4, interval=1, before_training=True),
    )
    runtime = _FakeRuntime(
        [_trained(1), _trained(2)],
        rollout_test_results=[
            _empty_step(0),
            _empty_step(0),
            _empty_step(1),
            _empty_step(1),
            _empty_step(2),
            _empty_step(2),
        ],
    )

    _run(config, runtime)
    attempt = _attempt_dir(config)

    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_evaluation"]
    assert [event["eval/policy_version"] for event in events] == [0, 1, 2]
    for event in events:
        assert event["status"] == "ok"
        assert event["scored_rewards"] == event["expected_rewards"] == 8
        assert event["mean_reward"] == pytest.approx(0.5)
        assert event["seed"] is None
        assert event["num_prompts"] == 4
        assert event["siblings_per_prompt"] == 2
        assert event["total_rollouts"] == 8
    # The first evaluation is the pairing baseline: no comparison yet.
    assert "comparison" not in events[0]
    assert events[1]["comparison"]["baseline_policy_version"] == 0

    scalars = _read_tb_scalars(attempt)
    _assert_tb_series(scalars, "eval/mean_reward", [(0, 0.5), (1, 0.5), (2, 0.5)])
    _assert_tb_series(scalars, "eval/scored_rewards", [(0, 8), (1, 8), (2, 8)])
    # Paired delta/CI land on the later evaluations only.
    assert [step for step, _ in scalars["eval/delta_mean"]] == [1, 2]
    assert [step for step, _ in scalars["eval/delta_ci_low"]] == [1, 2]
    assert [step for step, _ in scalars["eval/delta_ci_high"]] == [1, 2]
    _assert_tb_series(scalars, "eval/baseline_policy_version", [(1, 0), (2, 0)])

    rows = _read_wandb_history(attempt)
    eval_rows = [row for row in rows if "eval/mean_reward" in row]
    assert [row["eval/policy_version"] for row in eval_rows] == [0, 1, 2]
    for row in eval_rows:
        assert "trainer/step" not in row
        assert "rl/step_serial" not in row
    delta_rows = [row for row in rows if "eval/delta_mean" in row]
    assert [row["eval/policy_version"] for row in delta_rows] == [1, 2]


def test_resume_continues_serial_version_and_restores_wandb_run_id(tmp_path):
    first = _make_config(
        tmp_path,
        train=_train(
            tmp_path, steps=1, enable_wandb=True,
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    first.train.logging.run_id = "resume-run"
    first_runtime = _FakeRuntime([_trained(1)], record_rollouts=True)
    _run(first, first_runtime)
    first_attempt = _attempt_dir(first)
    first_wandb_id = json.loads((first_attempt / "wandb_state.json").read_text())["run_id"]

    second = _make_config(
        tmp_path,
        train=_train(
            tmp_path, steps=2, enable_wandb=True, resume_from=str(tmp_path / "outputs" / "ckpt"),
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    second.train.logging.run_id = "resume-run"
    initial_state = {
        "policy_version": 1,
        "data_cursor": 2,
        "step_serial": 1,
        "totals": {"accepted": _SLOTS, "excluded": 0, "pending": 0},
    }
    second_runtime = _FakeRuntime([_trained(2)], initial_state=initial_state, record_rollouts=True)
    _run(second, second_runtime)

    attempts = sorted((Path(second.train.dump_folder) / "logs/rl/resume-run").glob("attempt-*"))
    assert [path.name for path in attempts] == ["attempt-0001", "attempt-0002"]
    second_attempt = attempts[1]

    # The resumed run exports only its own step, continuing serial and version.
    events = [event for event in _read_jsonl(second_attempt) if event.get("event") == "rl_step"]
    assert len(events) == 1
    assert events[0]["rl/step_serial"] == 1
    assert events[0]["trainer/step"] == 2

    # The W&B run id is restored from the previous attempt's wandb_state.json.
    assert json.loads((second_attempt / "wandb_state.json").read_text())["run_id"] == first_wandb_id
    run_dirs = glob.glob(str(second_attempt / "wandb" / "offline-run-*"))
    assert any(os.path.basename(path).endswith(first_wandb_id) for path in run_dirs)
    rows = _read_wandb_history(second_attempt)
    train_rows = [row for row in rows if "train/loss" in row]
    assert [row["trainer/step"] for row in train_rows] == [2]


def test_cancelled_startup_exports_no_step_events(tmp_path):
    config = _make_config(tmp_path, train=_train(tmp_path, steps=2, enable_wandb=True))

    def factory(received, hf_path):
        raise KeyboardInterrupt("cancel before the first step")

    with pytest.raises(KeyboardInterrupt):
        RLTrainer(config, runtime_factory=factory).run()
    attempt = _attempt_dir(config)

    events = _read_jsonl(attempt)
    assert not [event for event in events if event.get("event") == "rl_step"]
    assert not [event for event in events if event.get("event") == "rl_evaluation"]
    scalars = _read_tb_scalars(attempt)
    assert "train/loss" not in scalars
    rows = _read_wandb_history(attempt)
    assert not [row for row in rows if "train/loss" in row]
    state = json.loads((attempt / "run.json").read_text())
    assert state["status"] == "cancelled"


def test_disabled_wandb_keeps_jsonl_and_tensorboard(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path, steps=2,
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    runtime = _FakeRuntime([_trained(1), _trained(2)], record_rollouts=True)

    _run(config, runtime)
    attempt = _attempt_dir(config)

    assert not (attempt / "wandb").exists()
    assert not (attempt / "wandb_state.json").exists()
    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_step"]
    assert len(events) == 2
    scalars = _read_tb_scalars(attempt)
    _assert_tb_series(scalars, "train/loss", [(1, 0.51), (2, 0.51)])
    state = json.loads((attempt / "run.json").read_text())
    assert state["wandb"]["enabled"] is False
    assert state["wandb"]["exporter"] != "pending_task4"


def test_pipeline_deferred_dcp_failure_is_not_reported_durable(tmp_path):
    config = _pipeline_config(
        tmp_path,
        train=_train(
            tmp_path, steps=1, enable_wandb=True,
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    deferred_failure = StepResult(
        state=RunState.FAILED,
        committed_version=0,
        accepted=_SLOTS,
        excluded=0,
        pending=0,
        optimizer_updated=False,
        error="deferred dcp save failed",
        trained_version=1,
        published_version=1,
        rewards={},
        training_metrics=dict(_TRAINING_METRICS),
    )
    runtime = _FakePipelineRuntime([_trained(1)], wait_results={0: deferred_failure}, record_rollouts=True)

    with pytest.raises(RuntimeError, match="deferred dcp save failed"):
        _run(config, runtime)
    attempt = _attempt_dir(config)

    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_step"]
    assert len(events) == 1
    assert events[0]["trained_version"] == events[0]["published_version"] == 1
    assert "checkpoint_saved" not in events[0]
    manifest = json.loads((attempt / "manifest.json").read_text())
    assert manifest["trained_version"] == manifest["published_version"] == 1
    assert manifest["last_durable_checkpoint"] is None
    assert manifest["final_policy_version"] == 0
    event = events[0]
    assert event["state"] == "failed"
    assert "trainer/step" not in event
    # Failed-but-trained: the optimizer really ran, so the manifest stays in
    # the journal (rank arrays verbatim), and the resolved rollout evidence
    # is retained.
    assert event["training_metrics"]["loss"] == [0.5, 0.52]
    assert event["rollout_metrics"]["num_rollouts"] == _SLOTS

    scalars = _read_tb_scalars(attempt)
    assert "train/loss" not in scalars
    _assert_tb_series(scalars, "admission/accepted", [(0, _SLOTS)])
    rows = _read_wandb_history(attempt)
    assert not [row for row in rows if "train/loss" in row]


def test_nonfinite_training_value_counted_and_kept_out_of_scalar_sinks(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path, steps=1, enable_wandb=True,
            logging={"rl": RLDiagnosticsConfig(record_rollouts=True)},
        ),
    )
    metrics = _combined_training_metrics(({"loss": float("inf")}, {}))
    runtime = _FakeRuntime([_trained(1, metrics=metrics)], record_rollouts=True)

    _run(config, runtime)
    attempt = _attempt_dir(config)

    # The inf rank value never reaches the scalar sinks; the bounded
    # nonfinite counter does, and finite keys are unaffected.
    scalars = _read_tb_scalars(attempt)
    assert "train/loss" not in scalars
    _assert_tb_series(scalars, "train/nonfinite_count", [(1, 1)])
    _assert_tb_series(scalars, "train/grad_norm", [(1, 12.0)])
    rows = _read_wandb_history(attempt)
    counter_rows = [row for row in rows if "train/nonfinite_count" in row]
    assert [row["train/nonfinite_count"] for row in counter_rows] == [1]
    assert not [row for row in rows if "train/loss" in row]

    # The JSONL journal keeps the explicit nonfinite representation.
    events = [event for event in _read_jsonl(attempt) if event.get("event") == "rl_step"]
    assert events[0]["training_metrics"]["loss"] == [{"nonfinite": "+inf"}, 0.5]


# ---------------------------------------------------------------------------
# Close ordering and double-failure primary/secondary semantics
# ---------------------------------------------------------------------------


def test_runtime_closes_before_exporter_and_exactly_once(tmp_path, monkeypatch):
    from titaninfra.rl import metrics_export

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1))
    order = []
    runtime = _FakeRuntime([_trained(1)])
    original_runtime_close = runtime.close

    def runtime_close():
        order.append("runtime")
        original_runtime_close()

    runtime.close = runtime_close
    original_exporter_close = metrics_export.RLMetricsExporter.close

    def exporter_close(self):
        order.append("exporter")
        original_exporter_close(self)

    monkeypatch.setattr(metrics_export.RLMetricsExporter, "close", exporter_close)

    _run(config, runtime)

    # The runtime must be fully closed before the exporter, exactly once.
    assert order == ["runtime", "exporter"]
    assert runtime.close_calls == 1


def test_runtime_close_failure_is_primary_over_exporter_close_failure(tmp_path, monkeypatch):
    from titaninfra.rl import metrics_export

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1))
    runtime = _FakeRuntime([_trained(1)])

    def runtime_close():
        runtime.close_calls += 1
        raise RuntimeError("runtime-close-primary")

    runtime.close = runtime_close

    def exporter_close(self):
        self._closed = True
        raise RuntimeError("exporter-close-secondary")

    monkeypatch.setattr(metrics_export.RLMetricsExporter, "close", exporter_close)

    with pytest.raises(RuntimeError, match="runtime-close-primary"):
        _run(config, runtime)
    assert runtime.close_calls == 1


def test_exporter_close_failure_without_primary_marks_run_failed(tmp_path, monkeypatch):
    from titaninfra.rl import metrics_export

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1))
    runtime = _FakeRuntime([_trained(1)])
    order = []
    original_runtime_close = runtime.close

    def runtime_close():
        order.append("runtime")
        original_runtime_close()

    runtime.close = runtime_close

    def exporter_close(self):
        order.append("exporter")
        self._closed = True
        raise RuntimeError("exporter-close-no-primary")

    monkeypatch.setattr(metrics_export.RLMetricsExporter, "close", exporter_close)

    with pytest.raises(RuntimeError, match="exporter-close-no-primary"):
        _run(config, runtime)

    # The runtime still closes exactly once, before the exporter.
    assert order == ["runtime", "exporter"]
    assert runtime.close_calls == 1
    # With no primary, a failed exporter close must not leave the run
    # claiming "completed": the failed status and a failure artifact are
    # persisted before the original close error propagates.
    attempt = _attempt_dir(config)
    state = json.loads((attempt / "run.json").read_text())
    assert state["status"] == "failed"
    failure_files = list((attempt / "failures").glob("*.json"))
    assert failure_files
    failure = json.loads(failure_files[0].read_text())
    assert failure["error_type"] == "RuntimeError"
    assert "exporter-close-no-primary" in failure["error"]


def test_primary_run_failure_kept_when_both_closes_fail(tmp_path, monkeypatch):
    from titaninfra.rl import metrics_export

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1))
    primary = RuntimeError("midrun-primary")
    runtime = _FakeRuntime([], step_error=primary)

    def runtime_close():
        runtime.close_calls += 1
        raise RuntimeError("runtime-close")

    runtime.close = runtime_close

    def exporter_close(self):
        self._closed = True
        raise RuntimeError("exporter-close")

    monkeypatch.setattr(metrics_export.RLMetricsExporter, "close", exporter_close)

    with pytest.raises(RuntimeError, match="midrun-primary"):
        _run(config, runtime)
    assert runtime.close_calls == 1


def test_setup_failure_keeps_original_when_partial_logger_close_fails(tmp_path, monkeypatch):
    from titaninfra.monitoring.adapters import RunTensorBoardConfig
    from titaninfra.rl import metrics_export

    config = _make_config(tmp_path, train=_train(tmp_path, steps=1, enable_wandb=True))
    setup_error = RuntimeError("wandb-setup-failed")
    factory_calls = []

    class _TensorBoard:
        def log(self, metrics, step):
            pass

        def close(self):
            raise OSError("tb-close-failed")

    monkeypatch.setattr(RunTensorBoardConfig, "build", lambda self, *, log_dir, **kwargs: _TensorBoard())
    monkeypatch.setattr(
        metrics_export.RLRunWandBConfig,
        "build",
        lambda self, *, log_dir, **kwargs: (_ for _ in ()).throw(setup_error),
    )

    def factory(received, hf_path):
        factory_calls.append(True)
        return _FakeRuntime([_trained(1)])

    # The setup error stays primary even though cleaning up the partially
    # built TensorBoard logger also fails; provisioning never starts.
    with pytest.raises(RuntimeError, match="wandb-setup-failed"):
        RLTrainer(config, runtime_factory=factory).run()
    assert not factory_calls


def test_warning_failure_does_not_replace_primary(tmp_path, monkeypatch):
    import titaninfra.rl.trainer as rl_trainer_module
    from titaninfra.rl import metrics_export

    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=1),
        evaluation=_evaluation(sample_count=4, interval=1, before_training=True),
    )
    primary = RuntimeError("eval-primary")
    runtime = _FakeRuntime([_trained(1)], rollout_test_error=primary)

    # During the primary evaluation failure, exporting the failed record and
    # even the demoting warning both fail; the primary must still propagate.
    monkeypatch.setattr(
        metrics_export.RLMetricsExporter,
        "export_evaluation",
        lambda self, record: (_ for _ in ()).throw(RuntimeError("export-failed")),
    )
    monkeypatch.setattr(
        rl_trainer_module.logger,
        "warning",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("warning-failed")),
    )

    with pytest.raises(RuntimeError, match="eval-primary"):
        _run(config, runtime)


def test_resource_environment_and_tool_events_reach_real_offline_sinks(tmp_path):
    from titaninfra.monitoring.output import RunOutput
    from titaninfra.monitoring.resources import ResourceJournal, observation_context, phase
    from titaninfra.rl.metrics_export import build_rl_metrics_exporter

    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=1, enable_wandb=True, logging={"diagnostics": {"resources": {"enabled": True}}}),
    )
    exporter = None
    try:
        with RunOutput(config.train, config.model_dump, inferred_task="rl", role="driver", rank=0) as output:
            exporter = build_rl_metrics_exporter(config, output)
            journal = ResourceJournal(output.paths.attempt_root, role="env", rank=0, identity=output.identity)
            try:
                journal.emit({"snapshot": {"cpu": {"available": True, "rss_bytes": 12345}}})
                with observation_context(journal, session="local-session"), phase("tool.call", tool_calls=1):
                    pass
                with observation_context(journal, session="local-session"), phase("env.step"):
                    pass
            finally:
                journal.close()
    finally:
        if exporter is not None:
            exporter.close()
    attempt = _attempt_dir(config)
    events = _read_jsonl(attempt)
    resource_events = [
        event for event in events if event.get("scalars", {}).get("resources/env/rank_0/rss_bytes") == 12345
    ]
    assert len(resource_events) == 1
    event = resource_events[0]
    assert "trainer/step" not in event
    scalars = _read_tb_scalars(attempt)
    assert scalars["resources/env/rank_0/rss_bytes"][0][1] == 12345
    assert scalars["tool/env/rank_0/calls"][0][1] == 1
    rows = _read_wandb_history(attempt)
    rows = [row for row in rows if any(key.startswith(("resources/", "tool/", "env/", "timing/")) for key in row)]
    assert rows
    assert all(
        "system/sample_time" in row and "trainer/step" not in row and "rl/step_serial" not in row for row in rows
    )
    assert any(row.get("resources/env/rank_0/rss_bytes") == 12345 for row in rows)
    assert any(row.get("tool/env/rank_0/calls") == 1 for row in rows)
    assert any("env/env/rank_0/elapsed_seconds" in row for row in rows)


def test_resource_export_uses_one_ordered_sink_batch_and_closes_reader(tmp_path):
    from titaninfra.monitoring.resources import ResourceEventReader
    from titaninfra.rl.metrics_export import RLMetricsExporter

    folder = tmp_path / "host"
    folder.mkdir()
    events = [
        {
            "event": "resource",
            "role": "env",
            "rank": 0,
            "system/sample_time": i + 1,
            "snapshot": {"cpu": {"available": True, "rss_bytes": i}},
        }
        for i in range(10)
    ]
    (folder / "a.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))

    class Sink:
        def __init__(self):
            self.batches = []

        def emit(self, event):
            pytest.fail("resource batch regressed to per-event sink flush")

        def emit_many(self, batch):
            self.batches.append(list(batch))

    sink = Sink()
    exporter = RLMetricsExporter(sink=sink, loggers=[], task="rl", run_id="r", attempt=1)
    exporter.resource_reader = ResourceEventReader(tmp_path)
    exporter.drain_resources()
    assert len(sink.batches) == 1
    assert [row["system/sample_time"] for row in sink.batches[0]] == list(range(1, 11))
    streams = list(exporter.resource_reader.streams.values())
    exporter.close()
    assert all(stream.closed for stream in streams)


def test_system_batch_invalid_scalar_never_emits_or_logs():
    from titaninfra.rl.metrics_export import RLMetricsExporter

    class Sink:
        def emit_many(self, events):
            pytest.fail("invalid batch emitted")

    exporter = RLMetricsExporter(sink=Sink(), loggers=[], task="rl", run_id="r", attempt=1)
    with pytest.raises(ValueError, match="finite"):
        exporter.export_system_many([{"system/sample_time": 1, "scalars": {"resources/x": float("nan")}}])


@pytest.mark.parametrize(
    "lineage_present,explicit",
    [
        (True, None),
        (False, None),
        (True, "logging"),
        (True, "both"),
    ],
)
def test_default_run_id_resume_uses_only_checkpoint_lineage(tmp_path, monkeypatch, lineage_present, explicit):
    from titaninfra.rl.services.trainer import RLTrainerService

    first = _make_config(tmp_path, train=_train(tmp_path, steps=1, enable_wandb=True))
    assert first.train.logging.run_id is None
    captured = []

    def first_factory(config, hf_path):
        captured.append(config)
        return _FakeRuntime([_trained(1)])

    RLTrainer(first, runtime_factory=first_factory).run()
    first_attempt = _attempt_dir(first)
    wandb_id = json.loads((first_attempt / "wandb_state.json").read_text())["run_id"]
    lineage = {"run_id": first_attempt.parent.name, "attempt": 1, "wandb_run_id": wandb_id}
    assert captured[0].train.logging.run_id == lineage["run_id"]
    assert captured[0].train.logging.attempt == 1
    assert captured[0].train.wandb_run_id == wandb_id
    state = {
        "schema_version": 1,
        "state": "committed",
        "policy_version": 1,
        "data_cursor": 2,
        "step_serial": 1,
        "totals": {"accepted": _SLOTS, "excluded": 0, "pending": 0},
    }
    checkpoint = tmp_path / "source" / "step-1"
    # Exercise the production sidecar writer, not a fabricated lineage payload.
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import patch

    # This is the first durable commit. An empty refresh requires an
    # existing committed version and cannot initialize its lineage.
    def save_first_step(*, last_step) -> bool:
        assert last_step is False
        checkpoint.mkdir(parents=True)
        (checkpoint / ".metadata").touch()
        return True

    service = RLTrainerService(captured[0].model_copy(deep=True), str(tmp_path / "base-model"))
    service._config.train.ckpt_subdir = str(checkpoint.parent)
    service._version = 1
    service._engine = SimpleNamespace(num_completed_steps=1, save_checkpoint=save_first_step)
    with (
        patch.object(RLTrainerService, "_ensure_initialized"),
        patch("titaninfra.rl.services.trainer._trainer_rank", return_value=0),
    ):
        assert asyncio.run(service.save_checkpoint(state, optimizer_updated=True, force=True))
    payload = json.loads((checkpoint / "rl_state.json").read_text())
    assert payload["logging_lineage"] == lineage
    if not lineage_present:
        payload.pop("logging_lineage")
        (checkpoint / "rl_state.json").write_text(json.dumps(payload))
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)
    monkeypatch.delenv("WANDB_RESUME", raising=False)
    second = _make_config(tmp_path, train=_train(tmp_path, steps=2, enable_wandb=True, resume_from=str(checkpoint)))
    if explicit:
        second.train.logging.run_id = "user-run"
    if explicit == "both":
        second.train.wandb_run_id = "user-wandb"
    second_configs = []

    def second_factory(config, hf_path):
        second_configs.append(config)
        return _FakeRuntime([_trained(2)], initial_state=state)

    RLTrainer(second, runtime_factory=second_factory).run()
    resumed = {
        "run_id": second_configs[0].train.logging.run_id,
        "attempt": second_configs[0].train.logging.attempt,
        "wandb_run_id": second_configs[0].train.wandb_run_id,
    }
    if explicit:
        assert resumed["run_id"] == "user-run"
        assert resumed["wandb_run_id"] == ("user-wandb" if explicit == "both" else wandb_id)
    elif lineage_present:
        assert resumed["run_id"] == lineage["run_id"]
        assert resumed["attempt"] == 2
        assert resumed["wandb_run_id"] == wandb_id
    else:
        assert resumed["run_id"] != lineage["run_id"]
        assert resumed["wandb_run_id"] != wandb_id
        assert resumed["attempt"] == 1


def _ulp_rank(n, x):
    return {
        "count": n,
        "ulp": {"mean": x, "max": x + 8, "p99": x + 5},
        "abs_diff": {"mean": x / 10},
        "importance_ratio": {"mean": x, "max": x + 4, "p99": x + 2, "nonfinite_count": 0},
        "ess": {"ess": x},
        "tis_shadow": {"mean_weight": x / 2, "clip_fraction": x / 4},
        "sequence": {
            "count": n // 2,
            "geometric_mask_shadow": {"rejected_count": 1},
            "geo_mean_log_ratio": {"max_abs": x},
            "max_abs_log_ratio": {"max": x + 1},
        },
    }


def test_ulp_rank_projection():
    from titaninfra.rl.diagnostics.metrics_projection import axis_for_metrics, train_scalars

    ranks = [_ulp_rank(2, 1), _ulp_rank(6, 3)]
    result = train_scalars({"diagnostics/logprob_ulp": ranks})
    assert axis_for_metrics(result) == "trainer/step"
    assert result == pytest.approx(
        {
            "train/missing_count": 0,
            "train/nonfinite_count": 0,
            "train/ulp_tokens": 8,
            "train/ratio_nonfinite_count": 0,
            "train/ulp_mean": 2.5,
            "train/logprob_abs_diff_mean": 0.25,
            "train/ratio_mean": 2.5,
            "train/ess_mean": 2.5,
            "train/logprob_ess_fraction": 20**2 / (8 * (2**2 / 1 + 18**2 / 3)),
            "train/tis_shadow_mean_weight": 1.25,
            "train/tis_shadow_clip_fraction": 0.625,
            "train/ulp_max": 11,
            "train/ulp_p99_max": 8,
            "train/ratio_max": 7,
            "train/ratio_p99_max": 5,
            "train/seq_count": 4,
            "train/seq_geometric_rejected_count": 2,
            "train/seq_geometric_reject_fraction": 0.5,
            "train/seq_geo_mean_abs_max": 3,
            "train/seq_max_abs_log_ratio": 4,
        }
    )


def test_raw_ess_and_shadow_do_not_overwrite_correction():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    # Local weights [1] and [3, 3, 3]. Each local ESS/N is one.
    a, b = _ulp_rank(1, 1), _ulp_rank(3, 3)
    a["abs_diff"].update(p99=0.12, max=0.12, over_0_1_count=1)
    b["abs_diff"].update(p99=0.07, max=0.08, over_0_1_count=0)
    raw = {"diagnostics/logprob_ulp": [a, {"count": 0}, b]}
    applied = {"correction/tis_clip_fraction": 0.25, "correction/tis_mean_weight": 0.8}
    for metrics in ({**raw, **applied}, {**applied, **raw}):
        result = train_scalars(metrics)
        assert result["train/logprob_ess_fraction"] == pytest.approx(100 / (4 * 28))
        assert result["train/logprob_over_0_1_fraction"] == 0.25
        assert result["train/logprob_abs_diff_p99_max"] == 0.12
        assert result["train/tis_clip_fraction"] == 0.25
        assert result["train/tis_mean_weight"] == 0.8
        assert result["train/tis_shadow_clip_fraction"] == 0.625
    b["importance_ratio"]["nonfinite_count"] = 1
    assert "train/logprob_ess_fraction" not in train_scalars(raw)


def test_ulp_reference_and_k3_projection():
    from titaninfra.rl.diagnostics.metrics_projection import logprob_ulp_scalars

    a = {"count": 2, "near_zero_reference_fraction": 0.5, "kl": {"mean": 0.04, "max": 0.08}}
    b = {"count": 6, "near_zero_reference_fraction": 0.0, "kl": {"mean": 0.02, "max": 0.05}}
    result = logprob_ulp_scalars([a, b, {"count": 0}])
    assert result["train/ulp_near_zero_fraction"] == pytest.approx(0.125)
    assert result["train/kl_k3_mean"] == pytest.approx(0.025)
    assert result["train/kl_k3_max"] == 0.08
    partial = logprob_ulp_scalars([a, {"count": 1, "kl": {"mean": None, "max": None}}])
    assert not {"train/ulp_near_zero_fraction", "train/kl_k3_mean", "train/kl_k3_max"} & partial.keys()


def test_ulp_coverage_and_ratio_collision():
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    key = "diagnostics/logprob_ulp"
    base = {"train/missing_count": 0, "train/nonfinite_count": 0}
    assert train_scalars({}) == base
    assert train_scalars({key: [None], "rank_local_keys": [key]}) == {**base, "train/missing_count": 1}
    result = train_scalars({key: [_ulp_rank(2, 1)], "loss/ratio_mean": 0.9})
    assert result["train/ratio_mean"] == 0.9
    assert result["train/ulp_ratio_mean"] == 1


def test_ulp_partial_and_nonfinite():
    from titaninfra.rl.diagnostics.metrics_projection import logprob_ulp_scalars

    a, b = _ulp_rank(2, 1), _ulp_rank(6, 3)
    seq = b.pop("sequence")
    b["ess"]["ess"] = None
    b["ulp"]["max"] = float("nan")
    b["importance_ratio"].update(mean=None, max=float("inf"), nonfinite_count=2)
    b["tis_shadow"]["nonfinite_input_count"] = 2
    result = logprob_ulp_scalars([a, b])
    assert result["train/ratio_nonfinite_count"] == 2
    assert result["train/ratio_p99_max"] == 5
    assert not {"train/ess_mean", "train/ulp_max", "train/ratio_mean", "train/ratio_max"} & result.keys()
    assert not any(k.startswith("train/seq_") for k in result)
    b.update(sequence=seq, sequence_skip_reason="chunked_loss")
    assert not any(k.startswith("train/seq_") for k in logprob_ulp_scalars([a, b]))


def test_ulp_empty_and_invalid_counts():
    from titaninfra.rl.diagnostics.metrics_projection import logprob_ulp_scalars

    empty = {
        "count": 0,
        "importance_ratio": {"nonfinite_count": None},
        "sequence": {"count": 0, "geometric_mask_shadow": {"rejected_count": 0}},
    }
    assert logprob_ulp_scalars([]) == {}
    assert logprob_ulp_scalars([empty]) == {
        "train/ulp_tokens": 0,
        "train/ratio_nonfinite_count": 0,
        "train/seq_count": 0,
        "train/seq_geometric_rejected_count": 0,
    }
    rank = _ulp_rank(2, 1)
    assert logprob_ulp_scalars([empty, rank]) == logprob_ulp_scalars([rank])
    for invalid in (True, -1, 1.5, None):
        with pytest.raises(ValueError, match="count"):
            logprob_ulp_scalars([{"count": invalid}])


def test_tis_and_async_correction_projection():
    from titaninfra.rl.diagnostics.metrics_projection import TRAINER_AXIS, axis_for_metrics, train_scalars

    metrics = {
        "correction/tis_clip_fraction": [0.1, 0.3],
        "correction/tis_mean_weight": [0.9, 1.1],
        "correction/ess_fraction": [0.8, 0.6],
        "correction/seq_rejected_fraction": [0.0, 0.25],
        "correction/old_policy_logprob_abs_diff_mean": [0.02, 0.04],
        "async/dropped_stale_batches": 1,
        "async/dropped_stale_rollouts": [16, 16],
    }
    result = train_scalars(metrics)
    assert axis_for_metrics(result) == TRAINER_AXIS
    assert result == pytest.approx(
        {
            "train/missing_count": 0,
            "train/nonfinite_count": 0,
            "train/tis_clip_fraction": 0.2,
            "train/tis_mean_weight": 1.0,
            "train/ess_fraction": 0.7,
            "train/tis_seq_rejected_fraction": 0.125,
            "train/old_policy_logprob_abs_diff_mean": 0.03,
            "train/async_dropped_stale_batches": 1,
            "train/async_dropped_stale_rollouts": 16,
        }
    )
    poisoned = train_scalars({"correction/ess_fraction": [0.5, float("nan")]})
    assert "train/ess_fraction" not in poisoned
    assert poisoned["train/nonfinite_count"] == 1


@pytest.mark.parametrize(
    ("right", "expected"),
    [
        ({"mtp/loss": 0.0}, 0.0),
        ({"mtp/loss": 0.5}, None),
        ({"mtp/updated": 0}, None),
        ({"mtp/depth-1/count": 0}, None),
        ({"mtp/loss": float("nan")}, None),
    ],
)
def test_mtp_projection_requires_one_consistent_supervised_rank_value(right, expected):
    from titaninfra.rl.diagnostics.metrics_projection import TRAINER_AXIS, axis_for_metrics, train_scalars

    left = {"mtp/loss": 0.0, "mtp/updated": 1, "mtp/depth-1/count": 8}
    combined = _combined_training_metrics((left, {**left, **right}))
    scalars = train_scalars(combined)
    assert scalars.get("mtp/loss") == expected
    assert "mtp/depth-1/count" not in scalars
    assert "mtp/loss" not in train_scalars(_combined_training_metrics((left, {})))
    assert axis_for_metrics({"mtp/loss": 0.0}) == TRAINER_AXIS
    with pytest.raises(ValueError, match="exactly one axis"):
        axis_for_metrics({"mtp/loss": 0.0, "reward/mean": 1.0})


def test_wandb_defines_mtp_metric_at_the_first_point_only(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from titaninfra.rl.metrics_export import RLWandBLogger, RunWandBLogger

    definitions, rows = [], []

    def initialize(logger, *_args, **_kwargs):
        logger.tag = None
        logger.wandb = SimpleNamespace(
            define_metric=lambda name, **options: definitions.append((name, options)),
            log=rows.append,
        )

    monkeypatch.setattr(RunWandBLogger, "__init__", initialize)
    logger = RLWandBLogger(None, log_dir=str(tmp_path))
    logger.log({"train/loss": 1.0}, 1)
    assert not any(name.startswith("mtp/") for name, _ in definitions)
    logger.log({"mtp/loss": 0.0}, 2)
    logger.log({"mtp/loss": 0.25}, 3)
    assert [(name, spec) for name, spec in definitions if name.startswith("mtp/")] == [
        ("mtp/loss", {"step_metric": "trainer/step"})
    ]
    assert rows[1:] == [{"mtp/loss": 0.0, "trainer/step": 2}, {"mtp/loss": 0.25, "trainer/step": 3}]
