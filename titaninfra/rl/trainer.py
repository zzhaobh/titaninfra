"""Public RLTrainer facade (P2 synchronous Monarch RL MVP, plan Task 3).

The facade is the single public execution entry for RL (design
``2026-11-28-rl-monarch-mvp-design.md`` §4.1): it validates the recipe,
starts the runtime, runs the strictly synchronous step loop over one lazy
dataset iterator, assembles :class:`RLResult` plus the run artifacts, and
shuts the runtime down. It owns no model, no generation, no reward and no
event loop — everything heavy lives behind the runtime seam so this module
stays importable without torch / Monarch / vLLM (pinned by
``tests/rl/test_rl_trainer.py`` and ``tests/rl/test_dependency_boundaries.py``).

Runtime seam (deliberately narrow):

* ``runtime_factory(config, hf_ckpt_path) -> runtime`` is a keyword-only
  **internal test seam, not a user plugin API**. The default
  (:func:`_default_runtime_factory`) lazily imports the Monarch-backed
  runtime from ``titaninfra.rl.runtime.monarch``; injected runtimes remain a narrow
  internal test seam.
* The runtime object is opaque to the facade except for one resume record
  and two synchronous methods: ``initial_state`` — fresh runs expose the
  all-zero ``policy_version`` / ``data_cursor`` / ``step_serial`` mapping,
  resumed runs expose the persisted checkpoint (plus its ``totals``) — and
  ``run_step(samples) -> StepResult`` / idempotent ``close()``. The facade
  validates the record loudly (missing field, negative value, mistyped
  field, or a version past ``train.steps`` fails the run) and reads no data
  at all when the checkpoint already meets the target.
  ``run()`` calls ``close()`` exactly once on every exit path — success, a
  FAILED ``StepResult``, or an exception escaping ``run_step`` (including
  ``KeyboardInterrupt``) — and never rewrites the original exception.

Run artifacts (all local, no network):

* ``run_dir`` — a fresh absolute attempt directory under the shared logging
  root (by default ``config.train.dump_folder/logs/rl``), distinct from ``ckpt_dir``
  (``config.train.ckpt_subdir``), holding:
* ``resolved_config.json`` — the full ``RLConfig.model_dump(mode="json")`` plus a
  ``"sha256"`` key: the hex digest of
  ``hashlib.sha256(json.dumps(model_dump, sort_keys=True).encode("utf-8"))``.
* ``manifest.json`` — the run manifest the design requires: the resume
  starting point (``initial_policy_version`` / ``initial_data_cursor``),
  per-step state/committed_version/accepted/excluded/pending/error plus the raw
  per-group rewards (``rewards``: ``group_id`` → JSON list of finite rollout
  rewards in rollout order; missing entries omitted, never faked as 0.0),
  born-fresh probe token/logprob records and server checksum movement for each
  optimizer update, totals with the accepted + excluded + pending closure, ``failure_rate``
  (failed steps over executed steps, or ``null`` when no step executed) and
  the failure reasons. It is written on success and on every failure past
  run-dir creation — including pre-loop dataset/import failures with empty
  ``step_results`` — and the original exception always propagates. A failed
  run records its failure here and raises; it never collapses into a bare
  "exit 0".

Optional rollout-test preflight: when ``config.rollout_test`` is set, the
facade rolls ``sample_count`` prompts in controller-compatible batches through
the runtime's frozen-policy ``run_rollout_test`` (a dedicated dataset iterator —
the training cursor is never advanced) and computes accuracy from explicit
task-success evidence in rollout metrics. Mean reward remains a separate
diagnostic. Missing success outcomes fail loudly, so shaped reward cannot
masquerade as task accuracy. An accuracy at or
above ``max_accuracy`` rejects the dataset: a warning is logged and the run
stops with ``RuntimeError`` before the first optimizer update. Each batch reports
truncation against all attempted trajectories. Only non-truncated trajectories
contribute to accuracy or mean reward. A fully truncated window reports both
as unavailable and cannot pass the preflight. Setting ``max_truncation_rate``
also rejects a pooled truncation rate at or above the threshold. The manifest
stores this evidence under ``rollout_test``, outside the training totals.

Fixed evaluation: when ``config.evaluation`` is set, the facade snapshots
exactly ``sample_count`` samples from the trusted ``evaluation.dataset`` into
an immutable tuple (a dedicated iterator — the training iterator is never
advanced or rebuilt; duplicate ``sample_id`` values fail loud), then
evaluates frozen policy versions on that fixed snapshot through
``runtime.run_rollout_test(samples, include_groups=True)``: once at the
initial version when ``before_training`` is set, after every real optimizer
update whose committed version hits the ``interval`` boundary, and once at
the final version on normal completion when not already evaluated. Empty
steps never trigger, versions dedup, failed runs never run an extra final
evaluation, and an already-complete resume still gets its single final
evaluation. Every evaluation is validated loudly (COMMITTED at exactly the
evaluated version, count and reward closure, raw rollout-group identity
matching the batch). Manifest ``evaluations`` records carry status /
policy_version / sample_ids, the lightweight
:func:`~titaninfra.rl.diagnostics.rollouts.summarize_rollout_groups` summary, the mean
reward and per-sample rewards. The first evaluation retains only pairing
fields in memory as the baseline. Every later evaluation adds a
``comparison`` from
:func:`~titaninfra.rl.diagnostics.rollouts.paired_prompt_metrics`
(``resamples=config.evaluation.bootstrap_samples``) — raw records never
enter the manifest. A failed evaluation records ``status="failed"`` with the
error and raises. The preflight rollout test and the evaluation compose
freely: separate datasets, iterators and semantics.

Training rollout diagnostics: when ``config.train.logging.rl.record_rollouts`` is
``True``, the runtime bridges ``include_groups`` for training steps and the
facade appends the raw :func:`~titaninfra.rl.diagnostics.rollouts.rollout_json_records`
— full text, token ids and behavior logprobs, never truncated — to
``run_dir/rollouts.jsonl``, one JSON object per line, per step. The captured
MoE routing artifact (base64 artifact bytes) rides along only when
``config.algorithm.expert_replay.record_artifacts`` is set; the default
keeps the legacy records without the heavy field. A committed
step, or a failed step whose metrics show that groups resolved, must carry
raw rollout groups. A failure before any group resolves keeps its original
error and pending counts without fabricating an empty artifact. The default
``False`` never
creates the file, and evaluation raw records never mix into it. All
artifacts stay inside ``run_dir``; nothing touches the network.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from titaninfra.config import AsyncConfig, GRPOConfig, PipelinedConfig, RLConfig, SyncConfig
from titaninfra.config.datasets import _LEGACY_DATASET_CONFIGS
from titaninfra.config.gym import normalize_trusted_path
from titaninfra.config.task_pair import screened_draw_ids
from titaninfra.rl.diagnostics.metrics_projection import step_receipts
from titaninfra.rl.diagnostics.rollouts import (
    paired_prompt_metrics,
    pairing_records,
    rollout_json_records,
    summarize_rollout_groups,
)
from titaninfra.rl.lineage import restored_empty_steps, validate_stream_cursor
from titaninfra.rl.scheduling.controller import RunState, StepResult
from titaninfra.rl.scheduling.pipelined import PipelineCommit
from titaninfra.rl.types import Completion, RolloutGroup, RolloutStatus, Sample

if TYPE_CHECKING:
    from titaninfra.config import AdamWConfig, DistMuonConfig
    from titaninfra.monitoring.lifecycle import RunIdentity
    from titaninfra.monitoring.output import RunOutput
    from titaninfra.planning.inputs import RLInputPlan
    from titaninfra.planning.plan import Candidate
    from titaninfra.planning.shapes import ShapeReport
    from titaninfra.rl.metrics_export import RLMetricsExporter
    from titaninfra.rl.runtime.monarch import MonarchRuntime

__all__ = ["RLResult", "RLTrainer"]

logger = logging.getLogger(__name__)


class _RolloutTestRejected(RuntimeError):
    """Internal carrier: a rejected preflight still lands in the manifest.

    Subclasses :class:`RuntimeError` so the rejection propagates to the
    caller exactly like any other loud run failure while the finished
    ``rejected`` record rides along for the failure-path manifest write.
    """

    def __init__(self, message: str, record: dict[str, Any]) -> None:
        super().__init__(message)
        self.record = record


@dataclasses.dataclass
class RLResult:
    """Result returned after an RL run finishes.

    Preserves :class:`titaninfra.trainer.TrainResult` field semantics and
    order for ``stage`` / ``ckpt_dir`` / ``steps`` / ``model_name`` and adds
    the run artifact locations (``run_dir``, ``manifest_path``) plus the last
    committed policy version. ``steps`` is the number of real optimizer
    updates committed during THIS run (``TrainConfig.steps`` is the total
    target across runs, so a resumed run can finish with fewer), and
    ``stage`` is always ``"rl"``.
    """

    stage: str
    ckpt_dir: str | None
    steps: int
    model_name: str
    run_dir: str
    manifest_path: str
    final_policy_version: int

    def __repr__(self) -> str:
        return (
            f"RLResult(stage={self.stage!r}, "
            f"model={self.model_name!r}, "
            f"steps={self.steps}, "
            f"final_policy_version={self.final_policy_version}, "
            f"run_dir={self.run_dir!r}, "
            f"manifest_path={self.manifest_path!r}, "
            f"ckpt_dir={self.ckpt_dir!r})"
        )


def _default_runtime_factory(
    config: RLConfig,
    hf_ckpt_path: str | None,
    *,
    run_identity: RunIdentity | None = None,
    planned_shapes: ShapeReport | None = None,
    planned_draft: AdamWConfig | DistMuonConfig | None = None,
) -> MonarchRuntime:
    """Build the real Monarch-backed RL runtime.

    Imported lazily inside the function body so this module — and the whole
    ``titaninfra.rl`` package — imports cleanly without loading the heavy
    runtime dependencies.
    """
    from titaninfra.rl.runtime.monarch import build_runtime

    options: dict[str, Any] = {}
    if run_identity is not None:
        options["run_identity"] = run_identity
    if planned_shapes is not None:
        options["planned_shapes"] = planned_shapes
    if planned_draft is not None:
        options["planned_draft"] = planned_draft
    return build_runtime(config, hf_ckpt_path, **options)


_FRESH_INITIAL_STATE: dict[str, Any] = {
    "policy_version": 0,
    "data_cursor": 0,
    "step_serial": 0,
}
"""Resume record of a fresh run: nothing committed, nothing consumed."""


def _validated_initial_state(raw_state: Any, total_steps: int) -> dict[str, Any]:
    """Validate the runtime's ``initial_state`` resume record, loud on any
    contract violation.

    Returns a mapping with ``policy_version`` / ``data_cursor`` /
    ``step_serial`` — ints, nonnegative, the version never past the total
    update target — plus a ``totals`` base (zero unless the persisted record
    carries one). Missing fields raise ``ValueError``; mistyped fields raise
    ``TypeError``; negative values and a version already past ``total_steps``
    raise ``ValueError``. ``raw_state is None`` (runtime without the
    attribute) means a fresh run.
    """
    if raw_state is None:
        raw_state = _FRESH_INITIAL_STATE
    if not isinstance(raw_state, Mapping):
        raise TypeError(
            f"runtime.initial_state must be a mapping, got {type(raw_state).__name__}"
        )
    validate_stream_cursor(raw_state)
    validated: dict[str, Any] = {}
    for key in ("policy_version", "data_cursor", "step_serial"):
        if key not in raw_state:
            raise ValueError(f"runtime.initial_state is missing required field {key!r}")
        value = raw_state[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"runtime.initial_state[{key!r}] must be an int, got {value!r}"
            )
        if value < 0:
            raise ValueError(
                f"runtime.initial_state[{key!r}] must be nonnegative, got {value}"
            )
        validated[key] = value
    if validated["policy_version"] > total_steps:
        raise ValueError(
            f"runtime.initial_state policy_version={validated['policy_version']} "
            f"already meets the total update target train.steps={total_steps}; "
            "nothing left to run"
        )
    totals = raw_state.get("totals")
    if totals is None:
        validated["totals"] = {"accepted": 0, "excluded": 0, "pending": 0}
    else:
        if not isinstance(totals, Mapping):
            raise TypeError(
                "runtime.initial_state['totals'] must be a mapping, "
                f"got {type(totals).__name__}"
            )
        base: dict[str, int] = {}
        for key in ("accepted", "excluded", "pending"):
            value = totals.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"runtime.initial_state['totals'][{key!r}] must be an int, "
                    f"got {value!r}"
                )
            if value < 0:
                raise ValueError(
                    f"runtime.initial_state['totals'][{key!r}] must be "
                    f"nonnegative, got {value}"
                )
            base[key] = value
        validated["totals"] = base
    return validated


def _check_image_cursor(
    state: Mapping[str, Any], ids: tuple[str, ...], consecutive_empty: int, *, algorithm: GRPOConfig,
) -> None:
    """Each draw consumes every prompt. Only nonempty draws publish a new policy."""
    draws, cursor = state["step_serial"], state["data_cursor"]
    version, totals = state["policy_version"], state["totals"]
    prompts, siblings = algorithm.num_prompts_per_step, algorithm.group_size
    slots_per_draw = prompts * siblings
    if (
        not 0 <= version <= draws
        or cursor != prompts * draws
        or cursor > len(ids)
        or totals["pending"]
        or totals["accepted"] + totals["excluded"] != siblings * cursor
        or not 2 * version <= totals["accepted"] <= slots_per_draw * version
        or consecutive_empty > draws - version
    ):
        raise ValueError("Screened image checkpoint has inconsistent data_cursor, draw count, version or totals")


def _check_image_commit(result: StepResult, previous: int) -> None:
    """A screened GRPO update needs at least two admitted siblings and one publication."""
    counts = (result.accepted, result.excluded, result.pending)
    versions = (result.committed_version,)
    if result.optimizer_updated:
        versions += (result.trained_version, result.published_version)
    expected = previous + int(result.optimizer_updated is True)
    if (
        any(type(count) is not int or count < 0 for count in counts)
        or result.pending
        or result.accepted == 1
        or bool(result.accepted) is not result.optimizer_updated
        or result.policy_age not in (None, 0)
        or (
            not result.optimizer_updated
            and (result.trained_version is not None or result.published_version is not None)
        )
        or any(type(version) is not int or version != expected for version in versions)
    ):
        raise RuntimeError("Screened image draw disagrees with the committed policy or admission")


def _ordered_image_samples(iterator: Iterator[Sample], ids: tuple[str, ...]) -> Iterator[Sample]:
    # Check the skipped prefix too. Stop at the final requested ID without
    # probing the source for another record or drawing another prompt.
    for expected, sample in zip(ids, iterator, strict=False):
        if not isinstance(sample, Sample) or sample.sample_id != expected:
            raise ValueError(f"Screened image stream does not match ordered train_ids at {expected!r}")
        yield sample


def _skip_samples(
    iterator: Iterator[Sample],
    data_cursor: int,
    dataset_path: str,
) -> None:
    """Consume the persisted data cursor so resumed runs never replay samples."""
    skipped = 0
    for _ in range(data_cursor):
        try:
            next(iterator)
        except StopIteration:
            raise RuntimeError(
                f"RL dataset {dataset_path!r} exhausted while skipping to "
                f"data_cursor={data_cursor}: only {skipped} samples available"
            ) from None
        skipped += 1


def _resolve_dataset_iterator(
    dataset_path: str,
    dataset_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[Sample]:
    """Resolve the trusted ``"module:attr"`` import path to a sample iterator.

    ``dataset_kwargs`` are keyword arguments handed exactly once to the
    trusted dataset **construction** — a dataset config class is instantiated
    as ``target(**dataset_kwargs)`` and a plain callable factory is invoked as
    ``target(**dataset_kwargs)``. Already-constructed config objects carrying
    ``build()`` and already-built datasets cannot accept them, so a non-empty
    mapping against those shapes raises ``ValueError`` instead of being
    silently dropped. The default empty mapping keeps the legacy
    default-construction semantics for every existing recipe.

    Saved paths for the six former nested configs resolve directly to their
    current classes. Other trusted paths use normal module and attribute
    lookup. The resulting target is handled in this order:

    1. a trusted dataset **class** such as ``ArithmeticDatasetConfig``:
       instantiated with ``dataset_kwargs`` first — ``build`` on the raw
       class would be an unbound method and miss ``self``;
    2. a config object carrying ``build() -> Iterator[Sample]``;
    3. a plain callable factory, invoked exactly once per run (with
       ``dataset_kwargs``);
    4. an already-built, directly iterable dataset object.

    Only the final ``iter()`` touches the dataset object; on an iterator it
    returns the same object without consuming anything.
    """
    kwargs: dict[str, Any] = dict(dataset_kwargs) if dataset_kwargs else {}
    dataset_path = normalize_trusted_path(dataset_path)
    module_name, sep, attr_path = dataset_path.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(
            "environment.dataset must be a trusted 'module:attr' import path, "
            f"got {dataset_path!r}"
        )
    target: Any = _LEGACY_DATASET_CONFIGS.get(dataset_path)
    if target is None:
        target = importlib.import_module(module_name)
        for attr in attr_path.split("."):
            target = getattr(target, attr)

    if isinstance(target, type):
        target = target(**kwargs)
        kwargs = {}
    build = getattr(target, "build", None)
    if callable(build):
        dataset = build()
    elif callable(target):
        dataset = target(**kwargs)
        kwargs = {}
    else:
        dataset = target
    if kwargs:
        raise ValueError(
            f"environment.dataset_kwargs {kwargs!r} could not be applied to "
            f"{dataset_path!r}: the resolved target is already constructed, "
            "so the kwargs have nowhere to go"
        )
    return iter(dataset)


def _take_samples(
    iterator: Iterator[Sample],
    num_prompts: int,
    step_index: int,
    dataset_path: str,
    *,
    refill_buffer: list[Sample] | None = None,
) -> tuple[Sample, ...]:
    """Read in order, retaining partial refill evidence if the source fails."""
    samples: list[Sample] = [] if refill_buffer is None else refill_buffer
    for _ in range(num_prompts):
        try:
            sample = next(iterator)
        except StopIteration:
            if refill_buffer is not None:
                break
            raise RuntimeError(
                f"RL dataset {dataset_path!r} exhausted at step {step_index + 1}: "
                f"needed {num_prompts} prompts for one update"
            ) from None
        if not isinstance(sample, Sample):
            raise TypeError(
                f"RL dataset must yield Sample records, got {type(sample).__name__}"
            )
        samples.append(sample)
    return tuple(samples)


def _fixed_batch_samples(config: RLConfig, *, prompt_groups: int | None = None) -> tuple[Sample, ...]:
    """Materialize one unique batch to reuse with fresh rollouts on every update."""
    iterator = _resolve_dataset_iterator(
        config.environment.dataset,
        config.environment.dataset_kwargs,
    )
    samples = _take_samples(
        iterator,
        config.algorithm.num_prompts_per_step if prompt_groups is None else prompt_groups,
        0,
        config.environment.dataset,
    )
    sample_ids = [sample.sample_id for sample in samples]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(
            "fixed_batch requires unique sample_id values in the training batch, "
            f"got {sample_ids!r}"
        )
    return samples


_TRUNCATION_RATIO_TOLERANCE = 1e-12
"""count/ratio consistency tolerance for preflight truncation evidence."""


def _rollout_test_truncation_evidence(
    result: StepResult, *, batch_index: int, expected_slots: int
) -> tuple[Mapping[str, Any], int, float]:
    """Extract and validate one batch's truncated count/ratio evidence.

    ``result.rollout_metrics`` must be the real
    :func:`~titaninfra.rl.diagnostics.rollouts.summarize_rollout_groups` output of the
    batch the runtime actually resolved: a mapping whose ``num_rollouts``
    closes against ``expected_slots`` (``algorithm.group_size *
    algorithm.num_prompts_per_step``) and whose ``truncated`` block reports a
    finite integer ``count`` and a finite ``ratio`` consistent with that
    count. Missing, forged or internally inconsistent evidence is a loud
    contract error -- truncation can never be inferred or faked as zero.
    """
    where = f"RL rollout test batch {batch_index + 1}"
    metrics = getattr(result, "rollout_metrics", None)
    if metrics is None:
        raise ValueError(
            f"{where} lacks rollout_metrics; missing evidence cannot be treated as zero truncation"
        )
    if not isinstance(metrics, Mapping):
        raise TypeError(
            f"{where} returned rollout_metrics of type "
            f"{type(metrics).__name__}; expected the summarize_rollout_groups "
            "mapping"
        )
    num_rollouts = metrics.get("num_rollouts")
    if isinstance(num_rollouts, bool) or not isinstance(num_rollouts, int):
        raise TypeError(
            f"{where} rollout_metrics['num_rollouts'] must be an int, got "
            f"{num_rollouts!r}"
        )
    if num_rollouts != expected_slots:
        raise ValueError(
            f"{where} rollout_metrics claims num_rollouts={num_rollouts}, "
            f"expected {expected_slots} (algorithm.group_size * "
            "algorithm.num_prompts_per_step); the truncation evidence does "
            "not match the resolved batch"
        )
    truncated = metrics.get("truncated")
    if not isinstance(truncated, Mapping):
        raise TypeError(
            f"{where} rollout_metrics['truncated'] must be a mapping, got "
            f"{type(truncated).__name__}"
        )
    count = truncated.get("count")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(
            f"{where} rollout_metrics['truncated']['count'] must be an int, "
            f"got {count!r}"
        )
    if not 0 <= count <= num_rollouts:
        raise ValueError(
            f"{where} rollout_metrics['truncated']['count'] must be between "
            f"0 and num_rollouts={num_rollouts}, got {count}"
        )
    ratio = truncated.get("ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise TypeError(
            f"{where} rollout_metrics['truncated']['ratio'] must be a "
            f"number, got {ratio!r}"
        )
    ratio = float(ratio)
    if not math.isfinite(ratio):
        raise ValueError(
            f"{where} rollout_metrics['truncated']['ratio'] is non-finite: "
            f"{ratio!r}"
        )
    expected_ratio = count / num_rollouts
    if abs(ratio - expected_ratio) > _TRUNCATION_RATIO_TOLERANCE:
        raise ValueError(
            f"{where} rollout_metrics['truncated'] is internally "
            f"inconsistent: count={count} of num_rollouts={num_rollouts} "
            f"implies ratio {expected_ratio!r}, got {ratio!r}"
        )
    return metrics, count, ratio


def _run_rollout_test_preflight(
    config: RLConfig,
    runtime: Any,
    *,
    data_cursor: int,
    fixed_samples: tuple[Sample, ...] | None = None,
) -> dict[str, Any]:
    """Run the optional preflight rollout test and return its manifest record.

    Pulls ``config.rollout_test.sample_count`` samples through a dedicated
    dataset iterator at the restored data cursor — never the training iterator,
    so a passed preflight leaves the training window unchanged. Batches match the
    controller's ``num_prompts_per_step`` contract. Accuracy is the mean of
    explicit task-success outcomes from each batch's rollout metrics. Missing
    rewards, unknown success outcomes, non-finite rewards and failed results
    are loud contract errors, never silent zeros or shaped-reward substitutes.
    Mean reward remains separate. An accuracy at or above ``max_accuracy`` means the prompts
    cannot move the optimizer: the record is stamped ``rejected`` and a
    :class:`RuntimeError` stops the run before any optimizer update.
    Pool eligible outcomes across batches. Count truncation against all attempts
    even when the optional truncation threshold is disabled.
    """
    rollout_test = config.rollout_test
    if rollout_test is None:
        raise RuntimeError("rollout test preflight requested without a config")
    if fixed_samples is None:
        iterator = _resolve_dataset_iterator(
            config.environment.dataset,
            config.environment.dataset_kwargs,
        )
        _skip_samples(iterator, data_cursor, config.environment.dataset)
    else:
        iterator = iter(fixed_samples)
    rewards: list[float] = []
    success_count = 0.0
    success_known = 0
    step_records: list[dict[str, Any]] = []
    prompts_per_step = config.algorithm.num_prompts_per_step
    expected_rewards = config.train.global_batch_size
    max_truncation_rate = rollout_test.max_truncation_rate
    total_truncated = 0
    total_rollouts = 0
    for index in range(rollout_test.sample_count // prompts_per_step):
        samples = _take_samples(
            iterator, prompts_per_step, index, config.environment.dataset
        )
        result = runtime.run_rollout_test(samples)
        if not isinstance(result, StepResult):
            raise TypeError(
                "runtime.run_rollout_test must return StepResult, "
                f"got {type(result).__name__}"
            )
        step_records.append(
            {
                "index": index,
                "sample_ids": [sample.sample_id for sample in samples],
                "state": result.state.value,
                "accepted": result.accepted,
                "excluded": result.excluded,
                "pending": result.pending,
            }
        )
        if result.state is not RunState.COMMITTED:
            raise RuntimeError(
                f"RL rollout test batch {index + 1} failed: "
                f"{result.error or result.state.value!r}"
            )
        resolved = result.accepted + result.excluded + result.pending
        if resolved != expected_rewards:
            raise ValueError(
                f"RL rollout test batch {index + 1} violated count closure: "
                f"{resolved} resolved rollouts, expected {expected_rewards}"
            )
        rollout_metrics, truncated_count, truncated_ratio = _rollout_test_truncation_evidence(
            result, batch_index=index, expected_slots=expected_rewards
        )
        eligible = rollout_metrics.get("eligible_rollouts")
        if type(eligible) is not int or eligible != expected_rewards - truncated_count:
            raise ValueError(f"RL rollout test batch {index + 1} has inconsistent eligible_rollouts")
        total_truncated += truncated_count
        total_rollouts += expected_rewards
        step_records[-1]["rewards"] = {key: list(values) for key, values in result.rewards.items()}
        step_records[-1]["eligible_rollouts"] = eligible
        step_records[-1]["truncated"] = {"count": truncated_count, "ratio": truncated_ratio}
        # StepResult.rewards retains raw scores for audit, including truncated trajectories.
        batch_rewards = [
            (group["group_id"], value)
            for group in rollout_metrics["rewards"]["per_group"]
            for value in group["rewards"]
        ]
        if len(batch_rewards) != eligible:
            raise ValueError(
                f"RL rollout test batch {index + 1} carried "
                f"{len(batch_rewards)} rewards, expected {eligible}; "
                "missing rewards cannot be treated as accuracy evidence"
            )
        for group_id, value in batch_rewards:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"RL rollout test batch {index + 1} produced a "
                    f"non-finite reward in group {group_id!r}: {value!r}"
                )
            rewards.append(float(value))
        success = rollout_metrics.get("success")
        if not isinstance(success, Mapping):
            raise ValueError(
                f"RL rollout test batch {index + 1} lacks success metrics; "
                "the rubric must provide RubricOutput.success or compatible binary success evidence"
            )
        known = success.get("known")
        unknown = success.get("unknown")
        rate = success.get("rate")
        valid_rate = (
            type(rate) in (int, float) and math.isfinite(rate) and 0.0 <= rate <= 1.0
            if eligible else rate is None
        )
        if type(known) is not int or known != eligible or type(unknown) is not int or unknown != 0 or not valid_rate:
            raise ValueError(
                f"RL rollout test batch {index + 1} has incomplete or invalid task-success evidence: "
                f"known={known!r}, unknown={unknown!r}, rate={rate!r}, expected={eligible} known outcomes"
            )
        if eligible:
            success_count += float(rate) * known
            success_known += known
        step_records[-1]["success"] = {"known": known, "unknown": unknown, "rate": rate}
    accuracy = success_count / success_known if success_known else None
    truncation_rate = total_truncated / total_rollouts
    record: dict[str, Any] = {
        "status": "passed",
        "sample_count": rollout_test.sample_count,
        "num_rollouts": total_rollouts,
        "eligible_rollouts": success_known,
        "truncated_count": total_truncated,
        "truncation_rate": truncation_rate,
        "max_truncation_rate": max_truncation_rate,
        "max_accuracy": rollout_test.max_accuracy,
        "accuracy": accuracy,
        "mean_reward": math.fsum(rewards) / len(rewards) if rewards else None,
        "steps": step_records,
    }
    if accuracy is None:
        record["status"] = "rejected"
        record["error"] = "RL rollout test accuracy unavailable: all trajectories truncated"
        raise _RolloutTestRejected(record["error"], record)
    accuracy_rejected = accuracy >= rollout_test.max_accuracy
    truncation_rejected = max_truncation_rate is not None and truncation_rate >= max_truncation_rate
    if accuracy_rejected and truncation_rejected:
        record["status"] = "rejected"
        logger.warning(
            "RL rollout test rejected the dataset: mean accuracy %.6f reached "
            "max_accuracy %.6f and truncation rate %.6f reached "
            "max_truncation_rate %.6f -- the prompts may be too easy or "
            "already saturated, or the policy hits the length budget too "
            "often; refusing to train before any optimizer update",
            accuracy,
            rollout_test.max_accuracy,
            truncation_rate,
            max_truncation_rate,
        )
        raise _RolloutTestRejected(
            f"RL rollout test accuracy {accuracy:.6f} reached max_accuracy "
            f"{rollout_test.max_accuracy} and truncation rate "
            f"{truncation_rate:.6f} reached max_truncation_rate "
            f"{max_truncation_rate}: dataset may be too easy or too heavily "
            "truncated; refusing to train before any optimizer update",
            record,
        )
    if accuracy_rejected:
        record["status"] = "rejected"
        logger.warning(
            "RL rollout test rejected the dataset: mean accuracy %.6f reached "
            "max_accuracy %.6f — the prompts may be too easy or the policy may "
            "already be saturated, so they cannot move the optimizer; refusing "
            "to train before any optimizer update",
            accuracy,
            rollout_test.max_accuracy,
        )
        raise _RolloutTestRejected(
            f"RL rollout test accuracy {accuracy:.6f} reached max_accuracy "
            f"{rollout_test.max_accuracy}: dataset may be too easy; refusing "
            "to train before any optimizer update",
            record,
        )
    if truncation_rejected:
        record["status"] = "rejected"
        logger.warning(
            "RL rollout test rejected the dataset: truncation rate %.6f "
            "reached max_truncation_rate %.6f -- the frozen-policy rollouts "
            "hit the length budget too often, so the prompts cannot move the "
            "optimizer; refusing to train before any optimizer update",
            truncation_rate,
            max_truncation_rate,
        )
        raise _RolloutTestRejected(
            f"RL rollout test truncation rate {truncation_rate:.6f} reached "
            f"max_truncation_rate {max_truncation_rate}: too many frozen-"
            "policy rollouts truncated; refusing to train before any "
            "optimizer update",
            record,
        )
    return record


def _evaluation_snapshot(config: RLConfig) -> tuple[Sample, ...]:
    """Read exactly ``evaluation.sample_count`` samples into an immutable snapshot.

    A dedicated iterator over the trusted ``evaluation.dataset`` import path
    supplies the fixed prompts — the training iterator is never advanced,
    rebuilt or shared. Every pulled record must be a :class:`Sample` with a
    unique ``sample_id``; exhaustion, wrong types and duplicates are loud
    contract errors, never silent truncation.
    """
    evaluation = config.evaluation
    if evaluation is None:
        raise RuntimeError("evaluation snapshot requested without a config")
    iterator = _resolve_dataset_iterator(evaluation.dataset, evaluation.dataset_kwargs)
    samples: list[Sample] = []
    for _ in range(evaluation.sample_count):
        try:
            sample = next(iterator)
        except StopIteration:
            raise RuntimeError(
                f"RL evaluation dataset {evaluation.dataset!r} exhausted: "
                f"needed {evaluation.sample_count} fixed samples, "
                f"got {len(samples)}"
            ) from None
        if not isinstance(sample, Sample):
            raise TypeError(
                "RL evaluation dataset must yield Sample records, "
                f"got {type(sample).__name__}"
            )
        samples.append(sample)
    sample_ids = [sample.sample_id for sample in samples]
    if len(set(sample_ids)) != len(sample_ids):
        duplicates = sorted({sid for sid in sample_ids if sample_ids.count(sid) > 1})
        raise ValueError(
            "RL evaluation dataset has duplicate sample_id values; the fixed "
            f"snapshot must identify every prompt exactly once: {duplicates}"
        )
    return tuple(samples)


class _FixedEvaluator:
    """Fixed-sample evaluation state: the frozen-policy probe and baseline pairing.

    The snapshot is immutable for the whole run. The shared pool evaluates
    it in one frozen step. Independent workers use training-width batches.
    Each evaluation calls
    ``runtime.run_rollout_test(samples, include_groups=True)`` and validates
    the result loudly (COMMITTED at exactly the evaluated version, count and
    group/rollout structure closure, raw rollout groups whose identities
    match the batch, every present reward finite). Truncations never enter
    reward statistics. A completed task failure can have a real zero reward.
    Infrastructure failures carry no reward. The record reports the
    honest ``scored_rewards``/``expected_rewards`` counts, per-group means
    cover the scored subset (``None`` for a zero-scored group), and an
    all-non-scoreable eligible set fails as no evidence. Fully truncated
    evaluations retain the attempted counts with no mean. The first evaluation
    keeps just the identities, tokens and rewards in memory as the pairing
    baseline; every later evaluation adds a ``comparison`` block from
    :func:`paired_prompt_metrics`. Reward deltas require scored replies
    on both sides. Token identity can include prompts without a score.
    Records land in ``self.records`` for the manifest; raw records never do.
    """

    def __init__(self, config: RLConfig, runtime: Any, snapshot: tuple[Sample, ...]) -> None:
        self._evaluation = config.evaluation
        self._algorithm = config.algorithm
        self._global_evaluation = getattr(getattr(config, "resources", None), "global_rollout_pool", False)
        self._record_artifacts = config.algorithm.expert_replay.record_artifacts
        self._runtime = runtime
        self._snapshot = snapshot
        self._baseline: list[dict[str, Any]] | None = None
        self._baseline_version: int | None = None
        self.records: list[dict[str, Any]] = []
        self.evaluated_versions: set[int] = set()
        self.failed = False

    def _manifest_fields(self, version: int) -> dict[str, Any]:
        return {
            "policy_version": version,
            "sample_ids": [sample.sample_id for sample in self._snapshot],
            "seed": self._evaluation.seed if self._evaluation is not None else None,
            "num_prompts": len(self._snapshot),
            "siblings_per_prompt": self._algorithm.group_size,
            "total_rollouts": len(self._snapshot) * self._algorithm.group_size,
        }

    def _failed_record(self, version: int, exc: BaseException) -> dict[str, Any]:
        return {**self._manifest_fields(version), "status": "failed", "error": str(exc)}

    def run(self, version: int) -> None:
        """Evaluate the frozen ``version`` and append its manifest record.

        On any contract violation or runtime failure the failed record is
        appended and the original exception re-raises loud, aborting the run.
        """
        record: dict[str, Any]
        try:
            record = self._evaluate(version)
        except Exception as exc:
            self.failed = True
            self.records.append(self._failed_record(version, exc))
            raise
        self.records.append(record)
        self.evaluated_versions.add(version)

    def _evaluate(self, version: int) -> dict[str, Any]:
        evaluation = self._evaluation
        if evaluation is None:
            raise RuntimeError("evaluation requested without a config")
        prompts_per_batch = len(self._snapshot) if self._global_evaluation else self._algorithm.num_prompts_per_step
        options: dict[str, Any] = {"include_groups": True}
        if self._global_evaluation:
            options["global_evaluation"] = True
        seed = evaluation.seed
        if seed is not None:
            from titaninfra.rl.services.rollout import evaluation_request_id

            options["request_seed"] = seed
        group_size = self._algorithm.group_size
        expected_slots = group_size * prompts_per_batch
        accepted = 0
        groups: list[RolloutGroup] = []
        for start in range(0, len(self._snapshot), prompts_per_batch):
            batch = self._snapshot[start : start + prompts_per_batch]
            result = self._runtime.run_rollout_test(batch, **options)
            if not isinstance(result, StepResult):
                raise TypeError(
                    "runtime.run_rollout_test must return StepResult, "
                    f"got {type(result).__name__}"
                )
            if result.state is not RunState.COMMITTED:
                raise RuntimeError(
                    f"RL evaluation at policy version {version} failed: "
                    f"{result.error or result.state.value!r}"
                )
            if result.committed_version != version:
                raise ValueError(
                    f"RL evaluation at policy version {version} returned a "
                    "StepResult claiming committed_version="
                    f"{result.committed_version}; the frozen-policy rollout "
                    "must report exactly the evaluated version"
                )
            resolved = result.accepted + result.excluded + result.pending
            if self._global_evaluation and result.pending:
                raise ValueError("global evaluation returned unresolved requests")
            if resolved != expected_slots:
                raise ValueError(
                    f"RL evaluation at policy version {version} violated "
                    "count closure: accepted + excluded + pending = "
                    f"{result.accepted} + {result.excluded} + "
                    f"{result.pending} = {resolved}, expected {expected_slots} "
                    "(algorithm.group_size * evaluation batch length)"
                )
            batch_groups = getattr(result, "rollout_groups", None)
            if batch_groups is None:
                raise ValueError(
                    "runtime.run_rollout_test(..., include_groups=True) "
                    "returned a StepResult without rollout_groups; the raw "
                    "frozen-policy groups are required evaluation evidence"
                )
            batch_groups = tuple(batch_groups)
            if len(batch_groups) != len(batch):
                raise ValueError(
                    f"RL evaluation at policy version {version} carried "
                    f"{len(batch_groups)} rollout groups for "
                    f"{len(batch)} prompts; group identity must mirror the batch"
                )
            # Lengths were verified equal immediately above.
            for group, sample in zip(batch_groups, batch, strict=True):
                if not isinstance(group, RolloutGroup):
                    raise TypeError(
                        "rollout_groups must contain RolloutGroup records, "
                        f"got {type(group).__name__}"
                    )
                if group.sample_id != sample.sample_id:
                    raise ValueError(
                        f"RL evaluation at policy version {version} returned "
                        f"a group for sample {group.sample_id!r} where "
                        f"{sample.sample_id!r} was submitted; rollout group "
                        "identity must match the evaluated batch"
                    )
                if len(group.rollouts) != group_size:
                    raise ValueError(
                        f"RL evaluation group {group.group_id!r} carries "
                        f"{len(group.rollouts)} rollouts, expected "
                        f"group_size={group_size}"
                    )
                if self._global_evaluation:
                    for rollout in group.rollouts:
                        if rollout.status in (RolloutStatus.ERROR_INFRA, RolloutStatus.ERROR_TIMEOUT):
                            raise RuntimeError(f"global evaluation {sample.sample_id!r} failed with {rollout.status}")
                        if (
                            rollout.sample_id != sample.sample_id
                            or rollout.policy_version != version
                            or any(turn.completion.policy_version != version for turn in rollout.turns)
                        ):
                            raise ValueError(f"global evaluation slot identity mismatch for {sample.sample_id!r}")
                if seed is not None:
                    for sibling, rollout in enumerate(group.rollouts):
                        expected = evaluation_request_id(seed, sample.sample_id, sibling)
                        for turn_index, turn in enumerate(rollout.turns):
                            actual = turn.completion.request_id
                            if not isinstance(actual, str) or actual not in (
                                expected,
                                f"{expected}-turn-{turn_index}",
                            ):
                                raise RuntimeError(
                                    "runtime ignored evaluation.seed request plan for "
                                    f"{sample.sample_id!r}, sibling {sibling}"
                                )
            reward_values = [
                value
                for values in result.rewards.values()
                for value in values
            ]
            for value in reward_values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"RL evaluation at policy version {version} produced "
                        f"a non-finite reward: {value!r}"
                    )
            accepted += result.accepted
            groups.extend(batch_groups)
        summary = summarize_rollout_groups(groups, accepted_trajectories=accepted)
        scored_rewards = sum(group["num_rewards"] for group in summary["rewards"]["per_group"])
        if scored_rewards == 0 and summary["eligible_rollouts"]:
            raise ValueError(
                f"RL evaluation at policy version {version} carried no scored "
                "rollout at all; an all-non-scoreable evaluation is not "
                "evaluation evidence"
            )
        pairs = pairing_records(groups)
        record: dict[str, Any] = {
            "status": "ok",
            **self._manifest_fields(version),
            "mean_reward": summary["rewards"]["mean"],
            "rewards": {
                group["sample_id"]: group["mean"]
                for group in summary["rewards"]["per_group"]
            },
            "eligible_rollouts": summary["eligible_rollouts"],
            "scored_rewards": scored_rewards,
            "expected_rewards": self._algorithm.group_size * len(self._snapshot),
            "summary": summary,
        }
        from titaninfra.rl.datasets.geometry3k import is_geometry3k_dataset

        geometry = is_geometry3k_dataset(evaluation.dataset)
        if evaluation.seed is not None and (
            geometry or (self._record_artifacts and all(len(r.turns) <= 1 for g in groups for r in g.rollouts))
        ):
            # Preserve one compact receipt per original slot, including missing
            # generations. Keep text, token arrays and images out of the manifest.
            def digest(values):
                payload = json.dumps(values, separators=(",", ":"), allow_nan=False)
                return hashlib.sha256(payload.encode()).hexdigest()

            slots = []
            for group in groups:
                for sibling, rollout in enumerate(group.rollouts):
                    completion = rollout.turns[0].completion if len(rollout.turns) == 1 else None
                    slots.append(
                        {
                            "sample_id": rollout.sample_id,
                            "sibling": sibling,
                            "status": rollout.status.value,
                            "policy_version": rollout.policy_version,
                            "completion_version": completion.policy_version if completion else None,
                            "request_id": completion.request_id if completion else None,
                            "sampling_seed": completion.sampling_seed if completion else None,
                            "token_ids_sha256": digest(completion.token_ids) if completion else None,
                            "logprobs_sha256": digest(completion.behavior_logprobs) if completion else None,
                            "finish_reason": completion.finish_reason if completion else None,
                            "generated_tokens": len(completion.token_ids) if completion else 0,
                            "reward": rollout.reward.reward if rollout.reward is not None else None,
                        }
                    )
            record["validation_slots"] = slots
        if self._baseline is None:
            self._baseline = pairs
            self._baseline_version = version
        else:
            paired = paired_prompt_metrics(
                self._baseline,
                pairs,
                resamples=evaluation.bootstrap_samples,
            )
            record["comparison"] = {
                "baseline_policy_version": self._baseline_version,
                "num_samples": paired["num_samples"],
                "num_reward_samples": paired["num_reward_samples"],
                "reward_mean": paired["reward_mean"],
                "bootstrap_ci": paired["bootstrap_ci"],
                "identical_token_sequences": paired["identical_token_sequences"],
                "reward_transitions": paired["reward_transitions"],
            }
        return record


def _zero_variance_reward_mean(
    result: StepResult, *, expected_groups: int, expected_slots: int
) -> float | None:
    """Warn only about scored, eligible groups with enough siblings to compare."""
    metrics = result.rollout_metrics
    if not metrics or metrics.get("num_groups") != expected_groups or metrics.get("num_rollouts") != expected_slots:
        return None
    groups = metrics.get("rewards", {}).get("per_group")
    if not groups or any(group["num_rewards"] < 2 or group["std"] != 0.0 for group in groups):
        return None
    if sum(group["num_rewards"] for group in groups) != metrics.get("eligible_rollouts"):
        return None
    return metrics["rewards"]["mean"]


def _probe_record(probe: Completion | tuple[Completion, ...]) -> dict[str, Any] | list[dict[str, Any]]:
    """Serialize one probe or every replica's probe without dropping evidence."""
    probes = (probe,) if isinstance(probe, Completion) else probe
    if not probes or any(not isinstance(item, Completion) for item in probes):
        raise TypeError(f"probe must be a Completion or a nonempty tuple of Completions, got {probe!r}")
    records = [
        {
            "request_id": item.request_id,
            "policy_version": item.policy_version,
            "token_ids": list(item.token_ids),
            "behavior_logprobs": list(item.behavior_logprobs),
            "finish_reason": item.finish_reason,
        }
        for item in probes
    ]
    return records[0] if isinstance(probe, Completion) else records


def _step_record(
    index: int, samples: tuple[Sample, ...], result: StepResult
) -> dict[str, Any]:
    """One manifest entry mirroring the StepResult fields verbatim.

    ``sample_ids`` pins the actual training batch the step consumed, and
    ``rollout_metrics`` / ``training_metrics`` / ``weight_ulp_metrics`` carry
    the step's metric evidence when the runtime attaches them (``None`` until
    the fields exist). ``weight_ulp_metrics`` is the publish-receipt ULP
    manifest, serialized as-is — never recomputed, never mixed into the
    weight-verification checksum structure. ``rewards`` is the per-group raw
    reward observability from the step: a JSON object mapping each resolved
    group's ``group_id`` to the list of finite rollout rewards in rollout
    order (missing entries omitted, never faked as 0.0); ``{}`` when the step
    resolved no groups. ``policy_age`` — the consumption-time policy age the
    pipelined controller attaches to every commit — is written only when the
    StepResult carries one: pipeline records gain the field (0 included),
    while synchronous records, whose producer leaves it ``None``, stay
    byte-identical.
    """
    record = {
        "index": index,
        "sample_ids": [sample.sample_id for sample in samples],
        "state": result.state.value,
        "committed_version": result.committed_version,
        "accepted": result.accepted,
        "excluded": result.excluded,
        "pending": result.pending,
        "optimizer_updated": result.optimizer_updated,
        "error": result.error,
        "rewards": {
            group_id: list(values) for group_id, values in result.rewards.items()
        },
        "weight_verification": (
            dataclasses.asdict(result.weight_verification)
            if result.weight_verification is not None
            else None
        ),
        "probe": _probe_record(result.probe) if result.probe is not None else None,
        "rollout_metrics": getattr(result, "rollout_metrics", None),
        "training_metrics": getattr(result, "training_metrics", None),
        "weight_ulp_metrics": getattr(result, "weight_ulp_metrics", None),
    }
    record.update(step_receipts(result))
    if result.phase_seconds is not None:
        record["phase_seconds"] = result.phase_seconds
    if result.policy_age is not None:
        record["policy_age"] = result.policy_age
    if getattr(result, "dropped_stale", False):
        record["dropped_stale"] = True
    return record


def _append_rollout_records(
    run_dir: Path, groups: tuple[RolloutGroup, ...], *, record_artifacts: bool, record_cache: bool = False
) -> None:
    """Append one step's raw rollout records to ``run_dir/rollouts.jsonl``.

    Records come straight from :func:`rollout_json_records`: original token
    ids, behavior logprobs, finish/stop reasons and message text are
    preserved verbatim, never truncated, one JSON object per line. The
    base64 routing artifact rides along only when ``record_artifacts`` is
    set (``config.algorithm.expert_replay.record_artifacts``); the default
    keeps the legacy records without the heavy field.
    """
    path = run_dir / "rollouts.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        for record in rollout_json_records(groups, record_artifacts=record_artifacts, record_cache=record_cache):
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _resolve_run_effort(config: RLConfig) -> RLConfig:
    """Default bare Mini recipes at launch, before hashing.

    Loading an archived config for replay must not change its serialized
    identity. Older jobs without an effort used the native template default.
    The trainer still verifies the committed sidecar and embedded DCP state.
    """
    if (
        config.model.name != "inkling2_loop/Mini"
        or config.generator.image_inputs
        or config.rollout.effort is not None
        or config.renderer.reasoning_effort is not None
    ):
        return config

    from titaninfra.data.inkling2_effort import INKLING_EFFORTS
    from titaninfra.rl.checkpoint_integrity import SIDECAR_NAME, bound_resume_location, latest_checkpoint_step

    train = config.train
    if train.resume_from:
        root, step = bound_resume_location(Path(train.resume_from))
    else:
        root, step = Path(train.dump_folder) / train.ckpt_subdir, None
    if step is None:
        step = latest_checkpoint_step(root)
    minimum = float(INKLING_EFFORTS["none"])
    if step is not None:
        path = root / f"step-{step}" / SIDECAR_NAME
        if not path.is_file():
            return config
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError(f"committed sidecar {path} must hold a JSON object")
        binding = state.get("renderer_effort")
        if not isinstance(binding, dict) or type(binding.get("effort")) is not float or binding["effort"] != minimum:
            return config
    rollout = config.rollout.model_copy(update={"effort": minimum})
    return config.model_copy(update={"rollout": rollout})


class RLTrainer:
    """Synchronous public execution facade for P2 RL runs.

    Args:
        config: the frozen :class:`RLConfig` recipe (shared ModelConfig /
            TrainConfig identity, token_mean GRPO or PPO, controlled
            sampling). PPO executes either the default critic-free
            ``batch_mean`` arm or the actor-critic arm
            (``advantage_estimator="gae"`` with an explicit
            :class:`~titaninfra.config.CriticConfig`): the shared-backbone
            value head, the no-grad value pre-pass, token-level GAE targets
            and the value loss all run inside the synchronous trainer
            transaction — one backward and one optimizer step update actor
            and value head together. The actor-critic arm is
            synchronous-only: pipelined schedules and PP/CP/TP/MTP model
            configurations are loud configuration errors. R3 expert replay
            composes with every synchronous arm — GRPO, critic-free PPO and
            (since Task 5) actor-critic PPO, whose value pre-pass replays the
            identical routed experts as the training forward.
        hf_ckpt_path: resolved path to the pinned HF snapshot; passed through
            verbatim to the runtime factory (the facade never touches it).
        runtime_factory: keyword-only **internal test seam** — the default
            builds the real Monarch-backed runtime lazily; tests inject a
            fake. Not a user plugin API: it can never be passed positionally
            and constructing this facade has no side effects (no factory
            call, no filesystem access) until :meth:`run` starts.

    Screened image GRPO consumes each ordered prompt once, in draws of
    ``algorithm.num_prompts_per_step``. Its ``config.train.steps`` counts draws
    across runs, including empty draws. ``RLResult.steps`` still counts only
    this invocation's updates.

    For other recipes, :meth:`run` treats ``config.train.steps`` as the total
    update target across runs. It validates the runtime's ``initial_state`` resume record
    first — ``policy_version`` / ``data_cursor`` / ``step_serial`` plus the
    persisted ``totals`` when present — and fails loud on any violation. The
    loop then runs until the persisted version plus this run's updates
    reaches the target: resumed runs skip the persisted data cursor without
    replaying samples, manifest step indexes continue from the persisted
    serial, totals continue from the persisted record, an already-complete
    checkpoint (initial version == target) runs zero updates and reads no
    data, and ``RLResult.steps`` counts only this run's updates. Per call
    the loop draws ``algorithm.num_prompts_per_step`` samples. Synchronous
    GRPO can request one bounded refill from the same stream when
    ``max_candidate_groups`` is set. The transaction includes every
    consumed sample, even a rejected group. COMMITTED results with
    ``optimizer_updated=False`` (empty steps) do not count toward the
    update target; the run tolerates at most
    ``schedule.max_consecutive_empty_steps`` consecutive ones before failing
    loud. A ``StepResult`` whose state is not ``RunState.COMMITTED`` stops
    the loop, is recorded in the manifest, and surfaces as ``RuntimeError``
    — a failed step never masquerades as a successful run and is never
    retried as an empty step. External exceptions propagate unchanged.
    """

    def __init__(
        self,
        config: RLConfig,
        hf_ckpt_path: str | None = None,
        *,
        runtime_factory: Callable[[RLConfig, str | None], Any] | None = None,
    ) -> None:
        if not isinstance(config, RLConfig):
            raise TypeError(
                f"RLTrainer expects an RLConfig recipe, got {type(config).__name__}"
            )
        if hf_ckpt_path is not None and not isinstance(hf_ckpt_path, str):
            raise TypeError(
                f"hf_ckpt_path must be a string or None, got {hf_ckpt_path!r}"
            )
        self._config = config
        self._hf_ckpt_path = hf_ckpt_path
        self._runtime_factory: Callable[..., MonarchRuntime] = runtime_factory or _default_runtime_factory
        self._uses_default_runtime = runtime_factory is None
        self._cache_workers_stopped = False
        self._admitted: Candidate | None = None
        self._inputs: RLInputPlan
        self._plan_devices: dict[int, str] = {}

    def run(self) -> RLResult:
        """Bind a fresh invocation so a failed or repeated run cannot mutate the requested recipe."""
        import copy

        invocation = copy.copy(self)
        snapshot = invocation._validated_recipe()
        invocation._bind_allocation(snapshot)
        invocation._config = _resolve_run_effort(snapshot)
        if not invocation._uses_default_runtime:
            return invocation._run_with_output()

        from titaninfra.compile_cache.launch import training_cache

        config = invocation._config
        # Keep the lease until the managed runtime and all its GPU workers close.
        with training_cache(config.model, config.train, rl=config) as cache:
            result = invocation._run_with_output()
            if cache is not None:
                cache.reusable = cache.reusable and invocation._cache_workers_stopped
            return result

    def _validated_recipe(self) -> RLConfig:
        """Check edits before reading recovery state. A dict round trip loses omitted-field provenance."""
        snapshot = RLConfig.model_validate(self._config.model_copy(deep=True))
        if snapshot.model.lora is not None and self._uses_default_runtime:
            # The standalone merged reference cannot publish distributed training shards.
            raise ValueError("model.lora requires a verified merged policy publisher for online RL")
        if snapshot.mtp is not None and self._uses_default_runtime:
            from titaninfra.config.mtp import validate_mtp_assets

            validate_mtp_assets(snapshot.mtp)
        return snapshot

    def _bind_allocation(self, snapshot: RLConfig) -> None:
        """Use the admitted input plan or resolve the same policy for a direct launch."""
        from titaninfra.planning.admission import bind_launch
        from titaninfra.planning.inputs import RLInputPlan, plan_inputs

        self._admitted = bind_launch(rl=snapshot)
        inputs = (
            self._admitted.inputs
            if self._admitted is not None
            else plan_inputs(snapshot.model, snapshot.train, dp=None, rl=snapshot)
        )
        if not isinstance(inputs, RLInputPlan) or inputs.prompt_groups is None or inputs.group_size is None:
            raise ValueError("RL execution requires a rollout input plan with prompt groups and group size.")
        self._inputs = inputs
        if not self._uses_default_runtime and self._admitted is None:
            return

        from titaninfra.rl.runtime.monarch import resolve_device_ids

        devices = resolve_device_ids(snapshot.resources, check_available=self._uses_default_runtime)
        if self._uses_default_runtime and snapshot.train.accelerator_graph in ("all_groups", "per_group"):
            # A visible CUDA device count does not imply graph support (for example, on ROCm).
            # The worker rechecks the bound spec and device when it builds the engine.
            from torchtitan.distributed.accelerator_graph import accelerator_graphs_supported

            from titaninfra.config._execution import resolve_execution

            resolve_execution(snapshot.train, rl=snapshot, graphs_supported=accelerator_graphs_supported())
        if self._admitted is not None:
            logical = snapshot.resources.device_ids or range(len(devices))
            self._plan_devices = dict(zip(map(int, logical), devices, strict=True))

    def _build_exporter(self, output: RunOutput) -> RLMetricsExporter:
        """Persist the approved plan before opening monitoring or provisioning any actors."""
        from titaninfra.rl.metrics_export import build_rl_metrics_exporter

        if self._admitted is not None:
            from titaninfra.monitoring.preflight import plan_record

            output.state["preflight"] = plan_record(
                self._admitted, self._config.model, self._config.train, rl=self._config
            )
            output.persist()
        return build_rl_metrics_exporter(self._config, output)

    def _build_runtime(self, output: RunOutput) -> MonarchRuntime:
        """Only the default factory takes driver identity and optional admitted layouts."""
        if not self._uses_default_runtime:
            return self._runtime_factory(self._config, self._hf_ckpt_path)
        shapes = self._admitted.shapes if self._admitted is not None else None
        options: dict[str, Any] = {"planned_shapes": shapes} if shapes is not None and shapes.layouts else {}
        if self._admitted is not None and self._config.mtp is not None and self._config.mtp.detached:
            options["planned_draft"] = self._admitted.draft_optimizer
        return self._runtime_factory(self._config, self._hf_ckpt_path, run_identity=output.identity, **options)

    def _verify_runtime(self, runtime: MonarchRuntime, output: RunOutput, exporter: RLMetricsExporter) -> None:
        """Verify worker topology and performance receipts before reading the recovery cursor."""
        receipt = getattr(runtime, "trainer_performance", None)
        if self._admitted is not None:
            from titaninfra.monitoring.preflight import verify_rl_workers

            if receipt is None:
                raise ValueError("Admitted RL runs require trainer performance receipts")
            output.state["preflight"]["observed"] = verify_rl_workers(
                self._admitted, output.identity, getattr(runtime, "gpu_topology", None), self._plan_devices
            )
        if receipt is not None:
            exporter.bind_trainer_performance(self._config, output, receipt)
        output.persist()

    def _run_with_output(self) -> RLResult:
        """Initialize driver evidence before provisioning, then run the existing transaction loop."""
        import sys

        from titaninfra.config.task_pair import uses_bound_checkpoint
        from titaninfra.monitoring.output import RunOutput
        from titaninfra.rl.lineage import restore_logging_lineage

        restore_logging_lineage(self._config.train, bound=uses_bound_checkpoint(self._config))
        exporter = None
        try:
            with RunOutput(
                self._config.train,
                lambda: self._config.model_dump(mode="json"),
                inferred_task="rl",
                role="driver",
                hf_ckpt_path=self._hf_ckpt_path,
                rank=0,
            ) as output:
                exporter = self._build_exporter(output)
                result = self._run(output, exporter)
            # A best-effort mesh shutdown can return while old writers remain alive.
            if self._uses_default_runtime:
                self._cache_workers_stopped = getattr(output.resource, "teardown_confirmed", False) is True
            return result
        finally:
            # RunOutput.__exit__ has already closed the runtime (exactly
            # once) by the time this runs, so the exporter always closes
            # after the runtime. A close failure with no in-flight primary
            # must not leave the run claiming "completed": the failed status
            # and a failure artifact are persisted before the original close
            # error propagates. With a primary, the close error is demoted
            # to a guarded warning and never replaces it.
            if exporter is not None:
                in_flight = sys.exc_info()[0] is not None
                try:
                    exporter.close()
                except BaseException as close_error:
                    if not in_flight:
                        output.state["status"] = "failed"
                        try:
                            output.failure(close_error)
                        except BaseException:
                            pass
                        try:
                            output.persist()
                        except BaseException:
                            pass
                        raise
                    try:
                        logger.warning("rl metrics exporter close failed", exc_info=True)
                    except BaseException:
                        pass

    def _run(self, output: RunOutput, exporter: RLMetricsExporter) -> RLResult:
        """Run the RL loop and return the run result.

        Validate ``runtime.initial_state`` before reading any training data.
        A fresh stream starts at the first row. Resuming skips the saved
        number of rows in the configured dataset. Completed runs read no
        further rows. A ``SyncConfig`` schedule drives
        sequential ``runtime.run_step`` calls over one lazy dataset iterator
        until the persisted version plus this run's updates reaches
        ``train.steps``. The finite screened recipe stops on the committed
        draw serial instead. A ``PipelinedConfig`` schedule drives the on-policy
        pipeline through ``runtime.prepare_step`` / ``commit_prepared`` /
        ``wait_checkpoint``: the next batch's rollout overlaps the current
        commit's deferred DCP save, a manifest entry lands only after the
        durable wait succeeds, a failed next prepare is deferred until the
        current commit is durable and recorded, and the final update never
        prepares another batch. With ``max_policy_age=1`` the next batch's
        samples instead ride the current commit as ``lookahead_samples`` —
        its rollout overlaps the current batch's optimizer update under the
        pre-publish version — the next iteration commits the drained
        ``commit.next_prepared`` directly (a vacuous step re-prepares the
        same samples publicly), a commit's ``next_error`` is raised only
        after the current commit is durable and recorded, and the manifest
        attaches ``policy_age`` to every step record the controller stamped
        one on (synchronous records never gain the field). Both loops share
        the same step contracts:
        resumed runs skip the persisted data cursor (no replay) and step
        indexes continue from the persisted serial — empty steps
        (COMMITTED with ``optimizer_updated=False``) do not count toward the
        target, and only a bounded streak of them is tolerated
        (``schedule.max_consecutive_empty_steps``) — and exactly one
        ``runtime.close()`` on every exit path (success, failed step, or
        external exception), always as the final runtime call. Every
        returned ``StepResult`` must close its counts
        (``accepted + excluded + pending == group_size *
        consumed_groups``); a malformed one is a loud contract error.
        Writes ``resolved_config.json`` and ``manifest.json`` under a
        fresh absolute attempt ``run_dir`` below the configured logging root.
        When ``config.evaluation`` is set, fixed evaluations run on synchronous,
        age-0 pipelined (pausing prepare-ahead at evaluation boundaries), and
        async schedules; age-1 pipelined schedules reject evaluation. They run
        before training (``before_training``), at ``interval`` boundaries
        after real optimizer updates, and once at the final version on
        normal completion if not already evaluated; each evaluation rolls
        the fixed snapshot through ``runtime.run_rollout_test(samples,
        include_groups=True)`` and lands in the manifest ``evaluations``
        list, and a failed evaluation aborts the run loud. With
        ``config.train.logging.rl.record_rollouts=True``, every training step's
        raw rollout records append to ``run_dir/rollouts.jsonl``. The
        driver-owned ``exporter`` records every step and evaluation in
        ``metrics.jsonl``. Enabled SDKs report durable optimizer commits
        on ``trainer/step`` and executed batches on ``rl/step_serial``,
        each on its own reporting clock. Evaluations use
        ``eval/policy_version``. Empty and failed steps have no commit.
        """
        config = self._config
        train = config.train
        runtime = None
        run_dir = output.paths.attempt_root
        parquet = None
        lance = None
        digest = output.state["resolved_config_sha256"]
        rollout_test_record: dict[str, Any] | None = None
        step_index = -1
        failure_recorded = False
        inputs = self._inputs
        group_mode = inputs.update_target == "eligible_groups"
        target_groups, group_size = inputs.prompt_groups, inputs.group_size
        candidate_limit = inputs.max_candidate_groups if inputs.update_target == "bounded_refill" else None
        draw_limit = inputs.draw_limit
        horizon = train.steps if draw_limit is None else draw_limit
        step_records: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        totals = {"accepted": 0, "excluded": 0, "pending": 0}
        initial_version = 0
        initial_data_cursor = 0
        initial_draw_serial = None
        interrupted = None
        evaluator: _FixedEvaluator | None = None
        samples: tuple[Sample, ...] = ()
        try:
            image_ids = screened_draw_ids(config)
            if draw_limit != (train.steps if image_ids is not None else None):
                raise ValueError("The bound RL draw limit disagrees with the screened training input.")
            runtime = self._build_runtime(output)
            # Register ownership before receipt checks so RunOutput closes even a rejected runtime.
            output.resource = runtime
            output.state["runtime"] = "initialized"
            self._verify_runtime(runtime, output, exporter)
            raw_state = getattr(runtime, "initial_state", None)
            initial_state = _validated_initial_state(raw_state, horizon)
            group_state = (raw_state or {}).get("async_group_state", {}) if group_mode else {}
            if group_mode:
                interrupted = group_state.get("pending_groups", [])
            elif isinstance(config.schedule, AsyncConfig):
                interrupted = (raw_state or {}).get("async_state", {}).get("in_flight", [])
            initial_version = initial_state["policy_version"]
            initial_data_cursor = initial_state["data_cursor"]
            max_empty = config.schedule.max_consecutive_empty_steps
            consecutive_empty = (
                restored_empty_steps(raw_state or {}, max_empty) if isinstance(config.schedule, SyncConfig) else 0
            )
            totals = dict(initial_state["totals"])
            if image_ids is not None:
                initial_draw_serial = initial_state["step_serial"]
                _check_image_cursor(initial_state, image_ids, consecutive_empty, algorithm=config.algorithm)
            # Step indexes continue from the persisted serial: the first new
            # call lands at index step_serial.
            # A bad skipped image prefix is a pre-loop failure, not a new
            # execution of the last draw from the parent checkpoint.
            if image_ids is None:
                step_index = initial_state["step_serial"] - 1
            logger.info(
                "RL run starting: run_dir=%s steps=%d initial_policy_version=%d "
                "initial_data_cursor=%d global_batch_size=%d "
                "resolved_config_sha256=%s hf_ckpt_path=%s",
                run_dir,
                train.steps,
                initial_version,
                initial_data_cursor,
                train.global_batch_size,
                digest,
                self._hf_ckpt_path,
            )
            updates = 0
            iterator: Iterator[Sample] | None = None
            fixed_samples: tuple[Sample, ...] | None = None
            initial_progress = initial_state["step_serial"] if draw_limit is not None else initial_version
            if initial_progress < horizon:
                # An already-complete checkpoint reads no data at all.
                if config.environment.dataset_mode == "fixed_batch":
                    fixed_samples = _fixed_batch_samples(config, prompt_groups=target_groups)
                else:
                    iterator = _resolve_dataset_iterator(
                        config.environment.dataset,
                        config.environment.dataset_kwargs,
                    )
                    if image_ids is not None:
                        iterator = _ordered_image_samples(iterator, image_ids)
                    _skip_samples(iterator, initial_data_cursor, config.environment.dataset)
                if config.rollout_test is not None:
                    # Preflight before the loop: a dedicated iterator keeps
                    # the training cursor untouched, and a rejection raises
                    # before the first run_step/optimizer update. The record
                    # is threaded into the manifest on every exit path.
                    try:
                        rollout_test_record = _run_rollout_test_preflight(
                            config,
                            runtime,
                            data_cursor=initial_data_cursor,
                            fixed_samples=fixed_samples,
                        )
                    except _RolloutTestRejected as rejected:
                        rollout_test_record = rejected.record
                        raise
                    except Exception as exc:
                        rollout_test_record = {
                            "status": "failed",
                            "sample_count": config.rollout_test.sample_count,
                            "max_accuracy": config.rollout_test.max_accuracy,
                            "max_truncation_rate": config.rollout_test.max_truncation_rate,
                            "error": str(exc),
                        }
                        raise

            def interval_due(version: int) -> bool:
                return evaluator is not None and version % config.evaluation.interval == 0

            def run_evaluation(version: int) -> None:
                """Evaluate ``version`` and export the new manifest records.

                The exporter sees every record the evaluator appended —
                including a failed record on the raising path — exactly once.
                When the evaluation itself failed (the primary exception),
                a secondary export error is demoted to a warning so it never
                replaces the primary failure.
                """
                before = len(evaluator.records)
                try:
                    evaluator.run(version)
                except BaseException:
                    for record in evaluator.records[before:]:
                        try:
                            exporter.export_evaluation(record)
                        except BaseException:
                            # The evaluation failure is the primary: a
                            # secondary export error (and even a failing
                            # warning) must never replace it.
                            try:
                                logger.warning("rl evaluation export failed", exc_info=True)
                            except BaseException:
                                pass
                    raise
                for record in evaluator.records[before:]:
                    exporter.export_evaluation(record)

            def evaluate_once(version: int) -> None:
                if evaluator is not None and version not in evaluator.evaluated_versions:
                    run_evaluation(version)

            if config.evaluation is not None:
                # Fixed evaluation: its own dataset iterator snapshots the
                # fixed prompts (never the training iterator), independent of
                # the rollout-test preflight right above.
                evaluator = _FixedEvaluator(
                    config, runtime, _evaluation_snapshot(config)
                )
                if config.evaluation.before_training:
                    # The initial version is evaluated before the first
                    # optimizer update; on an already-complete resume the
                    # post-loop final evaluation dedups against this one.
                    run_evaluation(initial_version)
            diagnostics = output.schedule.rl
            record_rollouts = diagnostics.record_rollouts
            if diagnostics.rollout_lance:
                from titaninfra.rl.diagnostics.lance_driver import LanceDelivery

                lance = LanceDelivery(output, self._hf_ckpt_path)
            if diagnostics.rollout_parquet:
                from titaninfra.rl.diagnostics.parquet import RolloutParquetWriter

                parquet = RolloutParquetWriter(
                    run_dir, diagnostics.rollout_parquet_queue_size,
                    prompt_mode=diagnostics.rollout_parquet_prompt_mode,
                    record_artifacts=config.algorithm.expert_replay.record_artifacts,
                )

            def record_step_result(
                index: int,
                batch: tuple[Sample, ...],
                step_result: object,
                *,
                source_positions: tuple[int, ...] | None = None,
            ) -> StepResult:
                """Validate one finished step and record its evidence.

                All schedules close the same contracts before a step enters the manifest:
                the runtime must return a real ``StepResult``; its counts must
                close (``accepted + excluded + pending == group_size *
                consumed_groups``); with ``logging.rl.record_rollouts``
                a step whose groups resolved must carry the raw rollout
                groups; and the aggregate totals only ever accumulate a
                validated result.
                """
                if not isinstance(step_result, StepResult):
                    raise TypeError(
                        "runtime.run_step must return StepResult, "
                        f"got {type(step_result).__name__}"
                    )
                resolved = (
                    step_result.accepted
                    + step_result.excluded
                    + step_result.pending
                )
                expected_groups = target_groups if inputs.update_target == "fixed_draw" else len(batch)
                expected_slots = group_size * expected_groups
                if resolved != expected_slots:
                    # Count closure is a hard contract: a malformed StepResult
                    # fails loud instead of entering the manifest totals.
                    raise ValueError(
                        f"RL step {index + 1} of {train.steps} violated count "
                        "closure: accepted + excluded + pending = "
                        f"{step_result.accepted} + {step_result.excluded} + "
                        f"{step_result.pending} = {resolved}, expected {expected_slots} "
                        "(algorithm.group_size * consumed prompt groups); "
                        "the runtime returned a malformed StepResult"
                    )
                if image_ids is not None and step_result.state is RunState.COMMITTED:
                    _check_image_commit(step_result, initial_version + updates)
                record = _step_record(index, batch, step_result)
                if source_positions is not None:
                    record["source_positions"] = list(source_positions)
                    record["attempted_groups"] = len(batch)
                if candidate_limit is not None:
                    record.update(
                        candidate_groups=len(batch),
                        refill_groups=len(batch) - target_groups,
                        candidate_budget_exhausted=len(batch) == candidate_limit,
                    )
                step_records.append(record)
                if lance is not None:
                    lance.submit(index + 1, step_result, drawn_groups=len(batch))
                if parquet is not None:
                    groups = getattr(step_result, "rollout_groups", None)
                    if groups is not None:
                        parquet.submit(index + 1, tuple(groups))
                    elif step_result.state is RunState.COMMITTED or step_result.rollout_metrics is not None:
                        raise ValueError(f"missing rollout_groups at step {index + 1} for logging.rl.rollout_parquet")
                if record_rollouts and (
                    step_result.state is RunState.COMMITTED
                    or step_result.rollout_metrics is not None
                ):
                    # A failure after groups resolve retains their raw evidence.
                    # A failure before resolution has no groups to record and
                    # must preserve the original backend error.
                    rollout_groups = getattr(step_result, "rollout_groups", None)
                    if rollout_groups is None:
                        raise ValueError(
                            f"RL step {index + 1} returned a StepResult "
                            "without rollout_groups while "
                            "logging.rl.record_rollouts=True; the raw rollout "
                            "records are required evidence"
                        )
                    _append_rollout_records(
                        run_dir,
                        tuple(rollout_groups),
                        record_artifacts=config.algorithm.expert_replay.record_artifacts,
                        record_cache=config.generator.inkling2_r3_cache_isolation,
                    )
                for key in totals:
                    totals[key] += getattr(step_result, key)
                # Deferred saves have resolved by now. Only a positive storage
                # receipt certifies a checkpoint, even on a committed step.
                exporter.export_step(serial=index, result=step_result)
                return step_result

            def note_empty_step(index: int, step_result: StepResult) -> None:
                """Bookkeep one COMMITTED-but-vacuous step.

                An empty step consumes data but produces no optimizer update:
                it never counts toward the update target, and only a bounded
                streak of them is tolerated
                (``schedule.max_consecutive_empty_steps``). Emits the
                zero-variance dataset warning once the streak reaches the
                configured threshold and fails the run loud past the budget.
                """
                nonlocal consecutive_empty, failure_recorded
                consecutive_empty += 1
                groups = target_groups
                if inputs.update_target != "fixed_draw":
                    groups = step_result.excluded // group_size
                expected_slots = group_size * groups
                reward_mean = _zero_variance_reward_mean(
                    step_result,
                    expected_groups=groups,
                    expected_slots=expected_slots,
                )
                if (
                    reward_mean is not None
                    and step_result.rollout_metrics is not None
                    and consecutive_empty == getattr(config.schedule, "zero_variance_warning_threshold", 4)
                ):
                    logger.warning(
                        "RL dataset may be too easy or insufficiently varied: %d "
                        "consecutive zero-variance steps produced no policy update "
                        "(mean reward %.6f, %d eligible siblings in this step). Consider harder "
                        "or more diverse prompts; the empty-step budget remains %d",
                        consecutive_empty,
                        reward_mean,
                        step_result.rollout_metrics["eligible_rollouts"],
                        max_empty,
                    )
                if consecutive_empty > max_empty:
                    error_text = (
                        f"{consecutive_empty} consecutive empty steps exceeded "
                        f"schedule.max_consecutive_empty_steps={max_empty} "
                        "without an optimizer update"
                    )
                    failures.append({"index": index, "error": error_text})
                    failure_recorded = True
                    raise RuntimeError(f"RL step {index + 1}: {error_text}")

            def account_step(result: StepResult, *, stop_reason: str = "") -> bool:
                """Count a recorded update once. Each schedule still owns its next action."""
                nonlocal updates, consecutive_empty, failure_recorded
                if result.state is not RunState.COMMITTED:
                    if isinstance(config.schedule, AsyncConfig):
                        # The async exception itself is the manifest error, including a sealed input.
                        detail = result.error or ("async group update failed" if group_mode else "async commit failed")
                        raise RuntimeError(f"{stop_reason}: {detail}" if stop_reason else detail)
                    detail = result.error or f"terminal state {result.state.value!r}"
                    failures.append({"index": step_index, "error": detail})
                    failure_recorded = True
                    raise RuntimeError(f"RL step {step_index + 1} of {train.steps} failed: {detail}")
                if (
                    draw_limit is not None
                    and step_index + 1 == draw_limit
                    and result.committed_version > 0
                    and train.logging.save_weights
                    and result.checkpoint_saved is not True
                ):
                    raise RuntimeError("Screened image final draw has no durable checkpoint receipt")
                if not result.optimizer_updated:
                    note_empty_step(step_index, result)
                    return False
                updates += 1
                consecutive_empty = 0
                return True

            def draw_batch(index: int) -> tuple[Sample, ...]:
                if fixed_samples is not None:
                    return fixed_samples
                assert iterator is not None
                return _take_samples(iterator, target_groups, index, config.environment.dataset)

            def checkpoint_options() -> dict[str, bool]:
                if draw_limit is not None:
                    # The final draw may be empty. The controller still has to
                    # persist the last real update and the consumed cursor.
                    if train.logging.save_weights and step_index + 1 == draw_limit:
                        return {"force_checkpoint": True}
                    return {}
                schedule = getattr(train.logging, "checkpoint", None)
                if (
                    train.logging.save_weights
                    and (schedule is None or schedule.save_last)
                    and initial_version + updates + 1 == train.steps
                    and train.steps % train.ckpt_interval
                ):
                    return {"force_checkpoint": True}
                return {}

            def run_with_refill(limit: int) -> StepResult:
                # The facade waits for this single synchronous transaction.
                # Record consumed IDs immediately, even on cancellation.
                used = False
                if iterator is None:
                    raise RuntimeError("GRPO refill requires a live training stream")
                stream = iterator

                def refill(count: int) -> tuple[Sample, ...]:
                    nonlocal samples, used
                    if used or type(count) is not int or not 1 <= count <= limit - target_groups:
                        raise ValueError("refill must be requested once within the remaining candidate budget")
                    used = True
                    extra: list[Sample] = []
                    try:
                        return _take_samples(
                            stream, count, step_index, config.environment.dataset, refill_buffer=extra
                        )
                    finally:
                        samples += tuple(extra)

                return runtime.run_step(samples, refill=refill, **checkpoint_options())

            def commit_prepared(prepared, *, lookahead_samples: tuple[Sample, ...] | None = None) -> PipelineCommit:
                if lookahead_samples is None:
                    commit = runtime.commit_prepared(prepared, **checkpoint_options())
                else:
                    commit = runtime.commit_prepared(prepared, lookahead_samples=lookahead_samples)
                if not isinstance(commit, PipelineCommit):
                    raise TypeError(
                        "runtime.commit_prepared must return PipelineCommit, "
                        f"got {type(commit).__name__}"
                    )
                if not isinstance(commit.result, StepResult):
                    raise TypeError(
                        "runtime.commit_prepared must carry a StepResult, "
                        f"got {type(commit.result).__name__}"
                    )
                return commit

            def finish_pipeline_step(commit: PipelineCommit) -> StepResult:
                # Only the durable reply can enter the manifest. Its failure takes precedence
                # over a cancelled or failed lookahead, which must never be awaited again.
                result = runtime.wait_checkpoint(commit)
                if not isinstance(result, StepResult):
                    raise TypeError(
                        "runtime.wait_checkpoint must return StepResult, "
                        f"got {type(result).__name__}"
                    )
                record_step_result(step_index, samples, result)
                account_step(result)
                return result

            def run_pipeline() -> None:
                """Drive the on-policy pipeline loop (PipelinedConfig only).

                Per committed update: commit the prepared batch, start the
                next prepare while the freshly installed policy is born-fresh
                (never on the final update), await the current durable
                checkpoint, record the manifest entry, then await the next
                prepare — the next batch's rollout overlaps the current
                commit's deferred DCP save. The manifest entry never lands
                before ``wait_checkpoint`` succeeds. A next-batch failure —
                dataset sampling, the prepare bridge or the prepare future —
                is deferred until the current commit is durable and recorded,
                then attributed to the next step. An already-complete resume
                prepares nothing.
                """
                nonlocal step_index, samples
                if initial_version + updates >= train.steps:
                    # An already-complete checkpoint reads no data at all.
                    return
                step_index += 1
                samples = draw_batch(step_index)
                # The first batch has no previous commit to overlap with, so
                # its prepare is awaited immediately; the controller
                # identity-checks the resolved PreparedBatch at commit time.
                prepared = runtime.prepare_step(samples).result()
                while initial_version + updates < train.steps:
                    commit = commit_prepared(prepared)
                    hinted = commit.result
                    # The next batch starts only when this commit claimed
                    # COMMITTED (born-fresh), more updates are needed after
                    # it, and an empty outcome would not already exhaust the
                    # empty-step budget — a doomed batch is never rolled out.
                    should_prepare = (
                        hinted.state is RunState.COMMITTED
                        and (
                            hinted.optimizer_updated
                            or consecutive_empty + 1 <= max_empty
                        )
                        and initial_version
                        + updates
                        + int(hinted.optimizer_updated)
                        < train.steps
                    )
                    next_index = step_index + 1
                    next_samples: tuple[Sample, ...] = ()
                    next_handle = None
                    next_error: Exception | None = None
                    eval_due = hinted.optimizer_updated and interval_due(initial_version + updates + 1)
                    if should_prepare:
                        try:
                            next_samples = draw_batch(next_index)
                            if not eval_due:
                                next_handle = runtime.prepare_step(next_samples)
                        except Exception as exc:
                            # Deferred, never swallowed: the current commit
                            # still becomes durable and is recorded first;
                            # the next batch's failure is then attributed to
                            # the next step, exactly like a prepare future
                            # that fails at ``.result()``.
                            next_error = exc
                    step_result = finish_pipeline_step(commit)
                    if eval_due and step_result.optimizer_updated:
                        evaluate_once(step_result.committed_version)
                    if initial_version + updates >= train.steps:
                        break
                    step_index = next_index
                    samples = next_samples
                    if next_error is not None:
                        raise next_error
                    if should_prepare and next_handle is None:
                        next_handle = runtime.prepare_step(next_samples)
                    if next_handle is None:
                        raise RuntimeError(
                            "pipelined controller committed without preparing "
                            "the next required batch"
                        )
                    prepared = next_handle.result()

            def run_pipeline_age1() -> None:
                """Drive the bounded age-one pipeline loop (``max_policy_age=1``).

                Per committed update: take the next batch's samples BEFORE the
                current commit and hand them to ``commit_prepared`` as the
                lookahead — never on the final update, never when a vacuous
                outcome would already exhaust the empty-step budget, and never
                when the next batch cannot be sampled (that failure is
                deferred exactly like age 0's). The lookahead rollout overlaps
                the current batch's optimizer update inside the controller;
                the facade then awaits the current durable checkpoint, records
                the manifest entry, and commits the drained
                ``commit.next_prepared`` directly — no second prepare ever
                starts for a lookahead batch. A vacuous step starts no
                lookahead, so the same next samples are re-prepared through
                the public ``prepare_step`` bridge under the unchanged
                version. A commit's ``next_error`` (a failed lookahead) is
                raised only after the current commit is durable and recorded,
                attributed to the next step's sample identity. An
                already-complete resume prepares nothing.
                """
                nonlocal step_index, samples
                if initial_version + updates >= train.steps:
                    # An already-complete checkpoint reads no data at all.
                    return
                step_index += 1
                samples = draw_batch(step_index)
                # The first batch has no in-flight train to overlap with, so
                # its prepare is awaited immediately, exactly like age 0.
                prepared = runtime.prepare_step(samples).result()
                while initial_version + updates < train.steps:
                    next_index = step_index + 1
                    next_samples: tuple[Sample, ...] = ()
                    next_error: Exception | None = None
                    lookahead_samples: tuple[Sample, ...] | None = None
                    # The lookahead rides the current commit only when this
                    # step is certainly not the final update — even when it
                    # updates, more updates remain — and a vacuous outcome
                    # would not already exhaust the empty-step budget. The
                    # commit may still turn out vacuous: the controller then
                    # starts no lookahead and the same samples are re-prepared
                    # publicly below.
                    if (
                        initial_version + updates + 1 < train.steps
                        and consecutive_empty + 1 <= max_empty
                    ):
                        try:
                            next_samples = draw_batch(next_index)
                            lookahead_samples = next_samples
                        except Exception as exc:
                            # Deferred, never swallowed: the current commit
                            # still becomes durable and is recorded first; the
                            # next batch's failure is then attributed to the
                            # next step, exactly like a failed lookahead.
                            next_error = exc
                    commit = commit_prepared(prepared, lookahead_samples=lookahead_samples)
                    finish_pipeline_step(commit)
                    if initial_version + updates >= train.steps:
                        break
                    step_index = next_index
                    samples = next_samples
                    if next_error is not None:
                        raise next_error
                    if commit.next_error is not None:
                        # The lookahead failed inside the commit: the current
                        # commit is durable and recorded, so the failure now
                        # propagates attributed to the next step and its
                        # sample identity.
                        raise commit.next_error
                    prepared = commit.next_prepared
                    if prepared is None:
                        # A vacuous step starts no lookahead: re-prepare the
                        # same next samples through the public bridge (the
                        # next batch is born under the unchanged version).
                        if not next_samples:
                            next_samples = draw_batch(step_index)
                            samples = next_samples
                        prepared = runtime.prepare_step(next_samples).result()

            def run_async() -> None:
                from collections import deque

                from titaninfra.rl.scheduling.async_controller import AsyncDrainError

                nonlocal step_index, samples
                queue = deque()
                while initial_version + updates < train.steps:
                    step_index += 1
                    current_version = initial_version + updates
                    window = min(config.schedule.effective_window, train.steps - current_version)
                    if config.resources.global_rollout_pool and config.evaluation is not None:
                        # Global evaluation needs an empty FIFO. Only optimizer
                        # updates advance the version, so an empty draw can refill.
                        interval = config.evaluation.interval
                        window = min(window, interval - current_version % interval)
                    while runtime.in_flight_count < window:
                        batch = draw_batch(step_index + len(queue))
                        runtime.submit_step(batch)
                        queue.append(batch)
                    samples = queue[0]
                    try:
                        result = runtime.commit_next(**checkpoint_options())
                    except AsyncDrainError as exc:
                        # Record the resolved head, never the uncommitted lookahead.
                        try:
                            record_step_result(step_index, samples, exc.result)
                        except Exception as record_error:
                            exc.add_note(f"Recording the failed async step also failed: {record_error}")
                        raise
                    record_step_result(step_index, samples, result)
                    queue.popleft()
                    if account_step(result) and interval_due(result.committed_version):
                        run_evaluation(result.committed_version)

            def run_async_groups() -> None:
                from titaninfra.rl.scheduling.async_controller import AsyncDrainError, AsyncStepResult

                nonlocal step_index, samples
                if initial_version + updates >= train.steps:
                    return
                assert iterator is not None
                pending: dict[int, Sample] = {}
                consumed = {int(key): value for key, value in group_state.get("consumed_positions", {}).items()}
                next_position = initial_data_cursor
                attempts = 0
                attempt_limit = (max_empty + 1) * target_groups
                sealed = False
                stop_reason = ""

                def record_group_result(result: StepResult) -> StepResult:
                    nonlocal samples
                    if not isinstance(result, AsyncStepResult):
                        raise TypeError("group-mode runtime must return AsyncStepResult")
                    positions = result.source_positions
                    if len(set(positions)) != len(positions) or any(pos not in pending for pos in positions):
                        raise ValueError(f"group-mode result returned invalid source positions: {positions!r}")
                    samples = tuple(pending.pop(pos) for pos in positions)
                    if result.rollout_groups is not None and (
                        tuple(group.sample_id for group in result.rollout_groups)
                        != tuple(sample.sample_id for sample in samples)
                    ):
                        raise ValueError("group-mode rollout sample identities do not match audited source positions")
                    return record_step_result(step_index, samples, result, source_positions=positions)

                while initial_version + updates < train.steps:
                    step_index += 1
                    samples = ()
                    current_version = initial_version + updates
                    remaining = train.steps - current_version
                    if train.logging.save_weights:
                        # The current publication replaces the serving weights.
                        # Leave no live actions from the old policy at a saved barrier.
                        remaining = min(remaining, train.ckpt_interval - current_version % train.ckpt_interval)
                        if current_version == 0 and train.enable_first_step_checkpoint:
                            remaining = 1
                    # Only reserve a prefix for a real, non-final save. A rejection
                    # can promote the oldest reservation to fill the current draw.
                    prefetch = (
                        config.schedule.checkpoint_prefetch_groups
                        if remaining == 1 and current_version + 1 < train.steps else 0
                    )
                    available = min(
                        runtime.available_group_slots,
                        remaining * target_groups + prefetch - runtime.in_flight_count,
                        attempt_limit - attempts,
                    )
                    while not sealed and available > 0:
                        try:
                            sample = next(iterator)
                        except StopIteration:
                            if consumed:
                                raise RuntimeError(
                                    "RL dataset exhausted before checking committed async source positions"
                                ) from None
                            stop_reason = f"RL dataset {config.environment.dataset!r} exhausted"
                            runtime.seal_group_input()
                            sealed = True
                            break
                        if not isinstance(sample, Sample):
                            raise TypeError(f"RL dataset must yield Sample records, got {type(sample).__name__}")
                        if next_position in consumed:
                            if sample.sample_id != consumed.pop(next_position):
                                raise ValueError(
                                    f"RL dataset changed at committed async source position {next_position}"
                                )
                            next_position += 1
                            continue
                        if prefetch and runtime.in_flight_count >= target_groups:
                            position = runtime.submit_group(sample, include_groups=True, reserve_for_checkpoint=True)
                        else:
                            position = runtime.submit_group(sample, include_groups=True)
                        if position != next_position:
                            raise ValueError(
                                f"group-mode runtime expected source position {next_position}, got {position}"
                            )
                        pending[position] = sample
                        next_position += 1
                        attempts += 1
                        available -= 1

                    try:
                        result = runtime.commit_next(
                            wait_for_group_progress=True, **checkpoint_options(),
                        )
                    except AsyncDrainError as exc:
                        try:
                            record_group_result(exc.result)
                        except Exception as record_error:
                            exc.add_note(f"Recording the failed async update also failed: {record_error}")
                        raise
                    if result is None:
                        if sealed:
                            samples = tuple(pending.values())
                            raise RuntimeError(f"{stop_reason} before completing RL update {step_index + 1}")
                        if attempts >= attempt_limit:
                            stop_reason = f"RL group attempt limit {attempt_limit} reached"
                            runtime.seal_group_input()
                            sealed = True
                        step_index -= 1
                        continue

                    result = record_group_result(result)
                    if account_step(result, stop_reason=stop_reason):
                        attempts = len(pending)

            def run_sync() -> None:
                nonlocal step_index, samples

                if draw_limit is not None:
                    step_index = initial_state["step_serial"] - 1
                while (step_index + 1 if draw_limit is not None else initial_version + updates) < horizon:
                    step_index += 1
                    samples = ()
                    samples = draw_batch(step_index)
                    result = (
                        runtime.run_step(samples, **checkpoint_options())
                        if candidate_limit is None
                        else run_with_refill(candidate_limit)
                    )
                    step_result = record_step_result(step_index, samples, result)
                    if account_step(step_result) and interval_due(step_result.committed_version):
                        evaluate_once(step_result.committed_version)

            if group_mode:
                run_async_groups()
            elif isinstance(config.schedule, AsyncConfig):
                run_async()
            elif isinstance(config.schedule, PipelinedConfig):
                if config.schedule.max_policy_age == 1:
                    run_pipeline_age1()
                else:
                    run_pipeline()
            else:
                run_sync()

            final_policy_version = (
                step_records[-1]["committed_version"] if step_records else initial_version
            )
            if image_ids is not None and final_policy_version == 0:
                message = "Screened image GRPO exhausted train_ids without an optimizer update"
                failures.append({"index": step_index, "error": message})
                failure_recorded = True
                raise RuntimeError(message)
            # Only normal completion may evaluate an uncovered final version.
            evaluate_once(final_policy_version)
            if parquet is not None:
                parquet.close()
            manifest_path = _write_manifest(
                config,
                run_dir,
                step_records,
                failures,
                totals,
                final_policy_version,
                initial_version,
                initial_data_cursor,
                rollout_test_record,
                evaluator.records if evaluator is not None else None,
                interrupted,
                parquet.counts if parquet is not None else None,
                lance.close() if lance is not None else None,
                initial_draw_serial=initial_draw_serial,
            )
            logger.info(
                "RL run finished: run_dir=%s updates=%d/%d final_policy_version=%d totals=%s",
                run_dir,
                updates,
                train.steps,
                final_policy_version,
                totals,
            )
            return RLResult(
                stage="rl",
                ckpt_dir=train.ckpt_subdir if train.logging.save_weights else None,
                steps=updates,
                model_name=config.model.name,
                run_dir=str(run_dir),
                manifest_path=str(manifest_path),
                final_policy_version=final_policy_version,
            )
        except BaseException as exc:
            if lance is not None:
                lance.close(aborted=True)
            if parquet is not None:
                try:
                    parquet.close(aborted=True)
                except BaseException as writer_error:
                    if str(writer_error) != str(exc):
                        exc.add_note(str(writer_error))
            if not failure_recorded:
                index = step_index if step_index >= 0 else 0
                failures.append({"index": index, "error": str(exc)})
                if (
                    step_index >= 0
                    and not (evaluator is not None and evaluator.failed)
                    and not (step_records and step_records[-1]["index"] == step_index)
                ):
                    # The step that raised externally still counts as an
                    # executed, failed step so the manifest stays closed. An
                    # evaluation failure is run-level evidence only: the
                    # executed steps stay recorded as they actually were. A
                    # step already recorded at this index (e.g. a committed
                    # step whose metrics export then failed) is never
                    # duplicated as a synthetic failed record.
                    last_version = (
                        step_records[-1]["committed_version"]
                        if step_records
                        else initial_version
                    )
                    step_records.append(
                        {
                            "index": step_index,
                            "sample_ids": [sample.sample_id for sample in samples],
                            "state": "failed",
                            "committed_version": last_version,
                            "accepted": 0,
                            "excluded": 0,
                            "pending": 0,
                            "optimizer_updated": False,
                            "error": str(exc),
                            "rewards": {},
                            "weight_verification": None,
                            "probe": None,
                            "rollout_metrics": None,
                            "training_metrics": None,
                            "weight_ulp_metrics": None,
                        }
                    )
            if run_dir is not None:
                # Written on every failure that got past run-dir creation —
                # including pre-loop dataset/import failures with zero
                # executed steps — but a broken manifest write must never
                # mask the original error.
                try:
                    _write_manifest(
                        config,
                        run_dir,
                        step_records,
                        failures,
                        totals,
                        step_records[-1]["committed_version"]
                        if step_records
                        else initial_version,
                        initial_version,
                        initial_data_cursor,
                        rollout_test_record,
                        evaluator.records if evaluator is not None else None,
                        interrupted,
                        parquet.counts if parquet is not None else None,
                        lance.close(aborted=True) if lance is not None else None,
                        initial_draw_serial=initial_draw_serial,
                    )
                except BaseException:
                    try:
                        logger.exception("failed to write RL run manifest for %s", run_dir)
                    except BaseException:
                        pass
            raise
        finally:
            if runtime is not None and isinstance(config.schedule, AsyncConfig):
                runtime.aclose()


def _write_manifest(
    config: RLConfig,
    run_dir: Path,
    step_records: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    totals: dict[str, int],
    final_policy_version: int,
    initial_policy_version: int,
    initial_data_cursor: int,
    rollout_test_record: dict[str, Any] | None = None,
    evaluation_records: list[dict[str, Any]] | None = None,
    interrupted: list[dict[str, Any]] | None = None,
    parquet_counts: dict[str, int] | None = None,
    lance_counts: dict[str, Any] | None = None,
    *,
    initial_draw_serial: int | None = None,
) -> Path:
    """Write the run manifest and return its path.

    Counts close per step and in aggregate: every rollout slot lands in
    exactly one of accepted/excluded/pending, and on a resume the totals
    continue from the persisted record. ``failure_rate`` is failed steps
    over executed steps, or ``None`` when no step executed (a pre-loop
    failure or an already-complete checkpoint) — a missing denominator is
    reported as null, never as 0. The preflight rollout-test record is
    evidence only: it never enters ``step_results`` or the totals, and the
    key stays absent when no preflight ran. ``evaluations`` likewise stays
    evidence-only — fixed-evaluation batches never enter the step records
    or totals — and the key stays absent without ``config.evaluation``;
    failed evaluation records (``status="failed"`` with the error) are
    written on the failure path, raw rollout records never.
    """
    manifest = {
        "stage": "rl",
        "model_name": config.model.name,
        "steps": config.train.steps,
        "final_policy_version": final_policy_version,
        "initial_policy_version": initial_policy_version,
        "initial_data_cursor": initial_data_cursor,
        "totals": dict(totals),
        "failure_rate": (len(failures) / len(step_records)) if step_records else None,
        "failures": list(failures),
        "step_results": list(step_records),
    }
    if initial_draw_serial is not None:
        committed = [row for row in step_records if row["state"] == RunState.COMMITTED.value]
        manifest.update(
            target_draws=config.train.steps,
            initial_step_serial=initial_draw_serial,
            final_step_serial=initial_draw_serial + len(committed),
            final_data_cursor=initial_data_cursor + sum(len(row["sample_ids"]) for row in committed),
            effective_updates=sum(int(row["optimizer_updated"]) for row in committed),
        )
    # A positive initial version is a restored checkpoint replayed to the
    # generators before the runtime is ready. A cold start has no receipts.
    manifest["save_weights"] = config.train.logging.save_weights
    for key in ("trained_version", "published_version"):
        manifest[key] = next(
            (row[key] for row in reversed(step_records) if key in row),
            initial_policy_version or None,
        )
    manifest["last_durable_checkpoint"] = next(
        (row["committed_version"] for row in reversed(step_records) if row.get("checkpoint_saved") is True),
        initial_policy_version or None,
    )
    if interrupted is not None:
        manifest["interrupted"] = interrupted
    if evaluation_records is not None:
        manifest["evaluations"] = list(evaluation_records)
    if rollout_test_record is not None:
        manifest["rollout_test"] = dict(rollout_test_record)
    if parquet_counts is not None:
        manifest["rollout_parquet"] = parquet_counts
    if lance_counts is not None:
        manifest["rollout_lance"] = lance_counts
    path = run_dir / "manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path
