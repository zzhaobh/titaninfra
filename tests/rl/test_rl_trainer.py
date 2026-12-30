"""Contract tests for the public RLTrainer facade (P2 plan Task 3, design §4.1).

Executable specification for ``titaninfra/rl/trainer.py`` — the facade has
landed and these tests pin its public contract: result shape, runtime seam,
step loop, dataset resolution, run artifacts and failure semantics.

Expected public surface (re-exported from ``titaninfra.rl`` per the design's
minimal recipe; implemented in ``titaninfra/rl/trainer.py``):

* ``RLResult`` — a dataclass preserving ``TrainResult``
  (``titaninfra/trainer.py``) field semantics and order for
  ``stage`` / ``ckpt_dir`` / ``steps`` / ``model_name``, extended with
  ``run_dir`` / ``manifest_path`` / ``final_policy_version`` (field order:
  stage, ckpt_dir, steps, model_name, run_dir, manifest_path,
  final_policy_version).
* ``RLTrainer(config, hf_ckpt_path=None, *, runtime_factory=None)`` with a
  strictly synchronous ``run() -> RLResult``. No asyncio, no event loop: the
  facade owns the step loop, the dataset cursor and the result; everything
  heavy lives behind the runtime.

Runtime seam (the only seam, pinned for fakes):

* ``runtime_factory(config, hf_ckpt_path) -> runtime`` is called exactly once
  per ``run()``. It is a keyword-only **internal test seam, not a user plugin
  API**: the default (``None``) selects the real Monarch-backed runtime, the
  parameter must stay keyword-only so it can never be passed positionally,
  and constructing ``RLTrainer`` must be pure (no factory call, no filesystem
  access — the factory fires at ``run()`` start).
* The runtime object is opaque to the facade except for one exposed
  attribute and two synchronous methods: ``initial_state`` — a mapping with
  at least ``policy_version`` / ``data_cursor`` / ``step_serial`` (all zero
  on a fresh run, plus a ``"totals"`` mapping when resuming from a
  checkpoint), read by the facade once after construction — ``run_step(samples)
  -> StepResult`` (the facade never sees asyncio; the real runtime drives its
  private loop internally) and ``close()`` (idempotent). ``run()`` must call
  ``close()`` exactly once on every exit path — success, a FAILED
  ``StepResult``, or an exception escaping ``run_step`` (including
  ``KeyboardInterrupt``) — and the exception/cancellation must propagate
  unchanged.

Run-loop contract pinned here:

* ``config.train.steps`` is the optimizer-update target (design §4.1): the
  loop runs until that many COMMITTED results with ``optimizer_updated=True``
  have returned, strictly sequential. Empty steps (COMMITTED with
  ``optimizer_updated=False``) consume data but never count toward the
  target; more than ``schedule.max_consecutive_empty_steps`` consecutive
  empty steps fail loud (``RuntimeError`` plus manifest evidence). FAILED
  results and exceptions are never retried as empty steps. On success
  ``RLResult.steps`` is the real update count and the final version comes
  only from actual results, then ``close()``.
* Before the loop the facade resolves the training data from the trusted
  import path ``config.environment.dataset`` (``"module:attr"`` syntax). The
  default ``stream`` mode advances one iterator lazily without repeating or
  rewinding samples. Explicit ``fixed_batch`` mode instead materializes one
  unique batch and reuses it with fresh rollouts on every update; resume does
  not skip that fixed batch. The trusted
  target resolves in this order: a dataset **class** (the
  ``ArithmeticDatasetConfig`` shape) is instantiated with defaults first —
  calling ``build`` on the raw class would miss ``self``; a config object
  carrying ``build() -> Iterator[Sample]`` is built; a plain callable factory
  is invoked exactly once per run; an already-built dataset is used as-is.
  Only the final ``iter()`` touches the dataset object (on an iterator it
  returns the same object, consuming nothing).
* A ``StepResult`` with ``RunState.FAILED`` never masquerades as success:
  the loop stops at the first failure, no further update is attempted, the
  failure is recorded in the run manifest, and ``run()`` raises
  ``RuntimeError`` whose message carries the 1-based step index and the
  ``StepResult.error`` text. No ``RLResult`` is returned.
* Every ``StepResult`` must close its counts: ``accepted + excluded +
  pending == algorithm.group_size * algorithm.num_prompts_per_step``.
  A malformed result is a contract error — ``ValueError`` reporting the
  actual vs expected sums, the bogus counts recorded as evidence in the
  manifest (they never enter ``totals``, and the claimed version never
  advances), the runtime closed exactly once.
* A dataset/import failure before the loop still writes the manifest —
  ``step_results`` empty, ``failure_rate`` ``null`` (no computable
  denominator, never a fake 0) — and the original exception propagates
  unchanged with the runtime closed exactly once.
* Resume: ``train.steps`` is the total update target across runs. The loop
  runs until the persisted ``initial_state["policy_version"]`` plus this
  run's updates reaches it — a resume at version 1 with ``steps=2`` executes
  exactly one update and returns ``RLResult.steps == 1``. Samples start
  strictly after ``initial_state["data_cursor"]`` (earlier samples are
  never replayed), manifest step indexes continue from
  ``initial_state["step_serial"]``, totals continue from the persisted
  ``totals``, and the manifest records ``initial_policy_version`` /
  ``initial_data_cursor``. Already complete (initial version == steps): zero
  updates, no data read, no ``run_step`` call, still a complete manifest.
  An initial state past the target, negative, mistyped, or missing fields
  fails loud with the runtime closed exactly once. Fresh (all-zero) behavior
  is unchanged.

Run artifacts (all local, no network):

* ``run_dir`` is an absolute attempt under ``config.train.dump_folder/logs/rl``
  (exactly one logical run and attempt per fresh invocation), distinct from ``ckpt_dir``
  (``== config.train.ckpt_subdir``), and holds two files:
  ``resolved_config.json`` — the full ``RLConfig.model_dump()`` plus a
  ``"sha256"`` key holding the hex digest of
  ``hashlib.sha256(json.dumps(config.model_dump(), sort_keys=True).encode("utf-8"))``;
  and ``manifest.json`` — the run manifest the design requires (accepted /
  excluded / pending closure per step and in ``totals``, plus failure rate
  and reasons, never a bare "exit 0").
* Manifest schema pinned here::

    {
      "stage": "rl",
      "model_name": "<config.model.name>",
      "steps": <config.train.steps>,
      "final_policy_version": <last committed version>,
      "totals": {"accepted": int, "excluded": int, "pending": int},
      "failure_rate": <failed_steps / executed_steps, float; null when no step executed>,
      "failures": [{"index": int, "error": str}, ...],
      "step_results": [
        {"index": int, "state": "committed" | "failed",
         "committed_version": int, "accepted": int, "excluded": int,
         "pending": int, "optimizer_updated": bool, "error": str | null,
         "rewards": {<group_id>: [float, ...], ...}},
        ...
      ],
    }

  Per-step ``rewards`` is raw observability from the step: each resolved
  group's finite rollout rewards as a JSON list in rollout order; rollouts
  without a reward are omitted (never faked as 0.0), so a shorter list marks
  missing entries, and a step that resolved no groups records ``{}``.

Fixed evaluation (``config.evaluation``, pinned here):

* ``config.evaluation`` set means the facade snapshots exactly
  ``evaluation.sample_count`` samples from the trusted
  ``evaluation.dataset`` import path into an immutable tuple (unique
  ``sample_id`` values, loud on duplicates or exhaustion) through a
  dedicated iterator — the training iterator is never advanced or rebuilt.
  Every evaluation batches the snapshot by ``num_prompts_per_step`` and
  calls ``runtime.run_rollout_test(samples, include_groups=True)``; each
  returned ``StepResult`` must be COMMITTED at exactly the evaluated
  version, close its counts, carry finite rewards for every slot, and
  carry raw ``rollout_groups`` whose per-group ``sample_id`` matches the
  batch — every violation is a loud contract error.
* Scheduling: with ``before_training=True`` the initial version is
  evaluated once before any optimizer update; after every real optimizer
  update (``optimizer_updated=True``) whose committed version
  ``% interval == 0`` is reached; and, on normal loop completion, the
  final version is evaluated once if not already evaluated. Empty steps
  never trigger, versions dedup, failed runs never run an extra final
  evaluation, and an already-complete resume still gets its (single)
  final evaluation. ``runtime.close()`` stays exactly-once on every path.
* The manifest gains ``evaluations``: one record per evaluation with
  ``status`` / ``policy_version`` / ``sample_ids``, the lightweight
  :func:`titaninfra.rl.diagnostics.rollouts.summarize_rollout_groups` summary, the
  mean reward and per-sample rewards. The first evaluation keeps its raw
  :func:`rollout_json_records` only in memory as the pairing baseline;
  every later evaluation adds ``comparison`` from
  :func:`paired_prompt_metrics` (``resamples=bootstrap_samples``):
  ``reward_mean`` (with ``mean_delta`` / ``per_sample_delta``),
  ``bootstrap_ci``, ``identical_token_sequences`` and
  ``reward_transitions``. Raw records never enter the manifest. A failed
  evaluation records ``status="failed"`` with the error and re-raises.
* ``rollout_test`` (preflight) and ``evaluation`` compose freely: separate
  datasets, iterators and semantics; ``data_cursor``, ``updates`` and the
  accepted/excluded/pending totals come only from training ``run_step``.

Training rollout diagnostics (``config.train.logging.rl.record_rollouts``):

* With ``record_rollouts=True`` every training ``StepResult`` must carry
  ``rollout_groups`` (the runtime bridges ``include_groups`` from the
  config; the facade passes no training kwarg); the facade appends
  :func:`rollout_json_records` — full text/token ids/logprobs, never
  truncated — to ``run_dir/rollouts.jsonl``, one JSON object per line, per
  step. The default ``False`` never creates the file, and evaluation raw
  records never mix into it. Step records additionally pin the actual
  ``sample_ids`` and the ``rollout_metrics`` / ``training_metrics``
  evidence (``None`` when a field has not landed yet); the legacy
  count/reward/probe fields are unchanged.

Scope limits (deliberate):

* The runtime/controller are fakes returning canned ``StepResult`` records;
  the dataset is the real fixed-seed ``ArithmeticDataset`` (wrapped once in
  a recording adapter to observe lazy pulls). No Monarch, no vLLM, no torch,
  no network, no GPU: those paths are reserved for the remote live cases in
  the plan.

Naming facts pinned for the implementer:

* ``StepResult`` / ``RunState`` come from ``titaninfra.rl.scheduling.controller``
  (landed; imported here directly).
* ``RLTrainer`` / ``RLResult`` must be importable from the package root
  ``titaninfra.rl`` (the design recipe does ``from titaninfra.rl import
  RLTrainer``) and re-exported from ``titaninfra.rl.trainer`` by identity.
* ``FunctionEnvConfig`` carries ``dataset`` / ``dataset_kwargs`` /
  ``dataset_mode`` / ``rollout_fn`` / ``max_turns`` / ``timeout_seconds``.
  ``dataset_mode='stream'`` keeps the original traversal contract;
  ``fixed_batch`` is an explicit opt-in covered by dedicated tests.
* ``SyncConfig.max_consecutive_empty_steps`` (default 8, strictly positive)
  bounds how many consecutive empty steps a run tolerates while waiting for
  real optimizer updates.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

import titaninfra.rl
from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    ArithmeticDatasetConfig,
    DisjointGPUConfig,
    EvaluationConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    LoggingConfig,
    PipelinedConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutConfig,
    RolloutTestConfig,
    StabilityConfig,
    SyncConfig,
    VLLMWeightConfig,
)
from titaninfra.rl import RLResult, RLTrainer
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.scheduling.controller import RunState, StepResult
from titaninfra.rl.scheduling.pipelined import PipelineCommit
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Sample,
    Turn,
)

_GROUP_SIZE = 2
_NUM_PROMPTS = 2

# Trusted import paths from the design's minimal recipe (§4.1); the recording
# adapter below lives in this module so it is resolvable through the same
# "module:attr" mechanism while the real ArithmeticDataset stays the source
# of sample identity and order.
_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"
# A nonexistent path on purpose: the facade must pass it through to the
# runtime factory verbatim and never touch the filesystem itself.
_HF_CKPT_PATH = "/nonexistent/pinned-hf-snapshot"

_RECORDED_PULLS: list[str] = []


class _RecordingDataset:
    """Wraps the real ArithmeticDataset and records lazy iterator pulls."""

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        seed: int = 0
        num_samples: int = 16

        def build(self):
            inner = ArithmeticDatasetConfig(seed=self.seed, num_samples=self.num_samples).build()
            for sample in inner:
                _RECORDED_PULLS.append(sample.sample_id)
                yield sample


_FACTORY_CALLS: list[str] = []

_FRESH_STATE = {"policy_version": 0, "data_cursor": 0, "step_serial": 0}
"""The runtime's initial_state for a fresh run (all-zero resume seam)."""


def _dataset_factory():
    """Trusted-path shape: a plain callable factory (invoked once per run)."""
    _FACTORY_CALLS.append("called")
    return ArithmeticDatasetConfig(seed=0, num_samples=16).build()


_ITERABLE_DATASET = tuple(ArithmeticDatasetConfig(seed=0, num_samples=16).build())
"""Trusted-path shape: an already-built, directly iterable dataset."""

_KWARG_CAPTURES: list[dict] = []


class _KwargCapturingConfig(BaseModel):
    """Records the construction kwargs the facade hands a dataset config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 0
    num_samples: int = 16

    def __init__(self, **data):
        _KWARG_CAPTURES.append(dict(data))
        super().__init__(**data)

    def build(self):
        return ArithmeticDatasetConfig(seed=self.seed, num_samples=self.num_samples).build()


_FACTORY_KWARG_CALLS: list[dict] = []


def _dataset_factory_with_kwargs(*, seed=0, num_samples=16):
    """Trusted-path shape: a plain callable factory accepting dataset kwargs."""
    _FACTORY_KWARG_CALLS.append({"seed": seed, "num_samples": num_samples})
    return ArithmeticDatasetConfig(seed=seed, num_samples=num_samples).build()


def _committed(version: int, rewards: Mapping[str, tuple[float, ...]] | None = None) -> StepResult:
    return StepResult(
        state=RunState.COMMITTED,
        committed_version=version,
        accepted=_GROUP_SIZE * _NUM_PROMPTS,
        excluded=0,
        pending=0,
        optimizer_updated=True,
        error=None,
        rewards=dict(rewards) if rewards else {},
    )


class _FakeRuntime:
    """Implements the pinned runtime protocol; canned StepResults per call.

    ``default_result`` is returned for every call beyond the canned list —
    the empty-step budget tests use it to simulate an endless vacuous
    runtime. ``initial_state`` is exposed after construction exactly like
    the real runtime's resume seam: fresh runs default to the all-zero
    state, resume tests inject a persisted checkpoint mapping.

    Mirrors the real runtime's ``include_groups`` bridge: the facade never
    passes the kwarg to ``run_step`` (the runtime derives it from
    ``config.train.logging.rl.record_rollouts``), so ``record_rollouts=True``
    here attaches real :class:`RolloutGroup` evidence built from the actual
    batch. ``run_rollout_test`` attaches groups only when the caller passes
    ``include_groups=True`` (the facade always does for evaluations), and
    ``attach_rollout_groups=False`` simulates a runtime that ignored the
    request. Group rewards come from ``reward_pattern(sample_id, version,
    rollout_index)`` and default to one rewarded sibling per group.
    """

    def __init__(
        self,
        step_results,
        step_error=None,
        default_result=None,
        initial_state=None,
        rollout_test_results=(),
        rollout_test_error=None,
        record_rollouts=False,
        reward_pattern=None,
        attach_rollout_groups=True,
    ):
        self._step_results = list(step_results)
        self._step_error = step_error
        self._default_result = default_result
        self._rollout_test_results = list(rollout_test_results)
        self._rollout_test_error = rollout_test_error
        self._record_rollouts = record_rollouts
        self._attach_rollout_groups = attach_rollout_groups
        self._reward_pattern = reward_pattern or (
            lambda sample_id, version, index: 1.0 if index == 0 else 0.0
        )
        self.initial_state = dict(_FRESH_STATE) if initial_state is None else initial_state
        self.events: list[tuple] = []
        self.close_calls = 0
        self.received_sample_batches: list[tuple[Sample, ...]] = []
        self.rollout_test_batches: list[tuple[Sample, ...]] = []
        self.run_step_include_groups: list[bool] = []
        self.rollout_test_include_groups: list[bool] = []
        self._group_serial = 0

    def _build_groups(self, samples, version, prefix):
        """Real RolloutGroup records for one batch: one group per sample."""
        groups = []
        for sample in samples:
            self._group_serial += 1
            serial = self._group_serial
            rollouts = []
            for index in range(_GROUP_SIZE):
                reward = self._reward_pattern(sample.sample_id, version, index)
                if reward is None:
                    # Non-scoreable rollout (parse/infrastructure failure):
                    # zero turns, reward None — legitimate model behavior.
                    rollouts.append(
                        Rollout(
                            sample_id=sample.sample_id,
                            policy_version=version,
                            status=RolloutStatus.ERROR_PARSE,
                            turns=(),
                            reward=None,
                        )
                    )
                    continue
                reward = float(reward)
                request_id = f"{prefix}-req-{serial}-{index}"
                if hasattr(self, "ids"):
                    from titaninfra.rl.services.rollout import evaluation_request_id

                    request_id = evaluation_request_id(self.seed, sample.sample_id, index)
                    self.ids[sample.sample_id, index] = request_id
                rollouts.append(
                    Rollout(
                        sample_id=sample.sample_id,
                        policy_version=version,
                        status=RolloutStatus.COMPLETED,
                        turns=(
                            Turn(
                                completion=Completion(
                                    # Version-stamped ids make token identity
                                    # drift visible across evaluations.
                                    token_ids=(7100 + version, 7200 + index, 7300 + serial),
                                    behavior_logprobs=(-0.5, -1.5, -2.5),
                                    finish_reason="stop",
                                    policy_version=version,
                                    request_id=request_id,
                                    rollout_id=f"{prefix}-ro-{serial}-{index}",
                                    message={
                                        "role": "assistant",
                                        "content": f"{prefix} response {serial}-{index} "
                                        + "y" * 80,
                                    },
                                ),
                                prompt_token_ids=(101, 202, 303),
                            ),
                        ),
                        reward=RubricOutput(reward=reward),
                    )
                )
            groups.append(
                RolloutGroup(
                    group_id=f"{prefix}-{serial}",
                    sample_id=sample.sample_id,
                    rollouts=tuple(rollouts),
                )
            )
        return tuple(groups)

    def _attach_groups(self, result, samples, prefix):
        """Restate the canned result with real group evidence attached."""
        groups = self._build_groups(samples, result.committed_version, prefix)
        return dataclasses.replace(
            result,
            rollout_groups=groups,
            rollout_metrics=summarize_rollout_groups(groups),
            rewards={
                group.group_id: tuple(
                    rollout.reward.reward
                    for rollout in group.rollouts
                    if rollout.reward is not None
                )
                for group in groups
            },
        )

    def run_step(self, samples, *, include_groups=False):
        index = len(self.received_sample_batches)
        batch = tuple(samples)
        self.received_sample_batches.append(batch)
        self.run_step_include_groups.append(include_groups)
        self.events.append(("run_step", index, tuple(sample.sample_id for sample in batch)))
        if self._step_error is not None:
            raise self._step_error
        if index < len(self._step_results):
            result = self._step_results[index]
        elif self._default_result is not None:
            result = self._default_result
        else:
            raise AssertionError("fake runtime ran out of canned StepResults")
        if include_groups or self._record_rollouts:
            result = self._attach_groups(result, batch, "train")
        return result

    def run_rollout_test(self, samples, *, include_groups=False):
        batch = tuple(samples)
        if hasattr(self, "pipeline_controller"):
            controller = self.pipeline_controller
            assert controller._prepared is None
            assert controller._prepare_task is None
            assert controller._committing_batch is None
            assert controller._pending_save is None
        self.rollout_test_batches.append(batch)
        self.rollout_test_include_groups.append(include_groups)
        self.events.append(("run_rollout_test", tuple(sample.sample_id for sample in batch)))
        if self._rollout_test_error is not None:
            raise self._rollout_test_error
        if not self._rollout_test_results:
            raise AssertionError("fake runtime ran out of rollout-test results")
        result = self._rollout_test_results.pop(0)
        if include_groups and self._attach_rollout_groups:
            result = self._attach_groups(result, batch, "eval")
        return result

    def close(self):
        self.close_calls += 1
        self.events.append(("close",))


class _FakeRuntimeFactory:
    """Records the single ``runtime_factory(config, hf_ckpt_path)`` call."""

    def __init__(self, runtime):
        self._runtime = runtime
        self.calls: list[tuple] = []

    def __call__(self, config, hf_ckpt_path):
        self.calls.append((config, hf_ckpt_path))
        return self._runtime


def _model():
    return make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")


def _train(tmp_path: Path, **overrides):
    kwargs = dict(
        steps=2,
        global_batch_size=_GROUP_SIZE * _NUM_PROMPTS,
        seq_len=2048,
        dump_folder=str(tmp_path / "outputs"),
        ckpt_interval=1,
    )
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _evaluation(**overrides) -> EvaluationConfig:
    """Fixed evaluation recipe: a dedicated arithmetic seed-99 dataset."""
    kwargs = dict(
        dataset=_ARITHMETIC_CONFIG_PATH,
        dataset_kwargs={"seed": 99, "num_samples": 8},
        sample_count=4,
        interval=1,
        before_training=True,
        bootstrap_samples=1000,
    )
    kwargs.update(overrides)
    return EvaluationConfig(**kwargs)


class _DuplicateEvalDataset:
    """Yields one repeated sample_id: the evaluation snapshot must reject it."""

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        def build(self):
            for index in range(8):
                yield Sample(
                    sample_id="dup-eval-prompt",
                    messages=({"role": "user", "content": f"question {index}"},),
                )


def _algorithm(**overrides):
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        # The ordinary fake batches have no captured expert-route artifacts.
        expert_replay=ExpertReplayConfig(enabled=False),
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _environment(dataset_path=_DATASET_PATH, **overrides):
    kwargs = dict(
        dataset=dataset_path,
        rollout_fn=_ROLLOUT_FN_PATH,
        max_turns=1,
        timeout_seconds=30,
    )
    kwargs.update(overrides)
    return FunctionEnvConfig(**kwargs)


def _rollout(**overrides):
    kwargs = dict(
        temperature=1,
        top_p=1,
        top_k=0,
        max_prompt_tokens=1024,
        max_response_tokens=256,
        logprobs_mode="processed_logprobs",
        seed=42,
    )
    kwargs.update(overrides)
    return RolloutConfig(**kwargs)


def _resources(**overrides):
    kwargs = dict(
        trainer_gpus=2,
        generator_gpus=1,
        rollout_workers=1,
        max_concurrent_rollouts=8,
    )
    kwargs.update(overrides)
    return DisjointGPUConfig(**kwargs)


def _generator(**overrides):
    kwargs = dict(
        base_url="http://127.0.0.1:18090",
        stop_token_ids=(163586,),
        policy_version=0,
        expected_weight_version="default",
        seed=42,
    )
    kwargs.update(overrides)
    return RLGeneratorConfig(**kwargs)


def _make_config(tmp_path: Path, dataset_path=_DATASET_PATH, **overrides) -> RLConfig:
    kwargs = dict(
        model=_model(),
        train=_train(tmp_path),
        algorithm=_algorithm(),
        environment=_environment(dataset_path),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=_rollout(),
        resources=_resources(),
        generator=_generator(),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)


def test_lora_requires_merged_publication_before_runtime_allocation(tmp_path, monkeypatch):
    from titaninfra.config import LoRAConfig

    recipe = _make_config(tmp_path, model=_model().model_copy(update={"lora": LoRAConfig(rank=8)}))
    monkeypatch.setattr(RLTrainer, "_bind_allocation", lambda *_: pytest.fail("allocated before publication check"))
    with pytest.raises(ValueError, match="verified merged policy publisher"):
        RLTrainer(recipe).run()


def _run_trainer(config, runtime):
    factory = _FakeRuntimeFactory(runtime)
    trainer = RLTrainer(config, hf_ckpt_path=_HF_CKPT_PATH, runtime_factory=factory)
    return trainer.run(), factory


def _assert_invocation_config(factory, config, result):
    assert len(factory.calls) == 1
    received, hf_path = factory.calls[0]
    assert hf_path == _HF_CKPT_PATH
    assert received is not config
    assert received.train is not config.train
    assert received.train.logging is not config.train.logging
    run_dir = Path(result.run_dir)
    state = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    requested = json.loads((run_dir / 'resolved_config.json').read_text(encoding='utf-8'))
    requested.pop('sha256')
    assert config.model_dump(mode='json') == requested
    assert received.train.logging.run_id == state['run_id'] == run_dir.parent.name
    assert received.train.logging.attempt == state['attempt'] == 1
    assert run_dir.name == 'attempt-0001'
    expected = config.model_dump(mode='json')
    expected['train']['logging']['run_id'] = state['run_id']
    expected['train']['logging']['attempt'] = state['attempt']
    if config.train.enable_wandb:
        wandb_id = state['wandb']['effective_run_id']
        assert isinstance(wandb_id, str) and wandb_id
        assert received.train.wandb_run_id == wandb_id
        expected['train']['wandb_run_id'] = wandb_id
    assert received.model_dump(mode='json') == expected


def _only_run_dir(tmp_path: Path) -> Path:
    outputs = tmp_path / "outputs" / "logs" / "rl"
    runs = list(outputs.iterdir())
    assert len(runs) == 1, f"expected exactly one logical run under {outputs}, got {runs}"
    children = list(runs[0].iterdir())
    assert len(children) == 1, f"expected exactly one attempt under {runs[0]}, got {children}"
    assert children[0].is_dir() and children[0].name == "attempt-0001"
    assert (children[0] / "run.json").is_file()
    return children[0]


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_rl_result_preserves_train_result_fields_and_adds_run_artifacts():
    assert dataclasses.is_dataclass(RLResult)

    names = [field.name for field in dataclasses.fields(RLResult)]
    assert names == [
        "stage",
        "ckpt_dir",
        "steps",
        "model_name",
        "run_dir",
        "manifest_path",
        "final_policy_version",
    ]

    # Positional construction pins the field order contract.
    result = RLResult("rl", "ckpts/run", 2, "kimi_k2_7/Kimi-VL-A3B", "runs/abc", "runs/abc/manifest.json", 2)
    assert result.stage == "rl"
    assert result.ckpt_dir == "ckpts/run"
    assert result.steps == 2
    assert result.model_name == "kimi_k2_7/Kimi-VL-A3B"
    assert result.run_dir == "runs/abc"
    assert result.manifest_path == "runs/abc/manifest.json"
    assert result.final_policy_version == 2


def test_public_exports_come_from_trainer_module():
    module = importlib.import_module("titaninfra.rl.trainer")
    assert titaninfra.rl.RLTrainer is module.RLTrainer
    assert titaninfra.rl.RLResult is module.RLResult


def test_runtime_factory_is_an_internal_keyword_only_test_seam(tmp_path):
    params = inspect.signature(RLTrainer.__init__).parameters
    assert list(params) == ["self", "config", "hf_ckpt_path", "runtime_factory"]
    factory = params["runtime_factory"]
    assert factory.kind is inspect.Parameter.KEYWORD_ONLY
    assert factory.default is None
    assert params["hf_ckpt_path"].default is None

    # Construction is pure: the seam fires at run() start, never at
    # __init__, so injecting fakes is possible but never required.
    config = _make_config(tmp_path)
    fake_factory = _FakeRuntimeFactory(_FakeRuntime([_committed(1)]))
    trainer = RLTrainer(config, hf_ckpt_path=_HF_CKPT_PATH, runtime_factory=fake_factory)
    assert isinstance(trainer, RLTrainer)
    assert fake_factory.calls == []


def test_facade_validates_config_and_checkpoint_path_types(tmp_path):
    config = _make_config(tmp_path)
    with pytest.raises(TypeError):
        RLTrainer(object(), hf_ckpt_path=_HF_CKPT_PATH)
    with pytest.raises(TypeError):
        RLTrainer(config, hf_ckpt_path=123)


# ---------------------------------------------------------------------------
# Happy path: exactly two sequential updates, real dataset order
# ---------------------------------------------------------------------------


def test_fixed_batch_repeats_the_same_samples_on_every_update(tmp_path):
    config = _make_config(
        tmp_path,
        environment=_environment(dataset_mode="fixed_batch"),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    batches = runtime.received_sample_batches
    assert len(batches) == 2
    assert batches[0] == batches[1]
    expected = tuple(ArithmeticDatasetConfig(seed=0, num_samples=16).build())[: config.algorithm.num_prompts_per_step]
    assert batches[0] == expected


def test_fixed_batch_resume_does_not_skip_the_fixed_samples(tmp_path):
    config = _make_config(
        tmp_path,
        environment=_environment(dataset_mode="fixed_batch"),
    )
    runtime = _FakeRuntime(
        [_committed(2)],
        initial_state={
            "policy_version": 1,
            "data_cursor": config.algorithm.num_prompts_per_step,
            "step_serial": 1,
            "totals": {"accepted": 0, "excluded": 0, "pending": 0},
        },
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert len(runtime.received_sample_batches) == 1
    expected = tuple(ArithmeticDatasetConfig(seed=0, num_samples=16).build())[: config.algorithm.num_prompts_per_step]
    assert runtime.received_sample_batches[0] == expected


def test_run_executes_exactly_two_sequential_steps_and_returns_rl_result(tmp_path):
    config = _make_config(tmp_path)
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, factory = _run_trainer(config, runtime)

    assert isinstance(result, RLResult)
    assert result.stage == "rl"
    assert result.ckpt_dir == config.train.ckpt_subdir
    assert result.steps == 2
    assert result.model_name == config.model.name
    assert result.final_policy_version == 2

    # The seam receives one isolated recipe with the claimed runtime identity.
    _assert_invocation_config(factory, config, result)

    # Exactly two sequential updates: batches arrive in real dataset order
    # (num_prompts_per_step per step), and close() is the final call.
    assert [event[0] for event in runtime.events] == ["run_step", "run_step", "close"]
    assert [event[1] for event in runtime.events[:2]] == [0, 1]
    assert runtime.events[0][2] == ("arith-0-0", "arith-0-1")
    assert runtime.events[1][2] == ("arith-0-2", "arith-0-3")
    assert runtime.close_calls == 1

    # Output directory: one run dir under dump_folder, distinct from ckpt_dir.
    run_dir = Path(result.run_dir)
    assert run_dir.is_dir()
    assert run_dir.is_relative_to(Path(config.train.dump_folder))
    assert run_dir != Path(result.ckpt_dir)
    manifest_path = Path(result.manifest_path)
    assert manifest_path.is_file()
    assert manifest_path.parent == run_dir
    assert manifest_path.name == "manifest.json"


def test_dataset_iterator_advances_lazily_without_repeating_samples(tmp_path):
    _RECORDED_PULLS.clear()
    recording_path = f"{__name__}:_RecordingDataset.Config"
    config = _make_config(tmp_path, dataset_path=recording_path)
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.final_policy_version == 2
    # The single iterator advanced exactly 4 pulls for 2 steps x 2 prompts,
    # in dataset order, with no duplicates and no eager over-consumption.
    assert _RECORDED_PULLS == ["arith-0-0", "arith-0-1", "arith-0-2", "arith-0-3"]
    forwarded = [
        sample.sample_id
        for batch in runtime.received_sample_batches
        for sample in batch
    ]
    assert forwarded == _RECORDED_PULLS
    recorded_samples = [sample for batch in runtime.received_sample_batches for sample in batch]
    assert all(isinstance(sample, Sample) for sample in recorded_samples)


@pytest.mark.parametrize(
    "dataset_attr",
    ["_dataset_factory", "_ITERABLE_DATASET"],
    ids=["callable-factory", "iterable-dataset"],
)
def test_dataset_resolution_supports_factory_and_iterable_shapes(tmp_path, dataset_attr):
    _FACTORY_CALLS.clear()
    config = _make_config(tmp_path, dataset_path=f"{__name__}:{dataset_attr}")
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.final_policy_version == 2
    forwarded = [
        sample.sample_id
        for batch in runtime.received_sample_batches
        for sample in batch
    ]
    assert forwarded == ["arith-0-0", "arith-0-1", "arith-0-2", "arith-0-3"]
    if dataset_attr == "_dataset_factory":
        # The factory fired exactly once for the whole run, not per step
        # and not per pulled sample.
        assert _FACTORY_CALLS == ["called"]


# ---------------------------------------------------------------------------
# dataset_kwargs: construction args must reach the dataset, not just the config
# ---------------------------------------------------------------------------

_ARITHMETIC_CONFIG_PATH = "titaninfra.config:ArithmeticDatasetConfig"


def test_dataset_kwargs_instantiate_dataset_config_once_and_reach_samples(tmp_path):
    """Non-default seed/num_samples must flow into the built dataset.

    The arithmetic sample ids embed the seed (``arith-{seed}-{index}``), so a
    full run forwarding ``arith-7-*`` ids proves the kwargs reached the real
    dataset constructor — not merely that they were stored on the config.
    """
    _KWARG_CAPTURES.clear()
    dataset_path = f"{__name__}:_KwargCapturingConfig"
    config = _make_config(
        tmp_path,
        dataset_path=dataset_path,
        environment=_environment(
            dataset_path=dataset_path,
            dataset_kwargs={"seed": 7, "num_samples": 4},
        ),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.final_policy_version == 2
    # The dataset config was constructed exactly once, with the kwargs.
    assert _KWARG_CAPTURES == [{"seed": 7, "num_samples": 4}]
    forwarded = [
        sample.sample_id
        for batch in runtime.received_sample_batches
        for sample in batch
    ]
    assert forwarded == ["arith-7-0", "arith-7-1", "arith-7-2", "arith-7-3"]


def test_dataset_kwargs_reach_real_arithmetic_config_through_trusted_path(tmp_path):
    config = _make_config(
        tmp_path,
        dataset_path=_ARITHMETIC_CONFIG_PATH,
        environment=_environment(
            dataset_path=_ARITHMETIC_CONFIG_PATH,
            dataset_kwargs={"seed": 7, "num_samples": 4},
        ),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.final_policy_version == 2
    forwarded = [
        sample.sample_id
        for batch in runtime.received_sample_batches
        for sample in batch
    ]
    assert forwarded == ["arith-7-0", "arith-7-1", "arith-7-2", "arith-7-3"]


def test_dataset_kwargs_pass_to_callable_factory_exactly_once(tmp_path):
    _FACTORY_KWARG_CALLS.clear()
    factory_path = f"{__name__}:_dataset_factory_with_kwargs"
    config = _make_config(
        tmp_path,
        dataset_path=factory_path,
        environment=_environment(
            dataset_path=factory_path,
            dataset_kwargs={"seed": 3, "num_samples": 4},
        ),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.final_policy_version == 2
    assert _FACTORY_KWARG_CALLS == [{"seed": 3, "num_samples": 4}]
    forwarded = [
        sample.sample_id
        for batch in runtime.received_sample_batches
        for sample in batch
    ]
    assert forwarded == ["arith-3-0", "arith-3-1", "arith-3-2", "arith-3-3"]


def test_dataset_kwargs_leave_default_iterator_semantics_unchanged(tmp_path):
    """An explicit empty mapping must behave exactly like the legacy default."""
    config = _make_config(
        tmp_path,
        dataset_path=_ARITHMETIC_CONFIG_PATH,
        environment=_environment(dataset_path=_ARITHMETIC_CONFIG_PATH, dataset_kwargs={}),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.final_policy_version == 2
    forwarded = [
        sample.sample_id
        for batch in runtime.received_sample_batches
        for sample in batch
    ]
    assert forwarded == ["arith-0-0", "arith-0-1", "arith-0-2", "arith-0-3"]


def test_dataset_kwargs_against_prebuilt_dataset_fail_loud(tmp_path):
    """kwargs have nowhere to go for an already-built dataset: loud error."""
    config = _make_config(
        tmp_path,
        dataset_path=f"{__name__}:_ITERABLE_DATASET",
        environment=_environment(
            dataset_path=f"{__name__}:_ITERABLE_DATASET",
            dataset_kwargs={"seed": 7},
        ),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    with pytest.raises(ValueError, match="dataset_kwargs"):
        _run_trainer(config, runtime)

    # Pre-loop failure: no step ran, the runtime closed exactly once.
    assert runtime.received_sample_batches == []
    assert runtime.close_calls == 1


# ---------------------------------------------------------------------------
# Run artifacts: manifest closure + resolved config with hash
# ---------------------------------------------------------------------------


def test_run_writes_manifest_with_count_closure_failure_rate_and_reasons(tmp_path):
    config = _make_config(tmp_path)
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["stage"] == "rl"
    assert manifest["model_name"] == config.model.name
    assert manifest["steps"] == 2
    assert manifest["final_policy_version"] == 2
    # Count closure across both steps: 2 x (group_size x num_prompts).
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] == 0.0
    assert manifest["failures"] == []
    steps = manifest["step_results"]
    assert [step["index"] for step in steps] == [0, 1]
    assert [step["state"] for step in steps] == ["committed", "committed"]
    assert [step["committed_version"] for step in steps] == [1, 2]
    for step in steps:
        assert step["accepted"] == 4
        assert step["excluded"] == 0
        assert step["pending"] == 0
        assert step["error"] is None
        # Default StepResult carries no reward record: serialized as {}.
        assert step["rewards"] == {}


def test_manifest_step_records_carry_weight_ulp_metrics(tmp_path):
    """The publish-receipt ULP evidence rides the manifest verbatim: attached
    when the runtime's StepResult carries it, JSON null on the trailing
    default — never recomputed, never mixed into the checksum structure."""
    metrics = {
        "version": 2,
        "sample_size": 1024,
        "num_tensors": 3,
        "delta": {"fractions": {"master_changed_fraction": 0.91}, "capture_ratio": 0.62},
        "lag": {"ulp_mean": 0.21, "ulp_max": 0.5, "reason": None},
    }
    runtime = _FakeRuntime(
        [
            dataclasses.replace(_committed(1), weight_ulp_metrics=dict(metrics)),
            _committed(2),
        ]
    )

    result, _ = _run_trainer(_make_config(tmp_path), runtime)

    steps = json.loads(Path(result.manifest_path).read_text())["step_results"]
    assert steps[0]["weight_ulp_metrics"] == metrics
    assert steps[1]["weight_ulp_metrics"] is None  # trailing default, no fabrication
    json.dumps(steps)  # the whole manifest stays JSON-safe


def test_manifest_records_born_fresh_probe_tokens_and_logprobs(tmp_path):
    def committed_with_probe(version):
        return dataclasses.replace(
            _committed(version),
            probe=Completion(
                token_ids=(91, 17),
                behavior_logprobs=(-0.2, -0.3),
                finish_reason="stop",
                policy_version=version,
                request_id=f"rl-probe-v{version}-1",
                message={"role": "assistant", "content": "ok"},
            ),
        )

    runtime = _FakeRuntime([committed_with_probe(1), committed_with_probe(2)])
    result, _ = _run_trainer(_make_config(tmp_path), runtime)

    steps = json.loads(Path(result.manifest_path).read_text())["step_results"]
    for index, step in enumerate(steps, 1):
        assert step["probe"] == {
            "request_id": f"rl-probe-v{index}-1",
            "policy_version": index,
            "token_ids": [91, 17],
            "behavior_logprobs": [-0.2, -0.3],
            "finish_reason": "stop",
        }


def test_manifest_records_per_step_rewards_with_mixed_and_failed_steps(tmp_path):
    """Mixed rewards + failure closure in the manifest.

    Rewards are raw observability per group_id (JSON lists in rollout order,
    missing entries omitted — never faked as 0.0); a FAILED step keeps its
    resolved rewards while the accepted/excluded/pending closure is
    unchanged and the run still stops at the first failure."""
    config = _make_config(tmp_path, train=_train(tmp_path, steps=3))
    failed = StepResult(
        state=RunState.FAILED,
        committed_version=2,
        accepted=0,
        excluded=_GROUP_SIZE * _NUM_PROMPTS,
        pending=0,
        optimizer_updated=False,
        error="nccl rendezvous timeout",
        rewards={"g2-0": (0.25,)},  # one finite reward; its sibling is missing, not 0.0
    )
    runtime = _FakeRuntime(
        [
            _committed(1, rewards={"g0-0": (1.0, 0.0), "g0-1": (2.5, 0.5)}),
            _committed(2),  # no groups resolved: rewards default to {}
            failed,
        ]
    )

    with pytest.raises(RuntimeError, match="nccl rendezvous timeout"):
        _run_trainer(config, runtime)

    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    steps = manifest["step_results"]
    assert [step["index"] for step in steps] == [0, 1, 2]
    # Committed step: per-group lists, rollout order preserved.
    assert steps[0]["rewards"] == {"g0-0": [1.0, 0.0], "g0-1": [2.5, 0.5]}
    assert steps[0]["state"] == "committed"
    # Step that resolved no groups records an empty object, not fabricated values.
    assert steps[1]["rewards"] == {}
    # Failed step: rewards stay observable as raw record; the failure is
    # still a failure and the counts close untouched.
    assert steps[2]["rewards"] == {"g2-0": [0.25]}
    assert steps[2]["state"] == "failed"
    assert steps[2]["error"] == "nccl rendezvous timeout"
    assert 0.0 not in steps[2]["rewards"]["g2-0"]
    assert manifest["totals"] == {"accepted": 8, "excluded": 4, "pending": 0}
    assert manifest["failure_rate"] == 1 / 3
    assert manifest["failures"] == [{"index": 2, "error": "nccl rendezvous timeout"}]


def test_run_materializes_full_resolved_config_with_hash(tmp_path):
    config = _make_config(tmp_path)
    requested = config.model_dump(mode='json')
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)
    assert config.model_dump(mode='json') == requested

    resolved_path = Path(result.run_dir) / "resolved_config.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    assert {key: value for key, value in resolved.items() if key != 'sha256'} == requested
    for key in (
        "model",
        "train",
        "algorithm",
        "environment",
        "rubric",
        "rollout",
        "resources",
        "generator",
        "weights",
        "schedule",
        "stability",
        "sha256",
    ):
        assert key in resolved, f"resolved_config.json missing {key!r}"
    # The recipe round-trips through the resolved dump.
    assert resolved["train"]["steps"] == 2
    assert resolved["algorithm"]["loss_reduction"] == "token_mean"
    assert resolved["environment"]["dataset"] == _DATASET_PATH
    # The content hash pins the canonicalization: sha256 of the sorted-keys
    # JSON dump of the full recipe.
    expected = hashlib.sha256(
        json.dumps(config.model_dump(), sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert resolved["sha256"] == expected


# ---------------------------------------------------------------------------
# Failure semantics: FAILED StepResult and external errors
# ---------------------------------------------------------------------------


def test_dataset_exhaustion_failure_does_not_reuse_previous_sample_ids(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=2),
        environment=_environment(
            dataset_kwargs={"seed": 0, "num_samples": 2}
        ),
    )
    runtime = _FakeRuntime([_committed(1)])

    with pytest.raises(RuntimeError, match="exhausted"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    committed, failed = manifest["step_results"]
    assert committed["sample_ids"] == ["arith-0-0", "arith-0-1"]
    assert failed["sample_ids"] == []
    assert failed["rollout_metrics"] is None
    assert failed["training_metrics"] is None
    assert failed["weight_ulp_metrics"] is None
    assert runtime.close_calls == 1


def test_failed_step_result_never_masquerades_as_success(tmp_path):
    config = _make_config(tmp_path)
    failed = StepResult(
        state=RunState.FAILED,
        committed_version=0,
        accepted=4,
        excluded=0,
        pending=0,
        optimizer_updated=False,
        error="nccl rendezvous timeout",
    )
    runtime = _FakeRuntime([failed])

    with pytest.raises(RuntimeError) as excinfo:
        _run_trainer(config, runtime)

    message = str(excinfo.value)
    assert "step 1" in message  # 1-based step index identifies the failure
    assert "nccl rendezvous timeout" in message
    # The run stops at the first failure: no second update attempt, but the
    # runtime is still closed exactly once, as the final call.
    assert len(runtime.received_sample_batches) == 1
    assert runtime.close_calls == 1
    assert runtime.events[-1] == ("close",)

    # The failure lands in the manifest (discovered via the single run dir)
    # instead of a fake success.
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["final_policy_version"] == 0
    assert manifest["totals"] == {"accepted": 4, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] == 1.0
    assert manifest["failures"] == [{"index": 0, "error": "nccl rendezvous timeout"}]
    assert len(manifest["step_results"]) == 1
    assert manifest["step_results"][0]["state"] == "failed"
    assert manifest["step_results"][0]["error"] == "nccl rendezvous timeout"


@pytest.mark.parametrize(
    "error",
    [RuntimeError("engine exploded"), KeyboardInterrupt()],
    ids=["runtime-error", "keyboard-interrupt"],
)
def test_external_error_propagates_unchanged_and_runtime_closed_once(tmp_path, error):
    config = _make_config(tmp_path)
    runtime = _FakeRuntime([], step_error=error)

    with pytest.raises(type(error)) as excinfo:
        _run_trainer(config, runtime)

    # The very same instance propagates: no wrapping, no rewriting.
    assert excinfo.value is error
    assert len(runtime.received_sample_batches) == 1
    assert runtime.close_calls == 1
    assert runtime.events[-1] == ("close",)

    if isinstance(error, RuntimeError):
        manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["failure_rate"] == 1.0
        assert manifest["failures"] == [{"index": 0, "error": "engine exploded"}]


def test_step_result_with_unclosed_counts_fails_loud_with_manifest_evidence(tmp_path):
    config = _make_config(tmp_path)
    # Claims COMMITTED at version 1, but 3 + 0 + 0 != group_size * prompts (4):
    # a malformed StepResult must never advance the version or enter totals.
    malformed = StepResult(
        state=RunState.COMMITTED,
        committed_version=1,
        accepted=3,
        excluded=0,
        pending=0,
        optimizer_updated=True,
        error=None,
    )
    runtime = _FakeRuntime([malformed])

    with pytest.raises(ValueError) as excinfo:
        _run_trainer(config, runtime)

    message = str(excinfo.value)
    assert "closure" in message
    assert "3" in message
    assert "expected 4" in message
    # Loud and terminal: one attempt, runtime closed exactly once, last.
    assert len(runtime.received_sample_batches) == 1
    assert runtime.close_calls == 1
    assert runtime.events[-1] == ("close",)
    # The bogus counts are evidence, not training data.
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] == 1.0
    assert manifest["failures"] == [{"index": 0, "error": message}]
    assert manifest["step_results"][0]["state"] == "failed"
    assert manifest["step_results"][0]["error"] == message
    assert manifest["step_results"][0]["accepted"] == 0
    assert manifest["final_policy_version"] == 0


def test_pre_loop_dataset_failure_writes_manifest_and_propagates(tmp_path):
    config = _make_config(tmp_path, dataset_path="nonexistent_rl_dataset_module:Missing")
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    with pytest.raises(ModuleNotFoundError) as excinfo:
        _run_trainer(config, runtime)

    assert "nonexistent_rl_dataset_module" in str(excinfo.value)
    # The loop never started, but the runtime is still closed exactly once.
    assert runtime.received_sample_batches == []
    assert runtime.close_calls == 1
    assert runtime.events == [("close",)]
    # The failure still leaves a manifest: no executed steps, no computable
    # denominator, the original error recorded.
    run_dir = _only_run_dir(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["step_results"] == []
    assert manifest["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] is None
    assert manifest["failures"][0]["index"] == 0
    assert "nonexistent_rl_dataset_module" in manifest["failures"][0]["error"]
    assert manifest["final_policy_version"] == 0
    # The resolved config was still materialized before the dataset failed.
    assert (run_dir / "resolved_config.json").is_file()


# ---------------------------------------------------------------------------
# Empty steps: real update counting and the consecutive-empty budget
# ---------------------------------------------------------------------------


def _empty_step(version: int = 0) -> StepResult:
    """A vacuous COMMITTED step: every group excluded, no optimizer update."""
    return StepResult(
        state=RunState.COMMITTED,
        committed_version=version,
        accepted=0,
        excluded=_GROUP_SIZE * _NUM_PROMPTS,
        pending=0,
        optimizer_updated=False,
        error=None,
    )


def test_empty_steps_do_not_count_toward_the_update_target(tmp_path):
    config = _make_config(tmp_path)
    runtime = _FakeRuntime([_empty_step(0), _committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    # Three calls produced two real updates: RLResult.steps is the update
    # count, and the final version comes only from actual committed results.
    assert result.steps == 2
    assert result.final_policy_version == 2
    assert len(runtime.received_sample_batches) == 3
    assert runtime.close_calls == 1
    # Count/manifest closure: every slot of every call lands in exactly one
    # bucket, and the empty step is auditable as optimizer_updated=False.
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    records = manifest["step_results"]
    assert [record["optimizer_updated"] for record in records] == [False, True, True]
    assert [record["committed_version"] for record in records] == [0, 1, 2]
    assert manifest["totals"] == {"accepted": 8, "excluded": 4, "pending": 0}
    assert manifest["failure_rate"] == 0.0
    assert manifest["failures"] == []


def test_zero_variance_streak_warns_without_faking_optimizer_updates(tmp_path, caplog):
    config = _make_config(
        tmp_path,
        schedule=SyncConfig(zero_variance_warning_threshold=2),
    )
    rewarded_empty = dataclasses.replace(
        _empty_step(0),
        rewards={"g1-0": (1.0, 1.0), "g1-1": (1.0, 1.0)},
        rollout_metrics=_summarize_with_truncation(0, (1.0,) * 4),
    )
    runtime = _FakeRuntime([rewarded_empty, rewarded_empty, _committed(1), _committed(2)])

    with caplog.at_level("WARNING"):
        result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert result.final_policy_version == 2
    warning = next(record.message for record in caplog.records if "zero-variance" in record.message)
    assert "2" in warning
    assert "too easy" in warning
    assert "mean reward" in warning


def test_empty_steps_without_rewards_do_not_claim_the_dataset_is_too_easy(tmp_path, caplog):
    config = _make_config(
        tmp_path,
        schedule=SyncConfig(zero_variance_warning_threshold=2),
    )
    runtime = _FakeRuntime([_empty_step(0), _empty_step(0), _committed(1), _committed(2)])

    with caplog.at_level("WARNING"):
        result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert not any("too easy" in record.message for record in caplog.records)


def test_rollout_test_high_accuracy_warns_and_stops_before_training(tmp_path, caplog):
    config = _make_config(
        tmp_path,
        rollout_test=RolloutTestConfig(sample_count=2, max_accuracy=0.99),
    )
    saturated = _preflight_step(
        {"g-test-0": (1.0, 1.0), "g-test-1": (1.0, 1.0)}, {}
    )
    runtime = _FakeRuntime([], rollout_test_results=[saturated, saturated])

    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="rollout test.*0.99"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    assert len(runtime.rollout_test_batches) == 1
    assert len(runtime.rollout_test_batches[0]) == 2
    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "rejected"
    assert manifest["rollout_test"]["accuracy"] == 1.0
    assert manifest["rollout_test"]["max_accuracy"] == 0.99
    assert manifest["step_results"] == []
    assert any("too easy" in record.message for record in caplog.records)


def test_rollout_test_rejects_incomplete_reward_evidence(tmp_path):
    config = _make_config(
        tmp_path,
        rollout_test=RolloutTestConfig(sample_count=2, max_accuracy=0.99),
    )
    metrics = _summarize_with_truncation(0)
    metrics["rewards"]["per_group"].pop()
    incomplete = _preflight_step({"g-test-0": (0.0, 1.0)}, metrics)
    runtime = _FakeRuntime([], rollout_test_results=[incomplete])

    with pytest.raises(ValueError, match="2 rewards, expected 4"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "failed"
    assert manifest["step_results"] == []


def test_rollout_test_passage_does_not_advance_training_data_cursor(tmp_path):
    config = _make_config(
        tmp_path,
        rollout_test=RolloutTestConfig(sample_count=2, max_accuracy=0.99),
    )
    mixed = _preflight_step({"g-test-0": (0.0, 1.0), "g-test-1": (0.0, 1.0)}, {})
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[mixed],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert len(runtime.rollout_test_batches) == 1
    assert tuple(
        sample.sample_id for sample in runtime.received_sample_batches[0]
    ) == ("arith-0-0", "arith-0-1")
    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest["rollout_test"]["status"] == "passed"
    assert manifest["rollout_test"]["accuracy"] == 0.5
    assert manifest["initial_data_cursor"] == 0


def test_rollout_test_uses_explicit_success_instead_of_shaped_reward(tmp_path):
    from types import SimpleNamespace

    from titaninfra.rl.trainer import _run_rollout_test_preflight

    config = _make_config(
        tmp_path,
        rollout_test=RolloutTestConfig(sample_count=2, max_accuracy=0.99),
    )
    shaped = _preflight_step(
        {"g-test-0": (0.25, 0.25), "g-test-1": (0.25, 0.25)},
        {"success": {"known": 4, "unknown": 0, "coverage": 1.0, "rate": 0.0}},
    )
    runtime = SimpleNamespace(run_rollout_test=lambda _batch: shaped)
    samples = tuple(
        Sample(f"preflight-{index}", ({"role": "user", "content": "invoice"},))
        for index in range(2)
    )
    record = _run_rollout_test_preflight(config, runtime, data_cursor=0, fixed_samples=samples)

    assert record["status"] == "passed"
    assert record["accuracy"] == 0.0
    assert record["mean_reward"] == 0.25
    assert record["steps"][0]["success"] == {"known": 4, "unknown": 0, "rate": 0.0}


def test_rollout_test_resume_checks_the_next_training_window(tmp_path):
    config = _make_config(
        tmp_path,
        rollout_test=RolloutTestConfig(sample_count=2, max_accuracy=0.99),
    )
    mixed = _preflight_step({"g-test-0": (0.0, 1.0), "g-test-1": (0.0, 1.0)}, {})
    initial_state = {
        "policy_version": 1,
        "data_cursor": 2,
        "step_serial": 2,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }
    runtime = _FakeRuntime(
        [_committed(2)],
        initial_state=initial_state,
        rollout_test_results=[mixed],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert runtime.rollout_test_batches == runtime.received_sample_batches
    assert tuple(
        sample.sample_id for sample in runtime.rollout_test_batches[0]
    ) == ("arith-0-2", "arith-0-3")


# ---------------------------------------------------------------------------
# Rollout test: truncation-rate preflight gate (max_truncation_rate)
# ---------------------------------------------------------------------------


def _summarize_with_truncation(truncated_count: int, values=(0.0, 1.0, 0.0, 1.0)) -> dict:
    """Real summarize_rollout_groups output for a batch of complete groups.

    Exactly ``truncated_count`` siblings carry
    ``RolloutStatus.TRUNCATED_MAX_LENGTH`` (the remaining ones COMPLETED), so
    the canned ``rollout_metrics`` is the true summarize output -- counts and
    ratio included -- not a hand-rolled lookalike.
    """
    total = len(values)
    assert total % _GROUP_SIZE == 0
    assert 0 <= truncated_count <= total
    groups = []
    remaining = truncated_count
    for group_index in range(total // _GROUP_SIZE):
        rollouts = []
        for sibling in range(_GROUP_SIZE):
            value = values[group_index * _GROUP_SIZE + sibling]
            status = (
                RolloutStatus.TRUNCATED_MAX_LENGTH
                if remaining > 0
                else RolloutStatus.COMPLETED
            )
            remaining -= 1 if remaining > 0 else 0
            rollouts.append(
                Rollout(
                    sample_id=f"arith-0-{group_index}",
                    policy_version=0,
                    status=status,
                    turns=(),
                    reward=RubricOutput(reward=value, success=value == 1),
                )
            )
        groups.append(
            RolloutGroup(
                group_id=f"preflight-{group_index}",
                sample_id=f"arith-0-{group_index}",
                rollouts=tuple(rollouts),
            )
        )
    return summarize_rollout_groups(groups)


def _preflight_step(
    rewards: Mapping[str, tuple[float, ...]], rollout_metrics: dict | None
) -> StepResult:
    """A canned preflight result carrying the reward and metrics evidence."""
    if rollout_metrics is not None and "truncated" not in rollout_metrics:
        values = [value for group in rewards.values() for value in group]
        rollout_metrics = {**_summarize_with_truncation(0, values), **rollout_metrics}
    return dataclasses.replace(
        _empty_step(0),
        rewards=dict(rewards),
        rollout_metrics=rollout_metrics,
    )


_MIXED_REWARDS = {"g-test-0": (0.0, 1.0), "g-test-1": (0.0, 1.0)}


def _truncation_config(tmp_path, **overrides):
    kwargs = dict(
        sample_count=2,
        max_accuracy=0.99,
        max_truncation_rate=0.5,
    )
    kwargs.update(overrides)
    return _make_config(
        tmp_path, rollout_test=RolloutTestConfig(**kwargs)
    )


def test_rollout_test_high_truncation_rate_warns_and_stops_before_training(
    tmp_path, caplog
):
    config = _truncation_config(tmp_path)
    # 3 of 4 frozen rollouts hit the length budget: 0.75 >= 0.5.
    truncated = _preflight_step(
        {"g-test-0": (1.0, 1.0), "g-test-1": (1.0, 0.0)}, _summarize_with_truncation(3, (1.0, 1.0, 1.0, 0.0))
    )
    runtime = _FakeRuntime([], rollout_test_results=[truncated])

    with caplog.at_level("WARNING"), pytest.raises(
        RuntimeError, match="truncation rate 0.750000 reached max_truncation_rate 0.5"
    ):
        _run_trainer(config, runtime)

    # Zero training calls: the run stops before the first optimizer update.
    assert runtime.received_sample_batches == []
    assert [event[0] for event in runtime.events] == ["run_rollout_test", "close"]
    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    record = manifest["rollout_test"]
    assert record["status"] == "rejected"
    assert record["accuracy"] == record["mean_reward"] == 0.0
    assert record["eligible_rollouts"] == 1
    assert record["max_accuracy"] == 0.99
    assert record["truncation_rate"] == 0.75
    assert record["max_truncation_rate"] == 0.5
    assert record["steps"][0]["truncated"] == {"count": 3, "ratio": 0.75}
    assert manifest["step_results"] == []
    assert any("truncation rate" in record.message for record in caplog.records)


def test_rollout_test_truncation_rate_equal_to_threshold_is_rejected(tmp_path):
    # The gate is inclusive, exactly like the accuracy gate: 2/4 = 0.5 >= 0.5.
    config = _truncation_config(tmp_path)
    at_threshold = _preflight_step(_MIXED_REWARDS, _summarize_with_truncation(2))
    runtime = _FakeRuntime([], rollout_test_results=[at_threshold])

    with pytest.raises(RuntimeError, match="truncation rate 0.500000"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "rejected"
    assert manifest["rollout_test"]["truncation_rate"] == 0.5


def test_rollout_test_truncation_rate_aggregates_counts_across_batches(tmp_path):
    # Two batches: 3/4 and 0/4 truncated. The gate divides the total truncated
    # count by the total rollout count (3/8 = 0.375), never averaging the
    # per-batch ratios as evidence.
    config = _truncation_config(tmp_path, sample_count=4)
    heavy = _preflight_step(_MIXED_REWARDS, _summarize_with_truncation(3))
    clean = _preflight_step(_MIXED_REWARDS, _summarize_with_truncation(0))
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[heavy, clean],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    manifest = json.loads(Path(result.manifest_path).read_text())
    record = manifest["rollout_test"]
    assert record["status"] == "passed"
    assert record["accuracy"] == record["mean_reward"] == 3 / 5
    assert record["eligible_rollouts"] == 5
    assert record["truncation_rate"] == 0.375
    assert record["max_truncation_rate"] == 0.5
    batch_evidence = [step["truncated"] for step in record["steps"]]
    assert batch_evidence == [
        {"count": 3, "ratio": 0.75},
        {"count": 0, "ratio": 0.0},
    ]
    # Cross-batch aggregation closure: total truncated count over total
    # rollout count across both batches.
    total_truncated = sum(item["count"] for item in batch_evidence)
    total_rollouts = 2 * _GROUP_SIZE * _NUM_PROMPTS
    assert record["truncation_rate"] == total_truncated / total_rollouts


def test_rollout_test_truncation_below_threshold_passes(tmp_path):
    config = _truncation_config(tmp_path)
    mild = _preflight_step(_MIXED_REWARDS, _summarize_with_truncation(1))
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)], rollout_test_results=[mild]
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert len(runtime.received_sample_batches) == 2
    manifest = json.loads(Path(result.manifest_path).read_text())
    record = manifest["rollout_test"]
    assert record["status"] == "passed"
    assert record["accuracy"] == record["mean_reward"] == 2 / 3
    assert record["truncation_rate"] == 0.25
    assert record["max_truncation_rate"] == 0.5


def test_rollout_test_missing_rollout_metrics_fails_loud(tmp_path):
    # The threshold is set but the result carries no rollout_metrics: missing
    # truncation evidence is a loud contract error, never treated as zero.
    config = _truncation_config(tmp_path)
    runtime = _FakeRuntime(
        [], rollout_test_results=[_preflight_step(_MIXED_REWARDS, None)]
    )

    with pytest.raises(ValueError, match="lacks rollout_metrics"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "failed"
    assert "lacks rollout_metrics" in manifest["rollout_test"]["error"]
    assert manifest["rollout_test"]["max_truncation_rate"] == 0.5
    assert manifest["step_results"] == []


def test_rollout_test_forged_rollout_metrics_count_fails_loud(tmp_path):
    # A forged summary claiming 3 rollouts for a 4-slot batch can never back
    # the truncation ratio; the count closure is verified per batch.
    config = _truncation_config(tmp_path)
    forged = _summarize_with_truncation(1)
    forged["num_rollouts"] = _GROUP_SIZE * _NUM_PROMPTS - 1
    runtime = _FakeRuntime(
        [], rollout_test_results=[_preflight_step(_MIXED_REWARDS, forged)]
    )

    with pytest.raises(ValueError, match="num_rollouts"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "failed"


def test_rollout_test_inconsistent_truncation_count_fails_loud(tmp_path):
    # count says 1 of 4 but ratio claims 0.9: internally inconsistent
    # evidence is a loud contract error.
    config = _truncation_config(tmp_path)
    forged = _summarize_with_truncation(1)
    forged["truncated"]["ratio"] = 0.9
    runtime = _FakeRuntime(
        [], rollout_test_results=[_preflight_step(_MIXED_REWARDS, forged)]
    )

    with pytest.raises(ValueError, match="inconsistent"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "failed"


def test_rollout_test_non_finite_truncation_ratio_fails_loud(tmp_path):
    config = _truncation_config(tmp_path)
    forged = _summarize_with_truncation(1)
    forged["truncated"]["ratio"] = float("nan")
    runtime = _FakeRuntime(
        [], rollout_test_results=[_preflight_step(_MIXED_REWARDS, forged)]
    )

    with pytest.raises(ValueError, match="non-finite"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["rollout_test"]["status"] == "failed"


def test_rollout_test_accuracy_and_truncation_reject_with_one_record(tmp_path, caplog):
    # Both gates trip: a single rejected record carries both reasons and the
    # run raises exactly once.
    config = _truncation_config(tmp_path)
    saturated_and_truncated = _preflight_step(
        {"g-test-0": (1.0, 1.0), "g-test-1": (1.0, 1.0)},
        _summarize_with_truncation(2, (1.0,) * 4),
    )
    runtime = _FakeRuntime([], rollout_test_results=[saturated_and_truncated])

    with caplog.at_level("WARNING"), pytest.raises(RuntimeError) as excinfo:
        _run_trainer(config, runtime)

    message = str(excinfo.value)
    assert "accuracy" in message
    assert "truncation rate" in message
    rejection_warnings = [
        record for record in caplog.records if "rejected the dataset" in record.message
    ]
    assert len(rejection_warnings) == 1
    assert runtime.received_sample_batches == []
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    record = manifest["rollout_test"]
    assert record["status"] == "rejected"
    assert record["accuracy"] == 1.0
    assert record["truncation_rate"] == 0.5
    assert record["max_truncation_rate"] == 0.5
    assert manifest["step_results"] == []


def test_consecutive_empty_steps_over_budget_fail_loud_with_manifest(tmp_path):
    config = _make_config(tmp_path, schedule=SyncConfig(max_consecutive_empty_steps=2))
    runtime = _FakeRuntime([], default_result=_empty_step(0))

    with pytest.raises(RuntimeError, match="max_consecutive_empty_steps"):
        _run_trainer(config, runtime)

    # A budget of 2 is tolerated; the third consecutive empty step fails
    # loud: the run stops, the runtime is still closed exactly once, last.
    assert len(runtime.received_sample_batches) == 3
    assert runtime.close_calls == 1
    assert runtime.events[-1] == ("close",)
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["step_results"]) == 3
    assert all(
        record["state"] == "committed" and record["optimizer_updated"] is False
        for record in manifest["step_results"]
    )
    assert manifest["final_policy_version"] == 0
    assert manifest["totals"] == {"accepted": 0, "excluded": 12, "pending": 0}
    assert manifest["failure_rate"] == 1 / 3
    assert manifest["failures"][0]["index"] == 2
    assert "max_consecutive_empty_steps" in manifest["failures"][0]["error"]


# ---------------------------------------------------------------------------
# Resume: the runtime's initial_state continues the run without replay
# ---------------------------------------------------------------------------


def test_resume_continues_from_initial_state_without_replaying_data(tmp_path):
    config = _make_config(tmp_path)  # steps=2 is the TOTAL update target
    initial_state = {
        "policy_version": 1,
        "data_cursor": 3,
        "step_serial": 3,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }
    runtime = _FakeRuntime([_committed(2)], initial_state=initial_state)

    result, _ = _run_trainer(config, runtime)

    # One update remains: RLResult.steps is THIS run's update count and the
    # final version comes only from the actually committed result.
    assert result.steps == 1
    assert result.final_policy_version == 2
    assert len(runtime.received_sample_batches) == 1
    assert runtime.close_calls == 1
    # Samples start strictly after the persisted cursor: the first three
    # dataset samples are never replayed.
    first_batch = runtime.received_sample_batches[0]
    assert tuple(sample.sample_id for sample in first_batch) == ("arith-0-3", "arith-0-4")

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["initial_policy_version"] == 1
    assert manifest["initial_data_cursor"] == 3
    # Step indexes continue from the persisted serial instead of restarting.
    assert [record["index"] for record in manifest["step_results"]] == [3]
    assert manifest["step_results"][0]["committed_version"] == 2
    assert manifest["final_policy_version"] == 2
    # Totals continue across the resume boundary.
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] == 0.0


def test_resume_already_complete_runs_zero_updates_without_touching_data(tmp_path):
    _RECORDED_PULLS.clear()
    recording_path = f"{__name__}:_RecordingDataset.Config"
    config = _make_config(tmp_path, dataset_path=recording_path)  # steps=2
    initial_state = {
        "policy_version": 2,
        "data_cursor": 3,
        "step_serial": 3,
        "totals": {"accepted": 8, "excluded": 0, "pending": 0},
    }
    runtime = _FakeRuntime([], initial_state=initial_state)

    result, _ = _run_trainer(config, runtime)

    # Nothing left to do: no data pulled, no run_step call, zero updates.
    assert result.steps == 0
    assert result.final_policy_version == 2
    assert _RECORDED_PULLS == []
    assert runtime.received_sample_batches == []
    assert runtime.events == [("close",)]
    assert runtime.close_calls == 1

    # The manifest is still complete.
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["initial_policy_version"] == 2
    assert manifest["initial_data_cursor"] == 3
    assert manifest["step_results"] == []
    assert manifest["trained_version"] == manifest["published_version"] == 2
    assert manifest["last_durable_checkpoint"] == 2
    assert manifest["final_policy_version"] == 2
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] is None
    assert (Path(result.run_dir) / "resolved_config.json").is_file()


def test_fresh_run_records_zero_initial_state_and_keeps_existing_behavior(tmp_path):
    config = _make_config(tmp_path)
    # No initial_state injected: the fake exposes the all-zero fresh state.
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert runtime.initial_state == {"policy_version": 0, "data_cursor": 0, "step_serial": 0}
    assert result.steps == 2
    assert result.final_policy_version == 2
    assert [event[1] for event in runtime.events[:2]] == [0, 1]
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["initial_policy_version"] == 0
    assert manifest["initial_data_cursor"] == 0
    assert [record["index"] for record in manifest["step_results"]] == [0, 1]
    # The legacy fake reports no separate train, publication or disk receipts.
    assert manifest["trained_version"] is manifest["published_version"] is None
    assert manifest["last_durable_checkpoint"] is None


@pytest.mark.parametrize(
    ("initial_state", "expected"),
    [
        ({"policy_version": 3, "data_cursor": 0, "step_serial": 0}, ValueError),  # past the target
        ({"policy_version": -1, "data_cursor": 0, "step_serial": 0}, ValueError),
        ({"policy_version": 0, "data_cursor": -1, "step_serial": 0}, ValueError),
        ({"policy_version": 0, "data_cursor": 0, "step_serial": -1}, ValueError),
        ({"policy_version": "1", "data_cursor": 0, "step_serial": 0}, TypeError),
        ({"policy_version": 0, "data_cursor": "3", "step_serial": 0}, TypeError),
        ({"policy_version": 0, "data_cursor": 0, "step_serial": 1.5}, TypeError),
        ({"data_cursor": 0, "step_serial": 0}, ValueError),  # missing policy_version
        ({"policy_version": 0, "step_serial": 0}, ValueError),  # missing data_cursor
        ({"policy_version": 0, "data_cursor": 0}, ValueError),  # missing step_serial
    ],
    ids=[
        "past-target",
        "negative-version",
        "negative-cursor",
        "negative-serial",
        "string-version",
        "string-cursor",
        "float-serial",
        "missing-version",
        "missing-cursor",
        "missing-serial",
    ],
)
def test_resume_with_invalid_initial_state_fails_loud_and_closes_once(tmp_path, initial_state, expected):
    config = _make_config(tmp_path)
    runtime = _FakeRuntime([_committed(1), _committed(2)], initial_state=initial_state)

    with pytest.raises(expected):
        _run_trainer(config, runtime)

    # No update is attempted on a malformed checkpoint, but the runtime is
    # still closed exactly once, as the final call.
    assert runtime.received_sample_batches == []
    assert runtime.close_calls == 1
    assert runtime.events == [("close",)]


# ---------------------------------------------------------------------------
# Static boundary: the facade module stays importable without heavy backends
# ---------------------------------------------------------------------------


_HEAVY_BACKENDS = ("torch", "vllm", "monarch", "torchtitan", "torchstore", "verl")


def test_facade_module_has_no_top_level_backend_imports():
    spec = importlib.util.find_spec("titaninfra.rl.trainer")
    assert spec is not None and spec.origin, (
        "titaninfra.rl.trainer module missing; the RLTrainer facade is not implemented"
    )
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"), filename="trainer.py")
    for node in tree.body:
        imported = set()
        if isinstance(node, ast.Import):
            imported = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported = {node.module.split(".")[0]}
        assert imported.isdisjoint(_HEAVY_BACKENDS), (
            f"titaninfra.rl.trainer must import heavy backends lazily inside the "
            f"default runtime factory, not at module level: {sorted(imported & set(_HEAVY_BACKENDS))}"
        )


# ---------------------------------------------------------------------------
# Fixed evaluation (config.evaluation): fixed prompt snapshot, scheduled
# frozen-policy evaluations, baseline-paired comparisons in the manifest
# ---------------------------------------------------------------------------


def _eval_batch_ids(runtime):
    return [
        [sample.sample_id for sample in batch]
        for batch in runtime.rollout_test_batches
    ]


def test_evaluation_uses_frozen_batch_admissions_once(tmp_path):
    from titaninfra.rl.trainer import _FixedEvaluator

    config = _make_config(tmp_path, evaluation=_evaluation(sample_count=4))
    admitted = dataclasses.replace(_empty_step(), accepted=2, excluded=2)
    runtime = _FakeRuntime([], rollout_test_results=[admitted, _empty_step()])
    samples = tuple(Sample(f"s{i}", ({"role": "user", "content": "x"},)) for i in range(4))
    evaluator = _FixedEvaluator(config, runtime, samples)
    evaluator.run(0)
    summary = evaluator.records[0]["summary"]
    assert summary["num_rollouts"] == 8
    assert summary["signals"]["accepted_trajectories"] == 2


def test_evaluation_before_v1_v2_fixed_samples_and_totals_unpolluted(tmp_path):
    """before_training + interval=1 over two updates evaluates v0, v1, v2.

    Every evaluation rolls the SAME fixed snapshot through
    ``run_rollout_test(..., include_groups=True)``; the training iterator,
    totals and update counting never see evaluation traffic."""
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=2),
        evaluation=_evaluation(sample_count=4, interval=1, before_training=True),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[
            _empty_step(0),
            _empty_step(0),
            _empty_step(1),
            _empty_step(1),
            _empty_step(2),
            _empty_step(2),
        ],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert result.final_policy_version == 2
    # Three evaluations (v0, v1, v2), each exactly the two fixed batches.
    fixed_batches = [["arith-99-0", "arith-99-1"], ["arith-99-2", "arith-99-3"]]
    assert _eval_batch_ids(runtime) == fixed_batches * 3
    assert runtime.rollout_test_include_groups == [True] * 6
    # Training saw only its own dataset window, in order.
    train_ids = [
        [sample.sample_id for sample in batch]
        for batch in runtime.received_sample_batches
    ]
    assert train_ids == [["arith-0-0", "arith-0-1"], ["arith-0-2", "arith-0-3"]]
    # The facade leaves the include_groups bridge for training steps to the
    # runtime (record_rollouts=False here): legacy call shape, no kwarg.
    assert runtime.run_step_include_groups == [False, False]
    assert runtime.close_calls == 1

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    evaluations = manifest["evaluations"]
    assert [record["status"] for record in evaluations] == ["ok", "ok", "ok"]
    assert [record["policy_version"] for record in evaluations] == [0, 1, 2]
    for record in evaluations:
        assert record["sample_ids"] == ["arith-99-0", "arith-99-1", "arith-99-2", "arith-99-3"]
        assert record["mean_reward"] == pytest.approx(0.5)
        assert record["rewards"] == {
            sample_id: pytest.approx(0.5) for sample_id in record["sample_ids"]
        }
        assert record["seed"] is None
        assert record["num_prompts"] == 4
        assert record["siblings_per_prompt"] == 2
        assert record["total_rollouts"] == 8
        assert record["summary"]["num_groups"] == 4
        assert record["summary"]["num_rollouts"] == 8
        assert record["summary"]["policy_versions"] == {
            "min": record["policy_version"],
            "max": record["policy_version"],
        }
    # The first evaluation is the in-memory baseline: no comparison yet.
    assert "comparison" not in evaluations[0]
    for record in evaluations[1:]:
        comparison = record["comparison"]
        assert comparison["bootstrap_ci"]["resamples"] == config.evaluation.bootstrap_samples
        assert set(comparison["reward_mean"]["per_sample_delta"]) == set(record["sample_ids"])
    # Raw rollout records (baseline or current) never reach the manifest.
    assert "completion_token_ids" not in json.dumps(evaluations)
    # Totals and step records come only from the training run_step calls.
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert [record["sample_ids"] for record in manifest["step_results"]] == train_ids


@pytest.mark.parametrize(
    ("steps", "interval", "expected_versions"),
    [
        (3, 2, [2, 3]),  # interval hit at 2, final eval at 3
        (2, 1, [1, 2]),  # interval hits cover the final version: no extra eval
        (4, 4, [4]),  # interval hit at 4 doubles as the final eval
        (2, 8, [2]),  # no interval hit: the final eval still runs
    ],
    ids=["interval-plus-final", "final-already-evaluated", "interval-is-final", "final-only"],
)
def test_evaluation_interval_hits_and_final_eval_dedup_by_version(
    tmp_path, steps, interval, expected_versions
):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=steps),
        evaluation=_evaluation(sample_count=2, interval=interval, before_training=False),
    )
    runtime = _FakeRuntime(
        [_committed(version) for version in range(1, steps + 1)],
        rollout_test_results=[_empty_step(version) for version in expected_versions],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == steps
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    evaluations = manifest["evaluations"]
    assert [record["policy_version"] for record in evaluations] == expected_versions
    assert all(record["status"] == "ok" for record in evaluations)
    for record in evaluations[1:]:
        assert record["comparison"]["baseline_policy_version"] == expected_versions[0]
    # Exactly one fixed batch per evaluation, never the training dataset.
    assert _eval_batch_ids(runtime) == [["arith-99-0", "arith-99-1"]] * len(expected_versions)
    assert runtime.close_calls == 1


def test_evaluation_empty_step_never_triggers(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=2),
        evaluation=_evaluation(sample_count=2, interval=1, before_training=False),
    )
    runtime = _FakeRuntime(
        [_committed(1), _empty_step(1), _committed(2)],
        rollout_test_results=[_empty_step(1), _empty_step(2)],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    # Only the real optimizer updates at v1 and v2 triggered evaluations;
    # the vacuous step in between (still version 1) triggered nothing.
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["policy_version"] for record in manifest["evaluations"]] == [1, 2]
    assert len(runtime.rollout_test_batches) == 2


def test_evaluation_failure_before_training_zero_optimizer_calls_close_once(tmp_path):
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2, before_training=True),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_error=RuntimeError("eval backend down"),
    )

    with pytest.raises(RuntimeError, match="eval backend down"):
        _run_trainer(config, runtime)

    # The evaluation failed before any optimizer update was attempted.
    assert runtime.received_sample_batches == []
    assert len(runtime.rollout_test_batches) == 1
    assert runtime.close_calls == 1
    assert runtime.events[-1] == ("close",)
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluations"][0]["status"] == "failed"
    assert manifest["evaluations"][0]["policy_version"] == 0
    assert manifest["evaluations"][0]["error"] == "eval backend down"
    assert manifest["step_results"] == []
    assert manifest["failure_rate"] is None


def test_evaluation_failure_mid_run_records_failed_eval_and_stops(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=2),
        evaluation=_evaluation(sample_count=2, interval=1, before_training=False),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[],
        rollout_test_error=RuntimeError("eval backend down"),
    )

    with pytest.raises(RuntimeError, match="eval backend down"):
        _run_trainer(config, runtime)

    # One real update landed, then the interval evaluation failed loud:
    # no further training, no extra final evaluation, close exactly once.
    assert len(runtime.received_sample_batches) == 1
    assert len(runtime.rollout_test_batches) == 1
    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluations"] == [
        {
            "status": "failed",
            "policy_version": 1,
            "sample_ids": ["arith-99-0", "arith-99-1"],
            "error": "eval backend down",
            "num_prompts": 2,
            "seed": None,
            "siblings_per_prompt": 2,
            "total_rollouts": 4,
        }
    ]
    assert manifest["totals"] == {"accepted": 4, "excluded": 0, "pending": 0}
    assert len(manifest["step_results"]) == 1
    assert manifest["step_results"][0]["committed_version"] == 1


def test_evaluation_baseline_comparison_metrics_and_raw_records_stay_out_of_manifest(tmp_path):
    """Non-baseline evaluations pair against the first evaluation's raw records."""
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=2),
        evaluation=_evaluation(sample_count=2, interval=1, before_training=True),
    )
    improving = lambda sample_id, version, index: 1.0 if version >= 2 else 0.0
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[_empty_step(0), _empty_step(1), _empty_step(2)],
        reward_pattern=improving,
    )

    result, _ = _run_trainer(config, runtime)

    manifest_text = Path(result.manifest_path).read_text(encoding="utf-8")
    evaluations = json.loads(manifest_text)["evaluations"]
    assert [record["policy_version"] for record in evaluations] == [0, 1, 2]
    assert evaluations[0]["mean_reward"] == pytest.approx(0.0)
    assert evaluations[2]["mean_reward"] == pytest.approx(1.0)
    comparison = evaluations[2]["comparison"]
    assert comparison["reward_mean"]["previous_mean"] == pytest.approx(0.0)
    assert comparison["reward_mean"]["current_mean"] == pytest.approx(1.0)
    assert comparison["reward_mean"]["mean_delta"] == pytest.approx(1.0)
    assert comparison["reward_mean"]["per_sample_delta"] == {
        "arith-99-0": pytest.approx(1.0),
        "arith-99-1": pytest.approx(1.0),
    }
    # Every per-sample delta equals 1.0, so the CI collapses to a point.
    assert comparison["bootstrap_ci"]["lower"] == pytest.approx(1.0)
    assert comparison["bootstrap_ci"]["upper"] == pytest.approx(1.0)
    assert comparison["bootstrap_ci"]["resamples"] == config.evaluation.bootstrap_samples
    # Token ids are version-stamped: every fixed prompt's completion moved.
    assert comparison["identical_token_sequences"]["count"] == 0
    assert comparison["reward_transitions"] == {"improved": 2, "regressed": 0, "tied": 0}
    # The v1 evaluation is compared against the v0 baseline too: no movement.
    tie = evaluations[1]["comparison"]
    assert tie["reward_mean"]["mean_delta"] == pytest.approx(0.0)
    assert tie["reward_transitions"] == {"improved": 0, "regressed": 0, "tied": 2}
    # Raw records never reach the manifest, baseline included.
    assert "comparison" not in evaluations[0]
    assert "completion_token_ids" not in manifest_text


def test_evaluation_rejects_wrong_committed_version_loud(tmp_path):
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2, before_training=True),
    )
    # The frozen-policy call claims version 1 while version 0 is evaluated.
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[_empty_step(1)],
    )

    with pytest.raises(ValueError, match="policy version"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluations"][0]["status"] == "failed"
    assert "policy version" in manifest["evaluations"][0]["error"]


def test_evaluation_rejects_missing_rollout_groups_loud(tmp_path):
    """include_groups=True was requested but the runtime returned no groups."""
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2, before_training=True),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[_empty_step(0)],
        attach_rollout_groups=False,
    )

    with pytest.raises(ValueError, match="rollout_groups"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    assert runtime.close_calls == 1
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluations"][0]["status"] == "failed"


def test_evaluation_requires_unique_sample_ids(tmp_path):
    dataset_path = f"{__name__}:_DuplicateEvalDataset.Config"
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(
            sample_count=4, dataset=dataset_path, dataset_kwargs={}
        ),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    with pytest.raises(ValueError, match="duplicate sample_id"):
        _run_trainer(config, runtime)

    assert runtime.received_sample_batches == []
    assert runtime.rollout_test_batches == []
    assert runtime.close_calls == 1


def test_evaluation_accepts_honest_non_scoreable_rollouts(tmp_path):
    """Multi-turn-style partial scoring: a non-scoreable evaluation rollout
    (parse/infrastructure failure) carries no reward; the record reports the
    honest scored/expected counts and the per-group scored subset, and the
    run proceeds — first observed blocking the real three-turn IF held-out
    smoke (10 of 16 rewards at v0)."""
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2, before_training=True),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[_empty_step(0), _empty_step(1), _empty_step(2)],
        reward_pattern=lambda sample_id, version, index: (
            None if version == 0 and index >= 1 else 1.0
        ),
    )

    result, _factory = _run_trainer(config, runtime)

    assert result.steps == 2
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    evaluations = manifest["evaluations"]
    assert [record["status"] for record in evaluations] == ["ok", "ok", "ok"]
    baseline = evaluations[0]
    assert baseline["expected_rewards"] == 2 * _GROUP_SIZE
    assert baseline["scored_rewards"] == 2
    per_group = baseline["summary"]["rewards"]["per_group"]
    assert all(
        group["num_rollouts"] == _GROUP_SIZE and group["num_rewards"] == 1
        for group in per_group
    )
    assert baseline["mean_reward"] == 1.0
    # Later versions are fully scored and still pair against the baseline.
    assert evaluations[-1]["scored_rewards"] == 2 * _GROUP_SIZE
    assert evaluations[-1]["comparison"]["reward_mean"]["per_sample_delta"]


def test_evaluation_rejects_an_all_non_scoreable_evaluation(tmp_path):
    """Zero scored rollouts anywhere: no evaluation evidence, fail loud."""
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2, before_training=True),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[_empty_step(0)],
        reward_pattern=lambda sample_id, version, index: None,
    )

    with pytest.raises(ValueError, match="all-non-scoreable|no scored"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluations"][0]["status"] == "failed"


def test_evaluation_runs_single_final_eval_on_already_complete_resume(tmp_path):
    """An already-complete checkpoint trains nothing but still gets its final
    evaluation; before_training and the final eval dedup to one record."""
    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2, interval=8, before_training=True),
    )
    initial_state = {
        "policy_version": 2,
        "data_cursor": 3,
        "step_serial": 3,
        "totals": {"accepted": 8, "excluded": 0, "pending": 0},
    }
    runtime = _FakeRuntime(
        [],
        initial_state=initial_state,
        rollout_test_results=[_empty_step(2)],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 0
    assert result.final_policy_version == 2
    assert runtime.received_sample_batches == []
    assert len(runtime.rollout_test_batches) == 1
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["policy_version"] for record in manifest["evaluations"]] == [2]
    assert manifest["evaluations"][0]["status"] == "ok"
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert runtime.close_calls == 1


def test_rollout_test_preflight_and_evaluation_coexist_with_independent_iterators(tmp_path):
    """The saturation preflight and fixed evaluation use separate datasets and
    semantics; training data/totals come only from run_step."""

    config = _make_config(
        tmp_path,
        rollout_test=RolloutTestConfig(sample_count=2, max_accuracy=0.99),
        evaluation=_evaluation(sample_count=2, interval=1, before_training=True),
    )
    preflight_window = _preflight_step(
        {"g-test-0": (0.0, 1.0), "g-test-1": (0.0, 1.0)}, {}
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        rollout_test_results=[
            preflight_window,
            _empty_step(0),
            _empty_step(1),
            _empty_step(2),
        ],
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    # First rollout-test batch is the preflight on the next training window;
    # the next three are the fixed evaluation batches at v0, v1, v2.
    assert _eval_batch_ids(runtime) == [
        ["arith-0-0", "arith-0-1"],
        ["arith-99-0", "arith-99-1"],
        ["arith-99-0", "arith-99-1"],
        ["arith-99-0", "arith-99-1"],
    ]
    train_ids = [
        [sample.sample_id for sample in batch]
        for batch in runtime.received_sample_batches
    ]
    assert train_ids == [["arith-0-0", "arith-0-1"], ["arith-0-2", "arith-0-3"]]
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["rollout_test"]["status"] == "passed"
    assert manifest["rollout_test"]["accuracy"] == 0.5
    assert [record["policy_version"] for record in manifest["evaluations"]] == [0, 1, 2]
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}


# ---------------------------------------------------------------------------
# Training rollout diagnostics (config.train.logging.rl.record_rollouts):
# raw rollout JSONL under run_dir, step-record metrics evidence
# ---------------------------------------------------------------------------


def test_record_rollouts_preserves_pre_resolution_rollout_failure(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=1, logging=LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=True))),
    )
    failed = StepResult(
        state=RunState.FAILED,
        committed_version=0,
        accepted=0,
        excluded=0,
        pending=_GROUP_SIZE * _NUM_PROMPTS,
        optimizer_updated=False,
        error="rollout backend exploded",
    )
    runtime = _FakeRuntime([failed], attach_rollout_groups=False)

    with pytest.raises(RuntimeError, match="rollout backend exploded"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["step_results"][0]["pending"] == _GROUP_SIZE * _NUM_PROMPTS
    assert manifest["failures"] == [
        {"index": 0, "error": "rollout backend exploded"}
    ]
    assert not (_only_run_dir(tmp_path) / "rollouts.jsonl").exists()
    assert runtime.close_calls == 1


def test_record_rollouts_default_writes_no_rollouts_jsonl(tmp_path):
    config = _make_config(tmp_path)
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert not (Path(result.run_dir) / "rollouts.jsonl").exists()
    assert not (Path(result.run_dir) / "rollouts").exists()
    assert "rollout_parquet" not in json.loads(Path(result.manifest_path).read_text())
    assert runtime.run_step_include_groups == [False, False]


def test_record_rollouts_true_appends_full_rollout_records_per_step(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, logging=LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=True))),
    )
    runtime = _FakeRuntime(
        [_committed(1), _committed(2)],
        record_rollouts=True,
    )

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    train_ids = [
        [sample.sample_id for sample in batch]
        for batch in runtime.received_sample_batches
    ]
    for record in manifest["step_results"]:
        # Step records carry the actual sample ids plus the rollout/training
        # metric evidence; the legacy fields stay untouched.
        assert record["sample_ids"] == train_ids[record["index"]]
        assert record["rollout_metrics"]["num_groups"] == _NUM_PROMPTS
        assert record["rollout_metrics"]["num_rollouts"] == _GROUP_SIZE * _NUM_PROMPTS
        assert record["training_metrics"] is None  # field not landed yet
        assert record["rewards"] != {}  # attached per-group rewards
        assert "probe" in record

    lines = (Path(result.run_dir) / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    # 2 steps x 2 prompts x group_size 2 rollouts x 1 turn each.
    assert len(lines) == 2 * _NUM_PROMPTS * _GROUP_SIZE
    long_body = "y" * 80
    for line in lines:
        record = json.loads(line)
        assert record["group_id"].startswith("train-")
        # Full text / token ids / logprobs preserved verbatim, not truncated.
        assert len(record["completion_token_ids"]) == 3
        assert len(record["behavior_logprobs"]) == 3
        assert long_body in record["message"]["content"]
        assert record["reward"] in (0.0, 1.0)
        assert record["turn_index"] == 0


def test_evaluation_raw_records_never_land_in_training_rollouts_jsonl(tmp_path):
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=1, logging=LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=True))),
        evaluation=_evaluation(sample_count=2, interval=1, before_training=True),
    )
    runtime = _FakeRuntime(
        [_committed(1)],
        rollout_test_results=[_empty_step(0), _empty_step(1)],
        record_rollouts=True,
    )

    result, _ = _run_trainer(config, runtime)

    # Evaluations at v0 and v1 both rolled the fixed snapshot...
    assert _eval_batch_ids(runtime) == [["arith-99-0", "arith-99-1"]] * 2
    # ...but only the single training step's groups hit the JSONL artifact.
    lines = (Path(result.run_dir) / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == _NUM_PROMPTS * _GROUP_SIZE
    assert all(json.loads(line)["group_id"].startswith("train-") for line in lines)

# ---------------------------------------------------------------------------
# On-policy pipeline schedule (PipelinedConfig): prepare/commit/wait loop
#
# The pipeline branch is gated on the schedule config TYPE. The facade drives
# the runtime's prepare_step (returns a future) / commit_prepared (returns a
# real PipelineCommit) / wait_checkpoint (returns the durable StepResult)
# bridges in this exact order per committed update: commit -> start the next
# prepare (never on the final update) -> await the current durable checkpoint
# -> append the manifest entry -> await the next prepare. The first batch has
# no previous commit to overlap with, so its prepare future is awaited before
# the first commit (one "prepare_awaited" per batch, immediately after the
# first "prepare" for batch 0). A manifest entry
# never lands before wait_checkpoint succeeds; a failed next prepare still
# lets the current commit become durable and recorded first; a failed durable
# wait never re-awaits the in-flight next prepare (its cancellation is the
# same failure, never a second fabricated exception). The SyncConfig branch
# above is unchanged.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _PreparedToken:
    """Opaque prepared-batch stand-in handed back to commit_prepared."""

    index: int
    samples: tuple


class _FakePipelineFuture:
    """Future-like handle returned by the pipeline runtime's prepare_step."""

    def __init__(self, runtime, index: int, error=None):
        self._runtime = runtime
        self.index = index
        self._error = error
        self.result_calls = 0

    def result(self, timeout=None):
        self.result_calls += 1
        self._runtime.events.append(("prepare_awaited", self.index))
        if self._error is not None:
            raise self._error
        return _PreparedToken(self.index, self._runtime.received_sample_batches[self.index])


class _FakePipelineRuntime:
    """Fake runtime implementing the pinned pipeline bridge protocol.

    ``step_results`` are the canned per-commit results, each wrapped in a
    real :class:`PipelineCommit`; ``wait_checkpoint`` returns the commit's own
    result unless ``wait_results`` overrides it (e.g. a save-failure
    reconstruction), and asserts it received the exact issued commit object —
    never a rebuilt one. ``prepare_errors`` raises from that index's future
    ``.result()``. With ``record_rollouts`` the commit result carries real
    rollout groups built from the actual batch, mirroring the runtime's
    ``include_groups`` bridge.

    Age-1 mirroring: ``commit_prepared`` accepts the opt-in
    ``lookahead_samples`` keyword and records every call in
    ``lookahead_calls``; on a COMMITTED optimizer update the lookahead rides
    the commit as ``next_prepared`` (a token carrying the next commit index),
    unless ``lookahead_errors`` fails it — then the commit carries
    ``next_error`` instead, exactly like the real controller. A vacuous or
    failed commit never produces a ``next_prepared``. Every prepared token
    handed back to ``commit_prepared`` is recorded in ``received_prepared``
    so tests can assert object identity across iterations.
    """

    def __init__(
        self,
        step_results,
        *,
        initial_state=None,
        prepare_errors=None,
        wait_results=None,
        record_rollouts=False,
        lookahead_errors=None,
    ):
        self._step_results = list(step_results)
        self._prepare_errors = dict(prepare_errors or {})
        self._wait_results = dict(wait_results or {})
        self._lookahead_errors = dict(lookahead_errors or {})
        self._record_rollouts = record_rollouts
        self.initial_state = dict(_FRESH_STATE) if initial_state is None else initial_state
        self.events: list[tuple] = []
        self.close_calls = 0
        self.received_sample_batches: list[tuple] = []
        self.futures: list[_FakePipelineFuture] = []
        self.commits: list[PipelineCommit] = []
        self.waited_commits: list[PipelineCommit] = []
        self.lookahead_calls: list[tuple[int, tuple]] = []
        self.received_prepared: list = []
        self._group_serial = 0
        self.controller_state = dict(prepared=None, prepare_task=None, committing_batch=None, pending_save=None)
        self.current_version = 0

    def run_rollout_test(self, samples, *, include_groups=False):
        assert include_groups
        assert all(value is None for value in self.controller_state.values())
        self.events.append(("run_rollout_test", tuple(sample.sample_id for sample in samples)))
        result = _empty_step(self.current_version)
        helper = _FakeRuntime([], rollout_test_results=[result])
        return helper._attach_groups(result, tuple(samples), "eval")

    def _build_groups(self, samples, version):
        groups = []
        for sample in samples:
            self._group_serial += 1
            serial = self._group_serial
            rollouts = []
            for index in range(_GROUP_SIZE):
                reward = 1.0 if index == 0 else 0.0
                rollouts.append(
                    Rollout(
                        sample_id=sample.sample_id,
                        policy_version=version,
                        status=RolloutStatus.COMPLETED,
                        turns=(
                            Turn(
                                completion=Completion(
                                    token_ids=(7100 + version, 7200 + index, 7300 + serial),
                                    behavior_logprobs=(-0.5, -1.5, -2.5),
                                    finish_reason="stop",
                                    policy_version=version,
                                    request_id=f"pipe-req-{serial}-{index}",
                                    rollout_id=f"pipe-ro-{serial}-{index}",
                                    message={
                                        "role": "assistant",
                                        "content": f"pipe response {serial}-{index} " + "y" * 80,
                                    },
                                ),
                                prompt_token_ids=(101, 202, 303),
                            ),
                        ),
                        reward=RubricOutput(reward=reward),
                    )
                )
            groups.append(
                RolloutGroup(
                    group_id=f"pipe-{serial}",
                    sample_id=sample.sample_id,
                    rollouts=tuple(rollouts),
                )
            )
        return tuple(groups)

    def prepare_step(self, samples):
        index = len(self.received_sample_batches)
        batch = tuple(samples)
        assert len(batch) == _NUM_PROMPTS, f"expected {_NUM_PROMPTS} samples, got {len(batch)}"
        self.received_sample_batches.append(batch)
        self.events.append(("prepare", index, tuple(sample.sample_id for sample in batch)))
        future = _FakePipelineFuture(self, index, error=self._prepare_errors.get(index))
        self.futures.append(future)
        return future

    def commit_prepared(self, prepared, *, lookahead_samples=None):
        index = prepared.index
        self.events.append(("commit", index))
        self.received_prepared.append(prepared)
        if lookahead_samples is not None:
            self.lookahead_calls.append((index, tuple(lookahead_samples)))
        result = self._step_results[index]
        if self._record_rollouts:
            groups = self._build_groups(prepared.samples, result.committed_version)
            result = dataclasses.replace(
                result,
                rollout_groups=groups,
                rollout_metrics=summarize_rollout_groups(groups),
                rewards={
                    group.group_id: tuple(rollout.reward.reward for rollout in group.rollouts)
                    for group in groups
                },
            )
        pre_commit = (
            result.committed_version - 1 if result.optimizer_updated else result.committed_version
        )
        next_prepared = None
        next_error = None
        if lookahead_samples is not None and result.state is RunState.COMMITTED:
            error = self._lookahead_errors.get(index)
            if error is not None:
                next_error = error
            elif result.optimizer_updated:
                next_prepared = _PreparedToken(index + 1, tuple(lookahead_samples))
        commit = PipelineCommit(
            result=result,
            pre_commit_version=pre_commit,
            batch_serial=index + 1,
            save_started_ns=10_000 + index if result.optimizer_updated else None,
            next_prepared=next_prepared,
            next_error=next_error,
        )
        self.commits.append(commit)
        return commit

    def wait_checkpoint(self, commit):
        index = commit.batch_serial - 1
        self.events.append(("wait", index))
        if index >= len(self.commits) or commit is not self.commits[index]:
            raise AssertionError(
                "wait_checkpoint must receive the exact PipelineCommit the "
                "runtime issued, never a rebuilt one"
            )
        self.waited_commits.append(commit)
        self.current_version = commit.result.committed_version
        override = self._wait_results.get(index)
        if override is not None:
            if (
                self._record_rollouts
                and override.rollout_groups is None
                and commit.result.rollout_groups is not None
            ):
                # The real save-failure reconstruction keeps the resolved
                # rollout evidence while dropping the install claims.
                override = dataclasses.replace(
                    override,
                    rollout_groups=commit.result.rollout_groups,
                    rollout_metrics=commit.result.rollout_metrics,
                )
            return override
        return commit.result

    def close(self):
        self.close_calls += 1
        self.events.append(("close",))


def _pipeline_config(tmp_path: Path, **overrides) -> RLConfig:
    overrides.setdefault("schedule", PipelinedConfig())
    return _make_config(tmp_path, **overrides)


def _event_names(runtime) -> list:
    return [event[0] for event in runtime.events]


def test_pipeline_loop_overlaps_the_next_prepare_with_the_durable_wait(tmp_path):
    config = _pipeline_config(tmp_path)
    runtime = _FakePipelineRuntime([_committed(1), _committed(2)])

    result, factory = _run_trainer(config, runtime)

    assert result.steps == 2
    assert result.final_policy_version == 2
    _assert_invocation_config(factory, config, result)
    # The exact pipeline order: the first prepare is awaited before the
    # first commit (no previous commit exists to overlap it with); each next
    # prepare STARTS before the current commit's durable wait (the DCP-save
    # overlap), and its result is awaited only after the current step was
    # recorded.
    assert _event_names(runtime) == [
        "prepare",
        "prepare_awaited",
        "commit",
        "prepare",
        "wait",
        "prepare_awaited",
        "commit",
        "wait",
        "close",
    ]
    assert runtime.events[0][1:] == (0, ("arith-0-0", "arith-0-1"))
    assert runtime.events[3][1:] == (1, ("arith-0-2", "arith-0-3"))
    # The final update never started another prepare.
    assert len(runtime.received_sample_batches) == 2
    # wait_checkpoint received the exact issued commit objects.
    assert runtime.waited_commits == runtime.commits
    assert runtime.close_calls == 1

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["state"] for record in manifest["step_results"]] == [
        "committed",
        "committed",
    ]
    assert [record["committed_version"] for record in manifest["step_results"]] == [1, 2]
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert manifest["failure_rate"] == 0.0


def test_pipeline_evaluation_waits_for_barrier_before_next_prepare(tmp_path):
    config = _pipeline_config(
        tmp_path,
        evaluation=_evaluation(sample_count=4, interval=1, before_training=False),
    )
    runtime = _FakePipelineRuntime([_committed(1), _committed(2)])
    runtime.current_version = 0
    runtime.controller_state = {
        "prepared": None,
        "prepare_task": None,
        "committing_batch": None,
        "pending_save": None,
    }

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["policy_version"] for record in manifest["evaluations"]] == [1, 2]
    assert _event_names(runtime) == [
        "prepare", "prepare_awaited", "commit", "wait",
        "run_rollout_test", "run_rollout_test",
        "prepare", "prepare_awaited", "commit", "wait",
        "run_rollout_test", "run_rollout_test", "close",
    ]


def test_pipeline_final_update_never_prepares_another_batch(tmp_path):
    config = _pipeline_config(tmp_path, train=_train(tmp_path, steps=1))
    runtime = _FakePipelineRuntime([_committed(1)])

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert _event_names(runtime) == ["prepare", "prepare_awaited", "commit", "wait", "close"]
    assert len(runtime.received_sample_batches) == 1
    assert runtime.futures[0].result_calls == 1


def test_pipeline_manifest_entry_lands_only_after_the_durable_wait(tmp_path):
    config = _pipeline_config(tmp_path)
    save_failed = StepResult(
        state=RunState.FAILED,
        committed_version=0,
        accepted=_GROUP_SIZE * _NUM_PROMPTS,
        excluded=0,
        pending=0,
        optimizer_updated=False,
        error="RuntimeError: dcp boom",
    )
    runtime = _FakePipelineRuntime(
        [_committed(1), _committed(2)],
        wait_results={0: save_failed},
    )

    with pytest.raises(RuntimeError, match="dcp boom"):
        _run_trainer(config, runtime)

    # The commit claimed COMMITTED v1, but the failed durable wait rewrote it:
    # only the durable record entered the manifest.
    assert runtime.commits[0].result.state is RunState.COMMITTED
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    (record,) = manifest["step_results"]
    assert record["state"] == "failed"
    assert record["committed_version"] == 0
    assert record["optimizer_updated"] is False
    assert "dcp boom" in record["error"]
    assert manifest["failures"] == [{"index": 0, "error": record["error"]}]
    # The next prepare was started before the wait... and never re-awaited
    # after the failure: its cancellation is the same failure, never a second
    # fabricated exception.
    assert _event_names(runtime)[:4] == ["prepare", "prepare_awaited", "commit", "prepare"]
    assert runtime.futures[1].result_calls == 0
    assert runtime.close_calls == 1


def test_pipeline_next_prepare_failure_is_raised_after_the_current_commit_is_recorded(tmp_path):
    config = _pipeline_config(tmp_path)
    runtime = _FakePipelineRuntime(
        [_committed(1), _committed(2)],
        prepare_errors={1: RuntimeError("rollout boom")},
    )

    with pytest.raises(RuntimeError, match="rollout boom"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    committed, failed = manifest["step_results"]
    # The current commit was awaited and recorded BEFORE the prepare error
    # propagated; the failed next prepare is the following step's record.
    assert committed["state"] == "committed"
    assert committed["committed_version"] == 1
    assert failed["state"] == "failed"
    assert failed["index"] == 1
    assert failed["sample_ids"] == ["arith-0-2", "arith-0-3"]
    assert "rollout boom" in failed["error"]
    assert runtime.events.index(("wait", 0)) < runtime.events.index(("prepare_awaited", 1))
    assert runtime.close_calls == 1


def test_pipeline_failed_commit_starts_no_next_prepare(tmp_path):
    config = _pipeline_config(tmp_path)
    failed_commit = StepResult(
        state=RunState.FAILED,
        committed_version=0,
        accepted=_GROUP_SIZE * _NUM_PROMPTS,
        excluded=0,
        pending=0,
        optimizer_updated=False,
        error="RuntimeError: probe boom",
    )
    runtime = _FakePipelineRuntime([failed_commit, _committed(2)])

    with pytest.raises(RuntimeError, match="probe boom"):
        _run_trainer(config, runtime)

    # A commit whose transaction failed before the barrier never opens the
    # gate: no next prepare was started.
    assert _event_names(runtime) == ["prepare", "prepare_awaited", "commit", "wait", "close"]
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    (record,) = manifest["step_results"]
    assert record["state"] == "failed"
    assert "probe boom" in record["error"]
    assert runtime.close_calls == 1


def test_pipeline_empty_steps_do_not_count_toward_the_update_target(tmp_path):
    config = _pipeline_config(tmp_path, train=_train(tmp_path, steps=1))
    runtime = _FakePipelineRuntime([_empty_step(0), _committed(1)])

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert result.final_policy_version == 1
    assert _event_names(runtime) == [
        "prepare",
        "prepare_awaited",
        "commit",
        "prepare",
        "wait",
        "prepare_awaited",
        "commit",
        "wait",
        "close",
    ]
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["optimizer_updated"] for record in manifest["step_results"]] == [False, True]
    assert manifest["totals"] == {"accepted": 4, "excluded": 4, "pending": 0}


def test_pipeline_empty_step_budget_exhaustion_fails_loud(tmp_path):
    config = _pipeline_config(
        tmp_path,
        train=_train(tmp_path, steps=1),
        schedule=PipelinedConfig(max_consecutive_empty_steps=2),
    )
    runtime = _FakePipelineRuntime([_empty_step(0), _empty_step(0), _empty_step(0)])

    with pytest.raises(RuntimeError, match="max_consecutive_empty_steps"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["step_results"]) == 3
    assert all(record["optimizer_updated"] is False for record in manifest["step_results"])
    assert "max_consecutive_empty_steps" in manifest["failures"][0]["error"]
    assert runtime.close_calls == 1


def test_pipeline_fixed_batch_reuses_one_materialized_batch(tmp_path):
    config = _pipeline_config(
        tmp_path,
        environment=_environment(dataset_mode="fixed_batch"),
    )
    runtime = _FakePipelineRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    batches = runtime.received_sample_batches
    assert len(batches) == 2
    assert batches[0] == batches[1]
    expected = tuple(ArithmeticDatasetConfig(seed=0, num_samples=16).build())[: config.algorithm.num_prompts_per_step]
    assert batches[0] == expected


def test_pipeline_resume_continues_from_the_persisted_cursor_and_serial(tmp_path):
    config = _pipeline_config(tmp_path)  # steps=2 is the TOTAL update target
    initial_state = {
        "policy_version": 1,
        "data_cursor": 3,
        "step_serial": 3,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }
    runtime = _FakePipelineRuntime([_committed(2)], initial_state=initial_state)

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert result.final_policy_version == 2
    assert len(runtime.received_sample_batches) == 1
    first_batch = runtime.received_sample_batches[0]
    assert tuple(sample.sample_id for sample in first_batch) == ("arith-0-3", "arith-0-4")

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["initial_policy_version"] == 1
    assert manifest["initial_data_cursor"] == 3
    assert [record["index"] for record in manifest["step_results"]] == [3]
    assert manifest["step_results"][0]["committed_version"] == 2
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert runtime.close_calls == 1


def test_pipeline_logs_only_resume_keeps_last_durable_version_after_deferred_skip(tmp_path):
    config = _pipeline_config(
        tmp_path,
        train=_train(tmp_path, steps=2, ckpt_interval=3, logging={"save_weights": False}),
    )
    initial_state = {
        "policy_version": 1,
        "data_cursor": 2,
        "step_serial": 1,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }
    # An empty draw resolves inline. Only the wait settles the next update's save.
    empty = dataclasses.replace(_empty_step(1), checkpoint_saved=False)
    pending = dataclasses.replace(
        _committed(2), trained_version=2, published_version=2, training_metrics={"loss": 0.25}
    )
    runtime = _FakePipelineRuntime(
        [empty, pending],
        initial_state=initial_state,
        wait_results={1: dataclasses.replace(pending, checkpoint_saved=False)},
    )

    result, _ = _run_trainer(config, runtime)

    assert runtime.commits[1].result.checkpoint_saved is None
    assert runtime.waited_commits == runtime.commits
    assert result.steps == 1 and result.final_policy_version == 2
    assert result.ckpt_dir is None
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["save_weights"] is False
    assert manifest["trained_version"] == manifest["published_version"] == 2
    assert manifest["last_durable_checkpoint"] == 1
    records = manifest["step_results"]
    journal = (Path(result.run_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    events = [row for row in map(json.loads, journal) if row.get("event") == "rl_step"]
    assert [row["index"] for row in records] == [1, 2]
    assert [row["rl/step_serial"] for row in events] == [1, 2]
    assert all(row["checkpoint_saved"] is False for row in (*records, *events))
    assert "trainer/step" not in events[0]
    assert events[1]["trainer/step"] == 2
    assert events[1]["training_metrics"]["loss"] == 0.25


def test_pipeline_resume_already_complete_prepares_nothing(tmp_path):
    _RECORDED_PULLS.clear()
    recording_path = f"{__name__}:_RecordingDataset.Config"
    config = _pipeline_config(tmp_path, dataset_path=recording_path)  # steps=2
    initial_state = {
        "policy_version": 2,
        "data_cursor": 3,
        "step_serial": 3,
        "totals": {"accepted": 8, "excluded": 0, "pending": 0},
    }
    runtime = _FakePipelineRuntime([], initial_state=initial_state)

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 0
    assert result.final_policy_version == 2
    assert _RECORDED_PULLS == []
    assert runtime.received_sample_batches == []
    assert runtime.events == [("close",)]
    assert runtime.close_calls == 1

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["initial_policy_version"] == 2
    assert manifest["step_results"] == []
    assert manifest["final_policy_version"] == 2


def test_pipeline_count_closure_violation_fails_loud_and_closes_once(tmp_path):
    config = _pipeline_config(tmp_path)
    malformed = StepResult(
        state=RunState.COMMITTED,
        committed_version=1,
        accepted=1,
        excluded=0,
        pending=0,
        optimizer_updated=True,
        error=None,
    )
    runtime = _FakePipelineRuntime([malformed, _committed(2)])

    with pytest.raises(ValueError, match="count closure"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    # The malformed result never entered the totals; the failure is recorded.
    assert manifest["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert "count closure" in manifest["failures"][0]["error"]
    assert runtime.close_calls == 1


def test_pipeline_wait_result_must_be_a_step_result(tmp_path):
    config = _pipeline_config(tmp_path)
    runtime = _FakePipelineRuntime([_committed(1)], wait_results={0: "not-a-result"})

    with pytest.raises(TypeError, match="wait_checkpoint must return StepResult"):
        _run_trainer(config, runtime)

    assert runtime.close_calls == 1


def test_pipeline_commit_must_be_a_pipeline_commit(tmp_path):
    config = _pipeline_config(tmp_path, train=_train(tmp_path, steps=1))
    runtime = _FakePipelineRuntime([_committed(1)])
    runtime.commit_prepared = lambda prepared: object()

    with pytest.raises(TypeError, match="commit_prepared must return PipelineCommit"):
        _run_trainer(config, runtime)

    assert runtime.close_calls == 1


def test_pipeline_record_rollouts_appends_the_durable_step_evidence(tmp_path):
    config = _pipeline_config(
        tmp_path,
        train=_train(tmp_path, logging=LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=True))),
    )
    runtime = _FakePipelineRuntime(
        [_committed(1), _committed(2)],
        record_rollouts=True,
    )

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    train_ids = [
        [sample.sample_id for sample in batch]
        for batch in runtime.received_sample_batches
    ]
    for record in manifest["step_results"]:
        assert record["sample_ids"] == train_ids[record["index"]]
        assert record["rollout_metrics"]["num_groups"] == _NUM_PROMPTS
        assert record["rollout_metrics"]["num_rollouts"] == _GROUP_SIZE * _NUM_PROMPTS
        assert record["rewards"] != {}

    lines = (Path(result.run_dir) / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    # 2 steps x 2 prompts x group_size 2 rollouts x 1 turn each.
    assert len(lines) == 2 * _NUM_PROMPTS * _GROUP_SIZE
    for line in lines:
        record = json.loads(line)
        assert record["group_id"].startswith("pipe-")
        assert len(record["completion_token_ids"]) == 3
        assert record["reward"] in (0.0, 1.0)


def test_pipeline_zero_variance_warning_fires_at_the_threshold(tmp_path, caplog):
    config = _pipeline_config(
        tmp_path,
        train=_train(tmp_path, steps=1),
        schedule=PipelinedConfig(zero_variance_warning_threshold=2),
    )
    zero_variance = dataclasses.replace(
        _empty_step(0),
        rewards={"g1-0": (1.0, 1.0), "g1-1": (0.5, 0.5)},
        rollout_metrics=_summarize_with_truncation(0, (1.0, 1.0, 0.5, 0.5)),
    )
    runtime = _FakePipelineRuntime([zero_variance, zero_variance, _committed(1)])

    with caplog.at_level("WARNING", logger="titaninfra.rl.trainer"):
        result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    warnings = [
        record
        for record in caplog.records
        if "too easy or insufficiently varied" in record.getMessage()
    ]
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# Age-1 pipeline schedule (PipelinedConfig max_policy_age=1): lookahead flow
#
# Gated on the schedule's ``max_policy_age == 1``. Per committed update the
# facade takes the next batch's samples BEFORE the current commit and hands
# them to ``commit_prepared(prepared, lookahead_samples=...)`` — the next
# batch's rollout overlaps the current batch's optimizer update inside the
# controller. The next iteration commits ``commit.next_prepared`` directly:
# no ``prepare_step`` call happens for a lookahead batch, and the final
# update never carries a lookahead. A vacuous step starts no lookahead, so
# its ``next_prepared`` is None and the facade re-prepares the same next
# samples through the public ``prepare_step`` bridge. A commit's
# ``next_error`` (a failed lookahead) is raised only after the current
# commit's durable wait succeeded and its manifest entry landed, attributed
# to the next step's sample identity. The age-0 branch above is byte-for-byte
# unchanged, and the manifest attaches ``policy_age`` only when the StepResult
# carries one.
# ---------------------------------------------------------------------------


def _age1_config(tmp_path: Path, **overrides) -> RLConfig:
    overrides.setdefault("schedule", PipelinedConfig(max_policy_age=1, overlap="train"))
    overrides.setdefault("algorithm", _algorithm(off_policy_correction="ppo_clip"))
    return _make_config(tmp_path, **overrides)


def _aged(result: StepResult, age: int) -> StepResult:
    """Attach the consumption-time policy age the real controller computes."""
    return dataclasses.replace(result, policy_age=age)


def test_age1_passes_the_lookahead_into_the_current_commit_and_uses_next_prepared(tmp_path):
    config = _age1_config(tmp_path)
    runtime = _FakePipelineRuntime([_aged(_committed(1), 0), _aged(_committed(2), 1)])

    result, factory = _run_trainer(config, runtime)

    assert result.steps == 2
    assert result.final_policy_version == 2
    _assert_invocation_config(factory, config, result)
    # The next batch rides the current commit: no prepare_step call exists
    # for it, and the final update carries no lookahead.
    assert _event_names(runtime) == [
        "prepare",
        "prepare_awaited",
        "commit",
        "wait",
        "commit",
        "wait",
        "close",
    ]
    (lookahead_index, lookahead_samples) = runtime.lookahead_calls[0]
    assert lookahead_index == 0
    assert tuple(sample.sample_id for sample in lookahead_samples) == ("arith-0-2", "arith-0-3")
    # The lookahead samples are the exact objects the drained next_prepared
    # batch carries.
    assert runtime.commits[0].next_prepared.samples == lookahead_samples
    # The second commit received the exact next_prepared object issued by the
    # first commit — never a rebuilt batch.
    assert runtime.received_prepared[1] is runtime.commits[0].next_prepared
    assert runtime.waited_commits == runtime.commits
    assert runtime.close_calls == 1

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["state"] for record in manifest["step_results"]] == [
        "committed",
        "committed",
    ]
    assert [record["policy_age"] for record in manifest["step_results"]] == [0, 1]
    assert [record["committed_version"] for record in manifest["step_results"]] == [1, 2]
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}


def test_age1_final_update_never_carries_a_lookahead(tmp_path):
    config = _age1_config(tmp_path, train=_train(tmp_path, steps=1))
    runtime = _FakePipelineRuntime([_aged(_committed(1), 0)])

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert _event_names(runtime) == ["prepare", "prepare_awaited", "commit", "wait", "close"]
    assert runtime.lookahead_calls == []
    assert len(runtime.received_sample_batches) == 1
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["policy_age"] for record in manifest["step_results"]] == [0]


def test_age1_vacuous_step_reprepares_the_same_next_samples_publicly(tmp_path):
    config = _age1_config(tmp_path)
    runtime = _FakePipelineRuntime(
        [_aged(_empty_step(0), 0), _aged(_committed(1), 0), _aged(_committed(2), 1)]
    )

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert result.final_policy_version == 2
    assert _event_names(runtime) == [
        "prepare",
        "prepare_awaited",
        "commit",
        "wait",
        "prepare",
        "prepare_awaited",
        "commit",
        "wait",
        "commit",
        "wait",
        "close",
    ]
    # The vacuous commit consumed its lookahead request without rolling it
    # out (next_prepared is None); the facade re-prepared the SAME next
    # samples through the public bridge, then that batch's own commit carried
    # the following lookahead.
    assert [index for index, _ in runtime.lookahead_calls] == [0, 1]
    vacuous_lookahead = runtime.lookahead_calls[0][1]
    reprepare_batch = runtime.received_sample_batches[1]
    assert tuple(sample.sample_id for sample in vacuous_lookahead) == (
        "arith-0-2",
        "arith-0-3",
    )
    assert reprepare_batch == vacuous_lookahead
    assert runtime.received_prepared[2] is runtime.commits[1].next_prepared
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert [record["policy_age"] for record in manifest["step_results"]] == [0, 0, 1]
    assert [record["optimizer_updated"] for record in manifest["step_results"]] == [
        False,
        True,
        True,
    ]
    assert runtime.close_calls == 1


def test_age1_next_error_is_raised_after_the_current_commit_is_recorded(tmp_path):
    config = _age1_config(tmp_path)
    runtime = _FakePipelineRuntime(
        [_aged(_committed(1), 0), _aged(_committed(2), 1)],
        lookahead_errors={0: RuntimeError("lookahead boom")},
    )

    with pytest.raises(RuntimeError, match="lookahead boom"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    committed, failed = manifest["step_results"]
    # The current commit became durable and was recorded BEFORE the lookahead
    # failure propagated; the failure is attributed to the next step and its
    # sample identity.
    assert committed["state"] == "committed"
    assert committed["committed_version"] == 1
    assert committed["policy_age"] == 0
    assert failed["state"] == "failed"
    assert failed["index"] == 1
    assert failed["sample_ids"] == ["arith-0-2", "arith-0-3"]
    assert "lookahead boom" in failed["error"]
    assert manifest["failures"] == [{"index": 1, "error": failed["error"]}]
    # The failed lookahead never became a public prepare.
    assert _event_names(runtime) == ["prepare", "prepare_awaited", "commit", "wait", "close"]
    assert runtime.close_calls == 1


def test_age1_failed_durable_wait_wins_over_the_lookahead_error(tmp_path):
    config = _age1_config(tmp_path)
    save_failed = StepResult(
        state=RunState.FAILED,
        committed_version=0,
        accepted=_GROUP_SIZE * _NUM_PROMPTS,
        excluded=0,
        pending=0,
        optimizer_updated=False,
        error="RuntimeError: dcp boom",
    )
    runtime = _FakePipelineRuntime(
        [_aged(_committed(1), 0), _aged(_committed(2), 1)],
        wait_results={0: save_failed},
        lookahead_errors={0: RuntimeError("lookahead boom")},
    )

    with pytest.raises(RuntimeError, match="dcp boom"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    (record,) = manifest["step_results"]
    assert record["state"] == "failed"
    assert record["committed_version"] == 0
    assert "dcp boom" in record["error"]
    assert "lookahead boom" not in json.dumps(manifest)
    assert runtime.close_calls == 1


def test_age1_lookahead_respects_the_empty_step_budget(tmp_path):
    config = _age1_config(
        tmp_path,
        schedule=PipelinedConfig(
            max_policy_age=1, overlap="train", max_consecutive_empty_steps=1
        ),
    )
    runtime = _FakePipelineRuntime(
        [_aged(_empty_step(0), 0), _aged(_empty_step(0), 0), _aged(_committed(1), 0)]
    )

    with pytest.raises(RuntimeError, match="max_consecutive_empty_steps"):
        _run_trainer(config, runtime)

    # The first (vacuous-bound) commit still carried a lookahead — the budget
    # allowed one more empty step — but the second commit, whose vacuous
    # outcome would exhaust the budget, carried none.
    assert [index for index, _ in runtime.lookahead_calls] == [0]
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["step_results"]) == 2
    assert "max_consecutive_empty_steps" in manifest["failures"][0]["error"]
    assert runtime.close_calls == 1


def test_age1_dataset_exhaustion_before_the_commit_is_deferred_and_attributed(tmp_path):
    config = _age1_config(
        tmp_path,
        environment=_environment(dataset_kwargs={"seed": 0, "num_samples": 2}),
    )
    runtime = _FakePipelineRuntime([_aged(_committed(1), 0), _aged(_committed(2), 1)])

    with pytest.raises(RuntimeError, match="exhausted"):
        _run_trainer(config, runtime)

    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text(encoding="utf-8"))
    committed, failed = manifest["step_results"]
    # The current commit still became durable and was recorded first; the
    # next batch's sampling failure is attributed to the next step. No
    # lookahead was passed — the samples never existed.
    assert committed["state"] == "committed"
    assert failed["state"] == "failed"
    assert failed["index"] == 1
    assert "exhausted" in failed["error"]
    assert runtime.lookahead_calls == []
    assert _event_names(runtime) == ["prepare", "prepare_awaited", "commit", "wait", "close"]
    assert runtime.close_calls == 1


def test_age1_record_rollouts_appends_the_lookahead_step_evidence(tmp_path):
    config = _age1_config(
        tmp_path,
        train=_train(tmp_path, logging=LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=True))),
    )
    runtime = _FakePipelineRuntime(
        [_aged(_committed(1), 0), _aged(_committed(2), 1)],
        record_rollouts=True,
    )

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    # The manifest's sample identity for the lookahead step is the batch that
    # rode the previous commit, and the raw rollout records align with it.
    lookahead_samples = runtime.commits[0].next_prepared.samples
    assert manifest["step_results"][1]["sample_ids"] == [
        sample.sample_id for sample in lookahead_samples
    ]
    for record in manifest["step_results"]:
        assert record["rollout_metrics"]["num_rollouts"] == _GROUP_SIZE * _NUM_PROMPTS
        assert record["rewards"] != {}
        assert "policy_age" in record

    lines = (Path(result.run_dir) / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    # 2 steps x 2 prompts x group_size 2 rollouts x 1 turn each.
    assert len(lines) == 2 * _NUM_PROMPTS * _GROUP_SIZE
    for line in lines:
        record = json.loads(line)
        assert record["group_id"].startswith("pipe-")
    assert runtime.close_calls == 1


def test_age1_fixed_batch_reuses_one_materialized_batch_as_the_lookahead(tmp_path):
    config = _age1_config(
        tmp_path,
        environment=_environment(dataset_mode="fixed_batch"),
    )
    runtime = _FakePipelineRuntime([_aged(_committed(1), 0), _aged(_committed(2), 1)])

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    (lookahead_index, lookahead_samples) = runtime.lookahead_calls[0]
    assert lookahead_index == 0
    assert lookahead_samples == runtime.received_sample_batches[0]
    assert runtime.received_prepared[1] is runtime.commits[0].next_prepared


def test_age1_resume_continues_from_the_persisted_cursor_and_serial(tmp_path):
    config = _age1_config(tmp_path)  # steps=2 is the TOTAL update target
    initial_state = {
        "policy_version": 1,
        "data_cursor": 3,
        "step_serial": 3,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }
    runtime = _FakePipelineRuntime([_aged(_committed(2), 0)], initial_state=initial_state)

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    assert result.final_policy_version == 2
    # A resumed run's first batch is a public prepare at age 0; the final
    # (only) update of the phase carries no lookahead.
    assert _event_names(runtime) == ["prepare", "prepare_awaited", "commit", "wait", "close"]
    assert runtime.lookahead_calls == []
    first_batch = runtime.received_sample_batches[0]
    assert tuple(sample.sample_id for sample in first_batch) == ("arith-0-3", "arith-0-4")

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest["initial_policy_version"] == 1
    assert manifest["initial_data_cursor"] == 3
    assert [record["index"] for record in manifest["step_results"]] == [3]
    assert manifest["step_results"][0]["policy_age"] == 0
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert runtime.close_calls == 1


def test_sync_manifest_records_never_carry_policy_age(tmp_path):
    config = _make_config(tmp_path)  # SyncConfig
    runtime = _FakeRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert len(manifest["step_results"]) == 2
    for record in manifest["step_results"]:
        assert "policy_age" not in record


def test_pipeline_age0_manifest_omits_policy_age_when_the_runtime_attaches_none(tmp_path):
    """The facade writes ``policy_age`` only when the StepResult carries one:
    a runtime that leaves it None (every pre-age-1 producer) keeps the
    manifest byte-identical."""
    config = _pipeline_config(tmp_path)
    runtime = _FakePipelineRuntime([_committed(1), _committed(2)])

    result, _ = _run_trainer(config, runtime)

    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert len(manifest["step_results"]) == 2
    for record in manifest["step_results"]:
        assert "policy_age" not in record


def test_sync_branch_never_touches_the_pipeline_bridges(tmp_path):
    """A SyncConfig recipe on a runtime WITHOUT the pipeline bridges runs the
    legacy loop unchanged — the pipeline branch is gated on the schedule type.
    """
    config = _make_config(tmp_path)  # SyncConfig
    runtime = _FakeRuntime([_committed(1), _committed(2)])
    assert not hasattr(runtime, "prepare_step")

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 2
    assert [event[0] for event in runtime.events] == ["run_step", "run_step", "close"]


def test_fixed_evaluation_pairs_versions(tmp_path):
    from titaninfra.rl.trainer import _evaluation_snapshot, _FixedEvaluator

    config = _make_config(tmp_path, evaluation=_evaluation(seed=7, sample_count=2))
    snapshot = _evaluation_snapshot(config)
    original = {s.sample_id: dict(s.metadata) for s in snapshot}

    class Runtime(_FakeRuntime):
        def run_rollout_test(self, samples, *, include_groups=False, request_seed=None):
            assert request_seed == 7 and include_groups
            assert all(s.metadata == original[s.sample_id] for s in samples)
            self.seed = request_seed
            return super().run_rollout_test(samples, include_groups=True)

    def evaluate(version, samples):
        runtime = Runtime([], rollout_test_results=[_empty_step(version)])
        runtime.ids = {}
        _FixedEvaluator(config, runtime, samples).run(version)
        return runtime.ids

    ids = evaluate(1, snapshot)
    assert len(set(ids.values())) == 4
    assert ids == evaluate(2, snapshot[::-1]) == evaluate(1, snapshot[::-1])


@pytest.mark.parametrize(
    ("logging", "steps_count", "saved", "force_last"),
    [
        ({}, 6, [4, 6], True),
        ({"save_weights": True}, 6, [4, 6], True),
        ({"save_weights": False}, 6, [], False),
        ({"checkpoint": {"save_last": False}}, 6, [4], False),
        ({"checkpoint": {"save_last": False}}, 4, [4], False),
        ({"checkpoint": {"enabled": False}}, 4, [], False),
    ],
)
def test_force_final_barrier(tmp_path, logging, steps_count, saved, force_last):
    flags = []

    class Runtime(_FakeRuntime):
        def run_step(self, samples, *, force_checkpoint=False, **kwargs):
            flags.append(force_checkpoint)
            return super().run_step(samples, **kwargs)

    config = _make_config(
        tmp_path, train=_train(tmp_path, steps=steps_count, log_interval=2, ckpt_interval=4, logging=logging),
    )
    steps = [
        dataclasses.replace(
            _committed(i), trained_version=i, published_version=i, checkpoint_saved=i in saved,
            phase_seconds={"train": 0.25},
        ) for i in range(1, steps_count + 1)
    ]
    result, _ = _run_trainer(config, Runtime(steps))
    assert flags == [False] * (steps_count - 1) + [force_last]
    manifest = json.loads((Path(result.run_dir) / "manifest.json").read_text())
    assert manifest["final_policy_version"] == manifest["trained_version"] == manifest["published_version"] == steps_count
    assert [s["checkpoint_saved"] for s in manifest["step_results"]] == [s.checkpoint_saved for s in steps]
    assert manifest["last_durable_checkpoint"] == (saved[-1] if saved else None)
    journal = (Path(result.run_dir) / "metrics.jsonl").read_text().splitlines()
    events = [row for row in map(json.loads, journal) if row.get("event") == "rl_step"]
    assert [row["trainer/step"] for row in events] == list(range(1, steps_count + 1))
    assert [row["trainer/step"] for row in events if row["checkpoint_saved"]] == saved
    assert all(row["phase_seconds"]["train"] == 0.25 for row in events)
    if not saved:
        assert result.ckpt_dir is None
        assert manifest["last_durable_checkpoint"] is None
        assert manifest["save_weights"] is False


@pytest.mark.parametrize("jsonl", [False, True])
@pytest.mark.parametrize("mode", ["full", "delta"])
def test_rollout_parquet_trainer(tmp_path, jsonl, mode):
    pq = pytest.importorskip("pyarrow.parquet")
    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path,
            logging=LoggingConfig(
                rl=RLDiagnosticsConfig(rollout_parquet=True, rollout_parquet_prompt_mode=mode, record_rollouts=jsonl),
            ),
        ),
    )
    runtime = _FakeRuntime([_committed(1), _committed(2)], record_rollouts=True)
    result, _ = _run_trainer(config, runtime)
    root = Path(result.run_dir)
    assert (root / "rollouts.jsonl").exists() == jsonl
    table = pq.read_table(root / "rollouts")
    assert ("prompt_delta_ids" in table.column_names) == (mode == "delta")
    assert table.num_rows == 8
    from titaninfra.rl.diagnostics.parquet import verified_rollout_parts

    assert len(verified_rollout_parts(root)) == 2
    assert sorted(table["step"].to_pylist()) == [1] * 4 + [2] * 4
    assert json.loads((root / "manifest.json").read_text())["rollout_parquet"] == dict(written=2, skipped=0, failed=0)


def test_rollout_parquet_overflow_and_resume(tmp_path, monkeypatch, caplog):
    from threading import Event

    from titaninfra.rl.diagnostics.parquet import RolloutParquetWriter

    pq = pytest.importorskip("pyarrow.parquet")
    from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn

    c = Completion(
        (3, 4), (-0.5, -0.75), "stop", 0, dict(role="assistant", content="A", weight=0.25), "r", stop_reason=4
    )
    t = Turn(c, (1, 2), message_mask_json='{"history_scope":"last_assistant"}', token_scales=(2.0, 1.0))
    r = Rollout("s", 0, RolloutStatus.COMPLETED, (t, t), RubricOutput(2.0))
    empty = Rollout("s", 0, RolloutStatus.ERROR_INFRA, ())
    groups = (RolloutGroup(group_id="g", sample_id="s", rollouts=(r, empty)),)
    entered, release = Event(), Event()
    original = pq.write_table

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        original(*args, **kwargs)

    monkeypatch.setattr(pq, "write_table", blocked)
    writer = RolloutParquetWriter(tmp_path, 1)
    try:
        writer.submit(1, groups)
        assert entered.wait(10)
        assert not list((tmp_path / "rollouts").glob("*.parquet"))
        writer.submit(2, groups)
        writer.submit(3, groups)
        assert writer.skipped == 1
    finally:
        release.set()
        writer.close()
    assert writer.written == 2 and "skipped" in caplog.text
    from titaninfra.rl.diagnostics.parquet import verified_rollout_parts

    assert json.loads(next(tmp_path.glob("rollout-delivery-*.json")).read_text())["skipped"] == [3]
    with pytest.raises(ValueError, match="incomplete"):
        verified_rollout_parts(tmp_path)
    writer = RolloutParquetWriter(tmp_path, 1)
    writer.submit(1, groups)
    writer.close()
    paths = list((tmp_path / "rollouts").glob("*.parquet"))
    assert len(paths) == 3
    rows = pq.read_table(paths[0]).to_pylist()
    assert [row["turn_index"] for row in rows] == [0, 1, None]
    assert rows[0]["token_scales"] == [2, 1] and rows[0]["behavior_logprobs"] == [-0.5, -0.75]
    assert rows[0]["provenance"] == c.provenance.value and json.loads(rows[0]["stop_reason"]) == 4
    assert json.loads(rows[0]["message"])["weight"] == 0.25


def test_rollout_parquet_failure(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")

    def broken(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(pq, "write_table", broken)
    config = _make_config(
        tmp_path,
        train=_train(tmp_path, logging=LoggingConfig(rl=RLDiagnosticsConfig(rollout_parquet=True))),
    )
    with pytest.raises(RuntimeError, match="denied"):
        _run_trainer(config, _FakeRuntime([_committed(1), _committed(2)], record_rollouts=True))
    root = _only_run_dir(tmp_path)
    assert json.loads((root / "manifest.json").read_text())["rollout_parquet"]["failed"] == 2
    assert not list((root / "rollouts").iterdir())


@pytest.mark.parametrize("broken", [True, False])
def test_rollout_parquet_training_progress_and_abort(tmp_path, monkeypatch, broken):
    from threading import Event

    pq = pytest.importorskip("pyarrow.parquet")
    entered, release = Event(), Event()
    original = pq.write_table

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(8)
        if broken:
            raise PermissionError("secondary failure")
        original(*args, **kwargs)

    monkeypatch.setattr(pq, "write_table", blocked)

    class Runtime(_FakeRuntime):
        def run_step(self, *args, **kwargs):
            if self.received_sample_batches:
                assert entered.wait(8)
                release.set()
                raise RuntimeError("training aborted")
            return super().run_step(*args, **kwargs)

    config = _make_config(
        tmp_path,
        train=_train(tmp_path, logging=LoggingConfig(rl=RLDiagnosticsConfig(rollout_parquet=True))),
    )
    with pytest.raises(RuntimeError, match="training aborted"):
        _run_trainer(config, Runtime([_committed(1)], record_rollouts=True))
    root = _only_run_dir(tmp_path)
    counts = json.loads((root / "manifest.json").read_text())["rollout_parquet"]
    assert counts == dict(written=int(not broken), skipped=0, failed=int(broken))
    assert len(list((root / "rollouts").glob("*.parquet"))) == int(not broken)
    from titaninfra.rl.diagnostics.parquet import verified_rollout_parts

    delivery = json.loads(next(root.glob("rollout-delivery-*.json")).read_text())
    assert delivery["aborted"] and delivery["failed"] == ([1] if broken else [])
    with pytest.raises(ValueError, match="incomplete"):
        verified_rollout_parts(root)


def test_rollout_parquet_config():
    assert RLDiagnosticsConfig().rollout_parquet_queue_size == 8
    assert not RLDiagnosticsConfig().needs_rollout_groups
    assert RLDiagnosticsConfig(rollout_parquet=True).needs_rollout_groups
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            RLDiagnosticsConfig(rollout_parquet_queue_size=bad)


def test_rollout_parquet_delivery(tmp_path):
    from titaninfra.rl.diagnostics import parquet as delivery
    from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus

    groups = (RolloutGroup("g", "s", (Rollout("s", 0, RolloutStatus.ERROR_INFRA, ()),)),)
    writer = delivery.RolloutParquetWriter(tmp_path, 8)
    writer.submit(9, groups)
    writer.submit(10, groups)
    writer.close()
    assert hasattr(delivery, "verified_rollout_parts")
    verify = delivery.verified_rollout_parts
    parts = verify(tmp_path, expected_steps=[9, 10])
    assert len(parts) == 2 and parts == verify(tmp_path)
    assert parts[0].name.startswith("part-000000000009-")
    with pytest.raises(ValueError):
        verify(tmp_path, expected_steps=[9, 10, 11])
    part = parts[0]
    original = part.read_bytes()
    part.unlink()
    with pytest.raises(ValueError):
        verify(tmp_path)
    part.write_bytes(original[:-4])
    with pytest.raises(ValueError):
        verify(tmp_path)
    part.write_bytes(original)
    index = next(tmp_path.glob("rollout-delivery-*.json"))
    raw = index.read_bytes()
    index.unlink()
    with pytest.raises(ValueError):
        verify(tmp_path)
    index.write_bytes(raw[:-5])
    with pytest.raises(ValueError):
        verify(tmp_path)
    index.write_bytes(raw)
    retry = delivery.RolloutParquetWriter(tmp_path, 8)
    retry.submit(9, groups)
    retry.close()
    assert len(list(part.parent.glob("*.parquet"))) == 3
    with pytest.raises(ValueError, match="duplicate"):
        verify(tmp_path)


@pytest.mark.parametrize("steps", [(), (8, 10), (9, 9)])
def test_rollout_parquet_incomplete(tmp_path, steps):
    from titaninfra.rl.diagnostics.parquet import RolloutParquetWriter, verified_rollout_parts
    from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus

    writer = RolloutParquetWriter(tmp_path, 8)
    groups = (RolloutGroup("g", "s", (Rollout("s", 0, RolloutStatus.ERROR_INFRA, ()),)),)
    for step in steps:
        writer.submit(step, groups)
    writer.close()
    with pytest.raises(ValueError):
        verified_rollout_parts(tmp_path)


def test_rollout_parquet_delta(tmp_path):
    from titaninfra.rl.diagnostics import parquet as delivery
    from titaninfra.rl.types import BridgeAction, Completion, Rollout, RolloutGroup, RolloutStatus, Turn

    pq = pytest.importorskip("pyarrow.parquet")
    assert RLDiagnosticsConfig(rollout_parquet_prompt_mode="delta").rollout_parquet_prompt_mode == "delta"
    c = Completion(
        (3, 4), (-0.5, -0.75), "stop", 0, dict(role="assistant", content="A", weight=0.25), "r", stop_reason=4
    )
    turns = (
        Turn(c, (1, 2)),
        Turn(c, (1, 2, 3, 4, 7), 4, BridgeAction.EXTEND),
        Turn(c, (1, 2, 3, 4, 7, 3, 4), 7, BridgeAction.EXTEND),
        Turn(c, (8,), 0, BridgeAction.FULL_RENDER),
    )
    r = Rollout("s", 0, RolloutStatus.COMPLETED, turns)
    g = RolloutGroup("g", "s", (r, r))
    for mode in ("full", "delta"):
        d = tmp_path / mode
        d.mkdir()
        writer = delivery.RolloutParquetWriter(d, 2, prompt_mode=mode)
        writer.submit(9, (g,))
        writer.close()
        rows = list(delivery.iter_rollout_records(d, expected_steps=[9]))
        assert [x["prompt_token_ids"] for x in rows] == [list(t.prompt_token_ids) for t in turns] * 2
        assert rows[2]["message"] == c.message and rows[2]["behavior_logprobs"] == [-0.5, -0.75]
    (path,) = delivery.verified_rollout_parts(d)
    raw = pq.read_table(path).to_pylist()
    assert [x["prompt_delta_ids"] for x in raw] == [None, [7], [], None] * 2
    assert [x["prompt_token_ids"] for x in raw] == [[1, 2], None, None, [8]] * 2
    for bad in (
        raw[1:],
        [raw[0], raw[2]],
        [raw[0], dict(raw[1], prompt_token_ids=[])],
        [raw[0], dict(raw[1], rollout_index=1)],
    ):
        with pytest.raises(ValueError):
            list(delivery._restore(bad))
    for ids, prefix in [((9, 2, 3, 4), 4), ((1, 2, 3, 4), 3)]:
        bad = dataclasses.replace(r, turns=(turns[0], Turn(c, ids, prefix, BridgeAction.EXTEND)))
        with pytest.raises(ValueError, match="prefix"):
            delivery._table(1, (dataclasses.replace(g, rollouts=(bad,)),), False, prompt_mode="delta")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        list(delivery.iter_rollout_records(d))


def test_global_pool_config_keeps_legacy_identity_and_limits_admission(tmp_path):
    assert "global_rollout_pool" not in _resources().model_dump()
    controls = dict(global_rollout_pool=True, generator_gpus=2, max_concurrent_rollouts=5)
    shared = _resources(**controls, max_concurrent_rollout_groups=7)
    config = _make_config(tmp_path, resources=shared, evaluation=_evaluation(sample_count=7))
    assert config.model_dump()["resources"]["global_rollout_pool"] is True
    assert config.algorithm.num_prompts_per_step == 2
    with pytest.raises(ValueError, match="exactly one"):
        _make_config(tmp_path, resources=_resources(**controls, rollout_workers=2))
    with pytest.raises(ValueError, match="max_num_seqs"):
        _make_config(tmp_path, resources=_resources(**controls), generator=_generator(max_num_seqs=2))
    with pytest.raises(ValueError, match="largest"):
        _make_config(tmp_path, resources=shared)
    with pytest.raises(ValueError, match="divisible"):
        _make_config(tmp_path, evaluation=_evaluation(sample_count=7))
    with pytest.raises(ValueError, match="rollout_test.sample_count"):
        _make_config(tmp_path, resources=_resources(**controls), rollout_test=RolloutTestConfig(sample_count=3, max_accuracy=0.99))


@pytest.mark.parametrize(
    ("global_pool", "initial", "steps", "interval", "empty_first", "commit_depths", "eval_versions"),
    [
        (True, 0, 2, 1, False, [1, 1], [1, 2]),
        (True, 0, 4, 2, True, [2, 2, 1, 2, 1], [2, 4]),
        (True, 1, 6, 3, False, [2, 1, 3, 2, 1], [3, 6]),
        (True, 0, 5, 4, False, [3, 3, 2, 1, 1], [4, 5]),
        (True, 0, 4, None, False, [3, 3, 2, 1], []),
        (False, 0, 4, 1, False, [3, 3, 2, 1], [1, 2, 3, 4]),
    ],
)
def test_async_window_respects_global_evaluation_boundaries(
    tmp_path, global_pool, initial, steps, interval, empty_first, commit_depths, eval_versions
):
    from collections import deque

    from titaninfra.config import AsyncConfig

    pending = deque()
    depths = []

    class Runtime(_FakeRuntime):
        @property
        def in_flight_count(self):
            return len(pending)

        def submit_step(self, samples):
            pending.append(samples)

        def commit_next(self, **options):
            depths.append(len(pending))
            return self.run_step(pending.popleft())

        def run_rollout_test(self, samples, *, include_groups, global_evaluation=False):
            assert global_evaluation is global_pool
            if global_evaluation:
                assert not pending
            return super().run_rollout_test(samples, include_groups=include_groups)

        def aclose(self):
            pass

    config = _make_config(
        tmp_path,
        train=_train(tmp_path, steps=steps),
        schedule=AsyncConfig(window_size=3, max_policy_age=2),
        resources=_resources(global_rollout_pool=global_pool),
        evaluation=_evaluation(sample_count=2, interval=interval, before_training=False) if interval else None,
    )
    state = {
        "policy_version": initial,
        "data_cursor": initial * _NUM_PROMPTS,
        "step_serial": initial,
        "totals": {"accepted": initial * _NUM_PROMPTS * _GROUP_SIZE, "excluded": 0, "pending": 0},
    }
    results = [_committed(version) for version in range(initial + 1, steps + 1)]
    if empty_first:
        results.insert(0, _empty_step(initial))
    runtime = Runtime(results, initial_state=state, rollout_test_results=[_empty_step(v) for v in eval_versions])
    result, _ = _run_trainer(config, runtime)

    assert not pending and depths == commit_depths
    assert result.steps == steps - initial and result.final_policy_version == steps
    assert len(runtime.rollout_test_batches) == len(eval_versions)
    assert [sample.sample_id for batch in runtime.received_sample_batches for sample in batch] == [
        f"arith-0-{i}" for i in range(initial * _NUM_PROMPTS, (initial + len(results)) * _NUM_PROMPTS)
    ]


@pytest.mark.parametrize("seed", [None, 7])
def test_global_evaluation_is_one_ordered_frozen_snapshot(tmp_path, seed):
    from titaninfra.rl.trainer import _evaluation_snapshot, _FixedEvaluator

    config = _make_config(
        tmp_path,
        evaluation=_evaluation(seed=seed, sample_count=7),
        resources=_resources(global_rollout_pool=True, max_concurrent_rollouts=3, max_concurrent_rollout_groups=4),
    )
    snapshot = _evaluation_snapshot(config)

    class Runtime(_FakeRuntime):
        def run_rollout_test(self, samples, *, include_groups, global_evaluation, request_seed=None):
            assert global_evaluation and include_groups and request_seed == seed
            if seed is not None:
                self.ids, self.seed = {}, seed
            return super().run_rollout_test(samples, include_groups=True)

    runtime = Runtime([], rollout_test_results=[dataclasses.replace(_empty_step(2), excluded=14)])
    evaluator = _FixedEvaluator(config, runtime, snapshot)
    evaluator.run(2)
    assert runtime.rollout_test_batches == [snapshot]
    assert evaluator.records[0]["sample_ids"] == [sample.sample_id for sample in snapshot]
    assert evaluator.records[0]["expected_rewards"] == 14
    assert "validation_slots" not in evaluator.records[0]
    if seed is not None:
        assert len(set(runtime.ids.values())) == 14


@pytest.mark.parametrize("geometry", [None, "tasks", "split_tasks"])
def test_seeded_replay_evaluation_keeps_compact_single_turn_evidence(tmp_path, geometry):
    from types import SimpleNamespace

    from titaninfra.rl.trainer import _evaluation_snapshot, _FixedEvaluator

    config = _make_config(tmp_path, evaluation=_evaluation(seed=7, sample_count=2))

    class Runtime(_FakeRuntime):
        def run_rollout_test(self, samples, *, include_groups, request_seed):
            assert request_seed == self.seed
            return super().run_rollout_test(samples, include_groups=include_groups)

    runtime = Runtime([], rollout_test_results=[_empty_step(0), _empty_step(1)])
    runtime.ids, runtime.seed = {}, 7
    evaluation = config.evaluation
    if geometry is not None:
        evaluation = evaluation.model_copy(update={"dataset": f"titaninfra.rl.datasets.geometry3k:{geometry}"})
    settings = SimpleNamespace(
        evaluation=evaluation,
        algorithm=SimpleNamespace(
            group_size=_GROUP_SIZE,
            num_prompts_per_step=_NUM_PROMPTS,
            expert_replay=SimpleNamespace(record_artifacts=geometry is None),
        ),
    )
    evaluator = _FixedEvaluator(settings, runtime, _evaluation_snapshot(config))
    evaluator.run(0)
    evaluator.run(1)
    for record in evaluator.records:
        slots = record["validation_slots"]
        assert len(slots) == 4
        assert [slot["request_id"] for slot in slots] == list(runtime.ids.values())
        assert all(slot["completion_version"] == record["policy_version"] for slot in slots)
        assert all(slot["generated_tokens"] == 3 and slot["finish_reason"] == "stop" for slot in slots)
        assert "response " not in json.dumps(slots)
    assert evaluator.records[1]["comparison"]["identical_token_sequences"]["count"] == 0
    assert all(
        set(item)
        == {
            "sample_id",
            "rollout_id",
            "request_id",
            "turn_index",
            "status",
            "finish_reason",
            "reward",
            "success",
            "reward_breakdown",
            "completion_token_ids",
        }
        for item in evaluator._baseline
    )


@pytest.mark.parametrize("fault", ["version", "completion", "infra", "timeout", "pending"])
def test_global_evaluation_rejects_partial_or_stale_slots(tmp_path, fault):
    from titaninfra.rl.trainer import _evaluation_snapshot, _FixedEvaluator

    config = _make_config(
        tmp_path,
        evaluation=_evaluation(sample_count=2),
        resources=_resources(global_rollout_pool=True, max_concurrent_rollouts=2, max_concurrent_rollout_groups=2),
    )

    class Runtime(_FakeRuntime):
        def run_rollout_test(self, samples, **kwargs):
            result = super().run_rollout_test(samples, include_groups=True)
            if fault == "pending":
                return dataclasses.replace(result, pending=1, excluded=3)
            first, second = result.rollout_groups
            slot, sibling = first.rollouts
            if fault == "version":
                slot = dataclasses.replace(slot, policy_version=1)
            elif fault == "completion":
                turn = slot.turns[0]
                wrong = dataclasses.replace(turn.completion, policy_version=1)
                slot = dataclasses.replace(slot, turns=(dataclasses.replace(turn, completion=wrong),))
            else:
                status = RolloutStatus.ERROR_INFRA if fault == "infra" else RolloutStatus.ERROR_TIMEOUT
                slot = dataclasses.replace(slot, status=status, turns=(), reward=None)
            bad = dataclasses.replace(first, rollouts=(slot, sibling))
            return dataclasses.replace(result, rollout_groups=(bad, second))

    runtime = Runtime([], rollout_test_results=[_empty_step(2)])
    evaluator = _FixedEvaluator(config, runtime, _evaluation_snapshot(config))
    with pytest.raises((ValueError, RuntimeError), match="global evaluation"):
        evaluator.run(2)
    assert evaluator.failed and not evaluator.evaluated_versions


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_rollout_test_all_truncated_keeps_evidence_without_an_accuracy(tmp_path, threshold):
    config = _truncation_config(tmp_path, max_truncation_rate=threshold)
    runtime = _FakeRuntime([], rollout_test_results=[_preflight_step(_MIXED_REWARDS, _summarize_with_truncation(4))])
    with pytest.raises(RuntimeError, match="unavailable"):
        _run_trainer(config, runtime)
    record = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())["rollout_test"]
    assert record["accuracy"] is record["mean_reward"] is None
    assert record["eligible_rollouts"] == 0
    assert record["num_rollouts"] == record["truncated_count"] == 4
    assert record["steps"][0]["rewards"] == {key: list(values) for key, values in _MIXED_REWARDS.items()}
    assert record["truncation_rate"] == 1.0 and not runtime.received_sample_batches


def test_rollout_test_skips_an_empty_batch_even_without_a_truncation_gate(tmp_path):
    config = _truncation_config(tmp_path, sample_count=4, max_truncation_rate=None)
    empty = _preflight_step({}, _summarize_with_truncation(4))
    mixed = _preflight_step(_MIXED_REWARDS, _summarize_with_truncation(1))
    runtime = _FakeRuntime([_committed(1), _committed(2)], rollout_test_results=[empty, mixed])
    result, _ = _run_trainer(config, runtime)
    record = json.loads(Path(result.manifest_path).read_text())["rollout_test"]
    assert record["accuracy"] == record["mean_reward"] == 2 / 3
    assert record["eligible_rollouts"] == 3
    assert record["steps"][0]["success"]["rate"] is None
    assert record["truncation_rate"] == 5 / 8


def test_evaluation_excludes_an_entire_partial_trajectory_and_keeps_empty_comparison(tmp_path):
    from titaninfra.rl.trainer import _evaluation_snapshot, _FixedEvaluator

    config = _make_config(tmp_path, evaluation=_evaluation(sample_count=2))

    class Runtime(_FakeRuntime):
        def _build_groups(self, samples, version, prefix):
            groups = super()._build_groups(samples, version, prefix)
            output = []
            for group in groups:
                slots = []
                for index, rollout in enumerate(group.rollouts):
                    last = rollout.turns[0]
                    early = dataclasses.replace(last, completion=dataclasses.replace(last.completion, finish_reason="length"))
                    slots.append(dataclasses.replace(rollout, turns=(early, last)) if index or version else rollout)
                output.append(dataclasses.replace(group, rollouts=tuple(slots)))
            return tuple(output)

    runtime = Runtime([], rollout_test_results=[_empty_step(0), _empty_step(1)],
                      reward_pattern=lambda sample, version, index: float(index))
    evaluator = _FixedEvaluator(config, runtime, _evaluation_snapshot(config))
    evaluator.run(0)
    evaluator.run(1)
    before, after = evaluator.records
    assert before["scored_rewards"] == before["eligible_rollouts"] == 2
    assert before["mean_reward"] == 0.0 and set(before["rewards"].values()) == {0.0}
    assert after["scored_rewards"] == after["eligible_rollouts"] == 0
    assert after["mean_reward"] is None and after["rewards"] == {}
    assert after["summary"]["truncated"] == {"count": 4, "ratio": 1.0}
    assert after["comparison"]["num_reward_samples"] == 0
    assert after["comparison"]["reward_mean"]["mean_delta"] is None


def test_empty_step_warning_mean_skips_a_truncated_group_and_preserves_zero():
    from titaninfra.rl.trainer import _zero_variance_reward_mean

    metrics = _summarize_with_truncation(2, (1.0, 1.0, 0.0, 0.0))
    result = _preflight_step({"a": (1.0, 1.0), "b": (0.0, 0.0)}, metrics)
    assert _zero_variance_reward_mean(result, expected_groups=2, expected_slots=4) == 0.0
    empty = dataclasses.replace(result, rollout_metrics=_summarize_with_truncation(4))
    assert _zero_variance_reward_mean(empty, expected_groups=2, expected_slots=4) is None
