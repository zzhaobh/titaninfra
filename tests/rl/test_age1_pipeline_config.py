"""Contract tests for bounded age-one config and the barrier-serial hook.

Expected production interface (age-one Task 1):

* ``PipelinedConfig.max_policy_age`` admits exactly the strict integers 0
  and 1 (``False``/``0.0``/``1.0``/strings/``None`` are configuration
  errors, never age spellings) and ``overlap`` admits ``"dcp_save"`` or
  ``"train"`` with the combination pinned on the schedule model: age 0
  pairs only with ``dcp_save`` (the P3a schedule, unchanged) and age 1 only
  with ``train`` (one lookahead rollout overlaps the current optimizer
  update).
* ``GRPOConfig``/``PPOConfig`` carry
  ``off_policy_correction: Literal["ppo_clip"] | None = None`` — an explicit
  recipe declaration of the already-used PPO ratio/clip, never a new loss.
  The root :class:`~titaninfra.config.RLConfig` requires the declaration
  for age 1 and keeps every P3a pipeline exclusion; age-0 recipes without
  the field keep validating unchanged.
* ``StepResult.policy_age`` is a trailing ``int | None = None`` field,
  validated as a strict nonnegative integer or None.
* ``SyncController._barrier_step_serial()`` returns the live in-memory
  serial by default; a pinned ``_committing_batch_serial`` (the pipeline's
  commit-in-flight state) wins, so a lookahead serial increment can never
  leak into the committing batch's durable sidecar.

These tests are fake-service only: no Monarch, no vLLM, no torch.
"""

import asyncio
import dataclasses
import json

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    ColocatedGPUConfig,
    DisjointGPUConfig,
    EvaluationConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    PipelinedConfig,
    PPOConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    RolloutTestConfig,
    StabilityConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.scheduling.controller import RunState, StepResult
from titaninfra.rl.scheduling.pipelined import PipelinedController
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Turn,
)

_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


def _model():
    return make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")


def _train(**overrides):
    kwargs = dict(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1)
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _algorithm(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _ppo_algorithm(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _environment(**overrides):
    kwargs = dict(
        dataset=_DATASET_PATH,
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


def _make_config(**overrides):
    kwargs = dict(
        model=_model(),
        train=_train(),
        algorithm=_algorithm(),
        environment=_environment(),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=_rollout(),
        resources=_resources(),
        generator=_generator(),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=PipelinedConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)


def make_pipeline_config(*, max_policy_age, overlap, algorithm=None, **overrides):
    """Root recipe carrying the requested pipeline schedule.

    Age-1 recipes default to the required ``ppo_clip`` declaration so the
    schedule combination itself is what a rejection proves.
    """
    if algorithm is None:
        algorithm = _algorithm(
            off_policy_correction="ppo_clip" if max_policy_age == 1 else None
        )
    return _make_config(
        schedule=PipelinedConfig(max_policy_age=max_policy_age, overlap=overlap),
        algorithm=algorithm,
        **overrides,
    )


# ---------------------------------------------------------------------------
# Age/overlap schedule combinations
# ---------------------------------------------------------------------------


def test_age_one_requires_explicit_train_overlap_and_ppo_clip():
    schedule = PipelinedConfig(max_policy_age=1, overlap="train")
    assert schedule.max_policy_age == 1
    assert schedule.overlap == "train"
    for age, overlap in ((0, "train"), (1, "dcp_save"), (2, "train")):
        with pytest.raises((ValidationError, ValueError)):
            make_pipeline_config(max_policy_age=age, overlap=overlap)


def test_age_one_root_recipe_validates_with_the_ppo_clip_declaration():
    config = make_pipeline_config(max_policy_age=1, overlap="train")
    assert isinstance(config.schedule, PipelinedConfig)
    assert config.schedule.max_policy_age == 1
    assert config.schedule.overlap == "train"
    assert config.algorithm.off_policy_correction == "ppo_clip"


def test_age_one_without_ppo_clip_is_rejected_at_the_root():
    for algorithm in (_algorithm(), _ppo_algorithm()):
        with pytest.raises(ValidationError, match="off_policy_correction"):
            _make_config(
                schedule=PipelinedConfig(max_policy_age=1, overlap="train"),
                algorithm=algorithm,
            )


def test_age_one_accepts_the_ppo_arm_with_the_ppo_clip_declaration():
    config = _make_config(
        schedule=PipelinedConfig(max_policy_age=1, overlap="train"),
        algorithm=_ppo_algorithm(off_policy_correction="ppo_clip"),
    )
    assert type(config.algorithm) is PPOConfig
    assert config.algorithm.off_policy_correction == "ppo_clip"


def test_max_policy_age_is_a_strict_integer_zero_or_one():
    assert PipelinedConfig(max_policy_age=0).max_policy_age == 0
    assert PipelinedConfig(max_policy_age=1, overlap="train").max_policy_age == 1
    # pydantic's lax Literal coercions (False == 0, 1.0 == 1, ...) never turn
    # a boolean, float, string or None into an age: all are loud config errors.
    for value in (-1, 2, True, False, 0.0, 1.0, "0", "1", None):
        with pytest.raises(ValidationError):
            PipelinedConfig(max_policy_age=value)


def test_age_and_overlap_are_pinned_pairs():
    assert PipelinedConfig().overlap == "dcp_save"
    with pytest.raises(ValidationError):
        PipelinedConfig(max_policy_age=0, overlap="train")
    with pytest.raises(ValidationError):
        PipelinedConfig(max_policy_age=1, overlap="dcp_save")
    with pytest.raises(ValidationError):
        PipelinedConfig(overlap="train")  # default age 0 admits dcp_save only
    with pytest.raises(ValidationError):
        PipelinedConfig(max_policy_age=1)  # default dcp_save admits age 0 only
    with pytest.raises(ValidationError):
        PipelinedConfig(overlap="async_weights")


def test_age_one_keeps_the_p3a_pipeline_exclusions():
    with pytest.raises(ValidationError, match="disjoint|DisjointGPUConfig"):
        make_pipeline_config(
            max_policy_age=1,
            overlap="train",
            resources=ColocatedGPUConfig(gpus=2),
        )
    replay = make_pipeline_config(
        max_policy_age=1,
        overlap="train",
        algorithm=_algorithm(
            off_policy_correction="ppo_clip",
            expert_replay=ExpertReplayConfig(enabled=True),
        ),
        generator=_generator(enable_prefix_caching=True),
    )
    assert replay.algorithm.expert_replay.enabled
    config = make_pipeline_config(
        max_policy_age=1,
        overlap="train",
        rollout_test=RolloutTestConfig(sample_count=2),
    )
    assert config.rollout_test is not None
    with pytest.raises(ValidationError, match="age-1 pipelined"):
        make_pipeline_config(
            max_policy_age=1,
            overlap="train",
            algorithm=_algorithm(off_policy_correction="ppo_clip"),
            evaluation=EvaluationConfig(dataset=_DATASET_PATH, sample_count=2),
        )


# ---------------------------------------------------------------------------
# off_policy_correction on both algorithm arms
# ---------------------------------------------------------------------------


def test_off_policy_correction_defaults_to_none_on_both_arms():
    assert _algorithm().off_policy_correction is None
    assert _ppo_algorithm().off_policy_correction is None


def test_off_policy_correction_accepts_only_ppo_clip_or_none():
    for build in (_algorithm, _ppo_algorithm):
        declared = build(off_policy_correction="ppo_clip")
        assert declared.off_policy_correction == "ppo_clip"
        for bad in ("importance_sampling", "rs", "", True, 0):
            with pytest.raises(ValidationError):
                build(off_policy_correction=bad)
        assert build(off_policy_correction=None).off_policy_correction is None


def test_off_policy_correction_round_trips_through_dump_and_validate():
    for build, cls in ((_algorithm, GRPOConfig), (_ppo_algorithm, PPOConfig)):
        declared = build(off_policy_correction="ppo_clip")
        dumped = declared.model_dump()
        assert dumped["off_policy_correction"] == "ppo_clip"
        assert json.loads(json.dumps(dumped)) == dumped
        assert cls.model_validate(dumped) == declared
        default_dump = build().model_dump()
        assert default_dump["off_policy_correction"] is None
        assert cls.model_validate(default_dump) == build()


def test_age_zero_recipe_keeps_the_legacy_schedule_dump():
    config = _make_config()
    assert config.schedule.max_policy_age == 0
    assert config.schedule.overlap == "dcp_save"
    assert config.algorithm.off_policy_correction is None
    assert config.model_dump()["schedule"] == {
        "mode": "pipelined",
        "max_policy_age": 0,
        "overlap": "dcp_save",
        "max_consecutive_empty_steps": 8,
        "zero_variance_warning_threshold": 4,
    }


def test_legacy_algorithm_dumps_without_the_field_still_validate():
    # A resolved dump written before the field existed carries no
    # off_policy_correction key; it must keep validating to the identical
    # age-0 recipe (the absent declaration defaults to None).
    for algorithm in (_algorithm(), _ppo_algorithm()):
        config = _make_config(algorithm=algorithm)
        legacy = config.model_dump()
        del legacy["algorithm"]["off_policy_correction"]
        restored = RLConfig.model_validate(legacy)
        assert restored == config
        assert restored.algorithm.off_policy_correction is None


def test_age_one_recipe_round_trips_through_the_root():
    config = make_pipeline_config(max_policy_age=1, overlap="train")
    restored = RLConfig.model_validate(config.model_dump())
    assert restored == config
    assert isinstance(restored.schedule, PipelinedConfig)
    assert restored.algorithm.off_policy_correction == "ppo_clip"


def test_age_one_surface_is_exported_by_the_config_package():
    import titaninfra.config as public_config
    from titaninfra.config import rl as rl_config

    assert {"PipelinedConfig", "GRPOConfig", "PPOConfig"} <= set(public_config.__all__)
    assert public_config.PipelinedConfig is rl_config.PipelinedConfig
    assert public_config.GRPOConfig is rl_config.GRPOConfig
    assert public_config.PPOConfig is rl_config.PPOConfig
    schedule = public_config.PipelinedConfig(max_policy_age=1, overlap="train")
    assert schedule.max_policy_age == 1
    assert public_config.GRPOConfig(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        off_policy_correction="ppo_clip",
    ).off_policy_correction == "ppo_clip"


# ---------------------------------------------------------------------------
# StepResult.policy_age
# ---------------------------------------------------------------------------


def _step_result_kwargs(**overrides):
    kwargs = dict(
        state=RunState.COMMITTED,
        committed_version=1,
        accepted=4,
        excluded=0,
        pending=0,
        optimizer_updated=True,
    )
    kwargs.update(overrides)
    return kwargs


def test_step_result_policy_age_defaults_to_none_and_validates_strictly():
    assert StepResult(**_step_result_kwargs()).policy_age is None
    assert StepResult(**_step_result_kwargs(), policy_age=0).policy_age == 0
    assert StepResult(**_step_result_kwargs(), policy_age=1).policy_age == 1
    for bad in (True, False, 1.0, "1"):
        with pytest.raises(TypeError):
            StepResult(**_step_result_kwargs(), policy_age=bad)
    with pytest.raises(ValueError):
        StepResult(**_step_result_kwargs(), policy_age=-1)


def test_step_result_policy_age_is_the_trailing_field():
    names = [field.name for field in dataclasses.fields(StepResult)]
    assert names[-1] == "policy_age"
    # Legacy positional construction stays valid and defaults to None.
    legacy = StepResult(RunState.COMMITTED, 1, 4, 0, 0, True)
    assert legacy.policy_age is None
    replaced = dataclasses.replace(legacy, policy_age=1)
    assert replaced.policy_age == 1
    assert legacy.policy_age is None


# ---------------------------------------------------------------------------
# Barrier-serial hook
# ---------------------------------------------------------------------------


def _completion(request_id: str, policy_version: int) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
    )


def _group(sample_id, group_id, rewards, policy_version) -> RolloutGroup:
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample_id,
        rollouts=tuple(
            Rollout(
                sample_id=sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(Turn(completion=_completion(f"{group_id}-{index}", policy_version)),),
                reward=RubricOutput(reward=reward),
            )
            for index, reward in enumerate(rewards)
        ),
    )


class _FakeRolloutService:
    def __init__(self, events, rewards_by_sample):
        self._events = events
        self._rewards = rewards_by_sample

    async def run_group(self, sample, group_id, group_size, policy_version):
        self._events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
        return _group(sample.sample_id, group_id, self._rewards[sample.sample_id], policy_version)


class _FakeTrainerService:
    def __init__(self, events):
        self._events = events
        self.saved_states = []

    async def train(self, groups, expected_version):
        self._events.append(("train", tuple(group.group_id for group in groups), expected_version))
        return expected_version + 1

    async def publish_weights(self, version):
        self._events.append(("publish", version))
        return f"receipt-v{version}"

    async def save_checkpoint(self, state, *, optimizer_updated=True):
        self._events.append(("save_checkpoint", state, optimizer_updated))
        self.saved_states.append(state)


class _FakeGeneratorService:
    def __init__(self, events):
        self._events = events

    async def pause(self, mode="wait", clear_cache=True):
        self._events.append(("pause", mode, clear_cache))

    async def verify_and_resume(self, version, receipt):
        self._events.append(("verify", version, receipt))

    async def probe(self, version):
        self._events.append(("probe", version))
        return _completion(f"rl-probe-v{version}-1", version)


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


def make_pipelined_controller(*, max_policy_age=0):
    """A pipelined controller whose algorithm declares the age-1 correction."""
    events = []
    return PipelinedController(
        rollout_service=_FakeRolloutService(events, {"s1": (1.0, 0.0)}),
        trainer_service=_FakeTrainerService(events),
        generator_service=_FakeGeneratorService(events),
        algorithm=_algorithm(
            off_policy_correction="ppo_clip" if max_policy_age == 1 else None
        ),
    )


def test_barrier_serial_uses_committing_batch_not_lookahead_serial():
    controller = make_pipelined_controller(max_policy_age=1)
    controller._committing_batch_serial = 7
    assert controller._barrier_step_serial() == 7


def test_barrier_serial_defaults_to_the_live_serial():
    controller = make_pipelined_controller()
    assert controller._committing_batch_serial is None
    assert controller._barrier_step_serial() == 0
    controller._step_serial = 3
    assert controller._barrier_step_serial() == 3


def test_pipelined_save_barrier_stamps_the_committing_serial():
    """The deferred DCP sidecar carries the committing batch's serial even
    when a lookahead rollout already advanced the live in-memory serial."""
    events = []
    trainer = _FakeTrainerService(events)
    controller = PipelinedController(
        rollout_service=_FakeRolloutService(events, {"s1": (1.0, 0.0)}),
        trainer_service=trainer,
        generator_service=_FakeGeneratorService(events),
        algorithm=_algorithm(off_policy_correction="ppo_clip"),
    )
    controller._committing_batch_serial = 1
    controller._step_serial = 2  # the lookahead prepare's increment

    async def drive():
        await controller._save_barrier(
            version=1,
            data_cursor=2,
            totals={"accepted": 4, "excluded": 0, "pending": 0},
            optimizer_updated=True,
        )
        pending = controller._pending_save
        assert pending is not None
        await pending.task

    _run(drive())

    (state,) = trainer.saved_states
    assert state["step_serial"] == 1
    assert state["policy_version"] == 1
