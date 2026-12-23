"""Contract tests for the on-policy pipeline config and barrier snapshot (Task 1).

Expected production interface:

* ``titaninfra.rl.config.ScheduleMode.PIPELINED`` (``"pipelined"``) names the
  on-policy pipeline schedule. It is selected by config *type*, never by a
  truthy string: ``PipelinedConfig`` carries it as a pinned ``Literal`` and a
  ``SyncConfig(mode=PIPELINED)`` is rejected loudly by the root
  :class:`~titaninfra.rl.config.RLConfig` validator.
* ``PipelinedConfig`` is frozen and extra-forbid with exactly the on-policy
  surface: ``max_policy_age`` (a strict integer 0 or 1 — ``False``/``0.0``/
  ``"0"``/``None`` are rejected) paired with ``overlap`` by the model's own
  validator (age 0 ↔ ``"dcp_save"``: the checkpoint save overlaps the next
  rollout; age 1 ↔ ``"train"``: exactly one lookahead rollout overlaps the
  current train and the root config additionally requires the algorithm
  arm's ``off_policy_correction="ppo_clip"`` declaration) and the
  same empty-step/zero-variance budgets as :class:`SyncConfig` so the facade
  budget reads stay schedule-agnostic.
* ``RLConfig.schedule`` is the ``SyncConfig | PipelinedConfig`` union. The
  root validator keeps every existing sampling/loss/checkpoint invariant and
  additionally rejects, for the pipelined schedule only: age-one colocated
  generators and age-one periodic evaluation.
* ``SyncController._save_barrier`` keeps building the complete committed
  state synchronously; the awaited trainer RPC lives in
  ``SyncController._persist_barrier(state, *, optimizer_updated)`` and the
  sync path awaits it inline. A subclass that defers ``_persist_barrier``
  (the Task 2 pipeline overlap) must still persist the commit-time snapshot:
  the state's ``step_serial``/``policy_version``/``data_cursor``/``totals``
  are the values captured at commit, even when the next step's rollout has
  already advanced the controller's in-memory serial before the deferred RPC
  runs.

These tests are fake-service only: no Monarch, no vLLM, no torch.
"""

import asyncio

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.rl import (
    EvaluationConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    MonarchConfig,
    RLConfig,
    RolloutConfig,
    RolloutTestConfig,
    ScheduleMode,
    StabilityConfig,
    SyncConfig,
    VLLMConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.config import CriticConfig, PipelinedConfig, PPOConfig
from titaninfra.rl.scheduling.controller import RunState, SyncController
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Sample,
    Turn,
)

_DATASET_PATH = "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


def _model():
    return make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")


def _train(**overrides):
    kwargs = dict(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1, data_backend="torchtitan")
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
    return MonarchConfig(**kwargs)


def _generator(**overrides):
    kwargs = dict(
        base_url="http://127.0.0.1:18090",
        stop_token_ids=(163586,),
        policy_version=0,
        expected_weight_version="default",
        seed=42,
    )
    kwargs.update(overrides)
    return VLLMConfig(**kwargs)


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


# ---------------------------------------------------------------------------
# PipelinedConfig surface
# ---------------------------------------------------------------------------


def test_pipelined_config_pins_the_age_overlap_pairing():
    config = PipelinedConfig(max_policy_age=0, overlap="dcp_save")
    assert config.mode.value == "pipelined"
    age1 = PipelinedConfig(max_policy_age=1, overlap="train")
    assert age1.max_policy_age == 1
    assert age1.overlap == "train"
    # Cross pairings fail: age 0 never overlaps the train, age 1 never
    # settles for the save-only overlap.
    with pytest.raises(ValidationError):
        PipelinedConfig(max_policy_age=1, overlap="dcp_save")
    with pytest.raises(ValidationError):
        PipelinedConfig(max_policy_age=0, overlap="train")


def test_pipelined_config_defaults_and_budgets_match_the_sync_budgets():
    config = PipelinedConfig()
    assert config.mode is ScheduleMode.PIPELINED
    assert config.max_policy_age == 0
    assert config.overlap == "dcp_save"
    # The facade reads both budgets schedule-agnostically; the pipelined
    # schedule keeps the exact SyncConfig defaults and bounds.
    assert config.max_consecutive_empty_steps == SyncConfig().max_consecutive_empty_steps
    assert config.zero_variance_warning_threshold == SyncConfig().zero_variance_warning_threshold
    assert PipelinedConfig(max_consecutive_empty_steps=3).max_consecutive_empty_steps == 3
    assert PipelinedConfig(zero_variance_warning_threshold=2).zero_variance_warning_threshold == 2


def test_pipelined_config_mode_is_a_pinned_literal():
    assert PipelinedConfig(mode="pipelined").mode is ScheduleMode.PIPELINED
    with pytest.raises(ValidationError):
        PipelinedConfig(mode="static_disjoint")
    with pytest.raises(ValidationError):
        PipelinedConfig(mode="colocated_sleep")


def test_pipelined_config_is_frozen_and_forbids_extras():
    config = PipelinedConfig()
    with pytest.raises(ValidationError):
        config.overlap = "train"
    with pytest.raises(ValidationError):
        PipelinedConfig(unknown=True)


def test_pipelined_config_budgets_are_strict_positive_integers():
    for value in (0, -1, True, 2.0, "3"):
        with pytest.raises(ValidationError):
            PipelinedConfig(max_consecutive_empty_steps=value)
        with pytest.raises(ValidationError):
            PipelinedConfig(zero_variance_warning_threshold=value)


def test_pipelined_config_policy_age_is_a_strict_integer_zero_or_one():
    assert PipelinedConfig().max_policy_age == 0
    assert PipelinedConfig(max_policy_age=0).max_policy_age == 0
    assert PipelinedConfig(max_policy_age=1, overlap="train").max_policy_age == 1
    # pydantic's lax Literal coerces False/0.0/True/1.0 (False == 0,
    # True == 1) — empirically accepted on pydantic 2.14.3 — while
    # "0"/None/out-of-range integers were already rejected. The pin admits
    # exactly the integers 0 and 1: booleans, floats, strings, None and
    # out-of-range integers are configuration errors, never age spellings.
    for value in (-1, 2, True, False, 0.0, 1.0, "0", "1", None):
        with pytest.raises(ValidationError):
            PipelinedConfig(max_policy_age=value)
    # A bare age 1 keeps the default dcp_save overlap and fails the
    # age/overlap pairing validator: 1 is a valid age, never with the
    # save-only overlap.
    with pytest.raises(ValidationError):
        PipelinedConfig(max_policy_age=1)


# ---------------------------------------------------------------------------
# Schedule union and root validation
# ---------------------------------------------------------------------------


def test_schedule_mode_pipelined_is_a_named_schedule_value():
    assert ScheduleMode.PIPELINED.value == "pipelined"
    assert ScheduleMode("pipelined") is ScheduleMode.PIPELINED


def test_pipelined_schedule_union_round_trip_preserves_the_config_type():
    pipelined = _make_config(schedule=PipelinedConfig(max_consecutive_empty_steps=3))
    assert isinstance(pipelined.schedule, PipelinedConfig)
    dumped = pipelined.model_dump()
    assert dumped["schedule"]["mode"] == "pipelined"
    restored = RLConfig.model_validate(dumped)
    assert isinstance(restored.schedule, PipelinedConfig)
    assert restored.schedule == pipelined.schedule

    sync = _make_config(schedule=SyncConfig(max_consecutive_empty_steps=2))
    assert isinstance(sync.schedule, SyncConfig)
    restored_sync = RLConfig.model_validate(sync.model_dump())
    assert isinstance(restored_sync.schedule, SyncConfig)
    assert restored_sync.schedule == sync.schedule


def test_pipelined_schedule_union_validates_plain_dicts_by_shape():
    pipelined = _make_config(schedule=PipelinedConfig().model_dump())
    assert isinstance(pipelined.schedule, PipelinedConfig)
    sync = _make_config(schedule=SyncConfig().model_dump())
    assert isinstance(sync.schedule, SyncConfig)


def test_sync_config_with_pipelined_mode_is_rejected_at_the_root():
    # The pipelined schedule is selected by config type; a SyncConfig carrying
    # the pipelined mode must never fall through to the sync controller.
    with pytest.raises(ValidationError, match="PipelinedConfig"):
        _make_config(schedule=SyncConfig(mode=ScheduleMode.PIPELINED))


def _colocated(**overrides):
    kwargs = dict(
        resources=_resources(generator_gpus=2, colocate_generators=True),
        generator=_generator(enable_sleep_mode=True, sleep_level=1),
    )
    kwargs.update(overrides)
    return _make_config(**kwargs)


def test_colocated_pipeline_resolves_sleep_phases():
    config = _colocated(schedule=PipelinedConfig(mode="pipelined", max_policy_age=0, overlap="dcp_save"))
    assert config.schedule.mode is ScheduleMode.PIPELINED
    assert config.physical_schedule is ScheduleMode.COLOCATED_SLEEP
    assert _make_config().physical_schedule is ScheduleMode.STATIC_DISJOINT


def test_colocated_pipeline_requires_level_one_sleep_and_device_coverage():
    with pytest.raises(ValidationError, match="enable_sleep_mode"):
        _colocated(generator=_generator(enable_sleep_mode=False))
    with pytest.raises(ValidationError, match="sleep_level=1"):
        _colocated(generator=_generator(enable_sleep_mode=True, sleep_level=2))
    with pytest.raises(ValidationError, match="generator_gpus >= trainer_gpus"):
        _colocated(resources=_resources(colocate_generators=True))


def test_colocated_pipeline_rejects_train_overlap():
    with pytest.raises(ValidationError, match="colocate_generators"):
        _colocated(
            schedule=PipelinedConfig(max_policy_age=1, overlap="train"),
            algorithm=_algorithm(off_policy_correction="ppo_clip"),
        )


def test_colocated_pipeline_rejects_critic():
    algorithm = PPOConfig(
        group_size=2, num_prompts_per_step=2, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6, loss_reduction="token_mean",
        advantage_estimator="gae",
        critic=CriticConfig(gae_gamma=1.0, gae_lambda=0.95, value_coef=0.5),
    )
    with pytest.raises(ValidationError, match="algorithm.critic"):
        _colocated(algorithm=algorithm)


def test_pipelined_moe_recipe_enables_expert_replay_by_default():
    config = _make_config()
    assert config.algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True


def test_pipelined_schedule_accepts_r3_expert_replay():
    config = _make_config(
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=_generator(enable_prefix_caching=True),
    )
    assert config.schedule.max_policy_age == 0
    assert config.algorithm.expert_replay.enabled


def test_age_one_pipelined_schedule_rejects_evaluation():
    with pytest.raises(ValidationError, match="age-1 pipelined"):
        _make_config(
            schedule=PipelinedConfig(max_policy_age=1, overlap="train"),
            algorithm=_algorithm(off_policy_correction="ppo_clip"),
            evaluation=EvaluationConfig(
                dataset=_DATASET_PATH,
                sample_count=2,
                interval=1,
                before_training=True,
                bootstrap_samples=100,
            ),
        )


def test_age_zero_pipelined_schedule_allows_evaluation():
    config = _make_config(
        schedule=PipelinedConfig(max_policy_age=0, overlap="dcp_save"),
        evaluation=EvaluationConfig(
            dataset=_DATASET_PATH,
            sample_count=2,
            interval=1,
            before_training=True,
            bootstrap_samples=100,
        ),
    )
    assert config.evaluation is not None


def test_pipelined_schedule_allows_rollout_test_preflight():
    config = _make_config(rollout_test=RolloutTestConfig(sample_count=2))
    assert config.rollout_test is not None


def test_pipelined_schedule_rejects_engine_async_checkpoint():
    with pytest.raises(ValidationError, match="async_checkpoint"):
        _make_config(train=_train(async_checkpoint="async"))


def test_pipelined_schedule_allows_non_unit_checkpoint_interval():
    config = _make_config(train=_train(ckpt_interval=2))
    assert config.train.ckpt_interval == 2


def test_pipelined_schedule_keeps_controlled_sampling_and_loss_invariants():
    # A below-unit temperature is accepted; the masked nucleus is not.
    config = _make_config(
        rollout=_rollout(temperature=0.7),
        generator=_generator(temperature=0.7),
    )
    assert config.rollout.temperature == 0.7
    with pytest.raises(ValidationError, match="unmasked sampling"):
        _make_config(rollout=_rollout(top_p=0.9))
    with pytest.raises(ValidationError, match="kl_coef"):
        _make_config(algorithm=_algorithm(kl_coef=0.1))
    with pytest.raises(ValidationError, match="loss_reduction"):
        _make_config(algorithm=_algorithm(loss_reduction="sequence_mean"))


# ---------------------------------------------------------------------------
# Atomic barrier snapshot behind the persistence hook
# ---------------------------------------------------------------------------

_GROUP_SIZE = 2
_NUM_PROMPTS = 2
_SAMPLES = (
    Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"}),
    Sample(sample_id="s2", messages=({"role": "user", "content": "2+2?"},), metadata={"answer": "4"}),
)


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


class _DeferringPersistController(SyncController):
    """Controller whose barrier persistence RPC is deferred, never rebuilt.

    The override captures the exact ``state`` mapping the base
    ``_save_barrier`` constructed; ``flush_deferred`` later performs the real
    trainer calls in order. This is the Task 2 overlap shape: the checkpoint
    save of step N runs while step N+1 already rolls out.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deferred = []

    async def _persist_barrier(self, state, *, optimizer_updated, force=False):
        self.deferred.append((state, optimizer_updated))

    async def flush_deferred(self):
        while self.deferred:
            state, optimizer_updated = self.deferred.pop(0)
            await self._trainer_service.save_checkpoint(state, optimizer_updated=optimizer_updated)


class _FlushDuringNextRolloutService:
    """Rollout seam flushing deferred barriers inside the next step's rollout.

    The flush runs on the first rollout call of the step committed at version
    1 — a call whose group id was allocated after the controller's in-memory
    serial had already advanced — so a late ``self`` read inside the deferred
    persistence would observe the *next* serial.
    """

    def __init__(self, events, rewards_by_sample):
        self._inner = _FakeRolloutService(events, rewards_by_sample)
        self.controller = None
        self.flushed_during = []

    async def run_group(self, sample, group_id, group_size, policy_version):
        if policy_version == 1 and self.controller is not None and self.controller.deferred:
            self.flushed_during.append(group_id)
            await self.controller.flush_deferred()
        return await self._inner.run_group(sample, group_id, group_size, policy_version)


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


def _deferred_controller():
    events = []
    rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0)}
    rollout = _FlushDuringNextRolloutService(events, rewards)
    controller = _DeferringPersistController(
        rollout_service=rollout,
        trainer_service=_FakeTrainerService(events),
        generator_service=_FakeGeneratorService(events),
        algorithm=GRPOConfig(
            group_size=_GROUP_SIZE,
            num_prompts_per_step=_NUM_PROMPTS,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
        ),
    )
    rollout.controller = controller
    return rollout, controller


def test_barrier_snapshot_stays_commit_time_when_persistence_is_deferred():
    rollout, controller = _deferred_controller()

    first = _run(controller.run_step(_SAMPLES))
    assert first.state is RunState.COMMITTED
    assert first.committed_version == 1
    # The barrier RPC was deferred: nothing persisted yet, but the commit-time
    # snapshot is already fixed and complete.
    assert controller._trainer_service.saved_states == []
    assert len(controller.deferred) == 1
    state1, optimizer_updated1 = controller.deferred[0]
    assert optimizer_updated1 is True
    assert state1["step_serial"] == 1
    assert state1["policy_version"] == 1
    assert state1["data_cursor"] == 2
    assert state1["totals"] == {"accepted": 4, "excluded": 0, "pending": 0}

    second = _run(controller.run_step(_SAMPLES))
    assert second.state is RunState.COMMITTED

    # Step 2's rollout flushed step 1's barrier from inside the "g2-0" call —
    # a group id allocated only after the in-memory serial advanced to 2 — yet
    # the persisted snapshot still carries the commit-time serial 1. A
    # persistence hook that re-read controller state would have saved 2.
    assert rollout.flushed_during == ["g2-0"]
    assert [state["step_serial"] for state in controller._trainer_service.saved_states] == [1]
    assert controller._trainer_service.saved_states[0]["policy_version"] == 1
    # Step 2's own barrier was deferred in turn, with its own commit-time serial.
    assert len(controller.deferred) == 1
    state2, _ = controller.deferred[0]
    assert state2["step_serial"] == 2
    assert state2["policy_version"] == 2
    assert state2["data_cursor"] == 4

    _run(controller.flush_deferred())
    assert [state["step_serial"] for state in controller._trainer_service.saved_states] == [1, 2]


class _RecordingPersistController(SyncController):
    """Records every persistence-hook call, then persists inline."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.persist_calls = []

    async def _persist_barrier(self, state, *, optimizer_updated, force=False):
        self.persist_calls.append((state, optimizer_updated))
        await super()._persist_barrier(
            state, optimizer_updated=optimizer_updated, force=force
        )


def test_sync_barrier_snapshot_persists_inline_through_the_persist_hook():
    events = []
    rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0)}
    trainer = _FakeTrainerService(events)
    controller = _RecordingPersistController(
        rollout_service=_FakeRolloutService(events, rewards),
        trainer_service=trainer,
        generator_service=_FakeGeneratorService(events),
        algorithm=GRPOConfig(
            group_size=_GROUP_SIZE,
            num_prompts_per_step=_NUM_PROMPTS,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
        ),
    )

    first = _run(controller.run_step(_SAMPLES))
    second = _run(controller.run_step(_SAMPLES))

    assert first.state is RunState.COMMITTED
    assert second.state is RunState.COMMITTED
    # The sync path awaits the hook inline once per barrier, and the state the
    # trainer receives is the very mapping the hook captured — never rebuilt.
    assert len(controller.persist_calls) == 2
    assert [updated for _, updated in controller.persist_calls] == [True, True]
    assert len(trainer.saved_states) == 2
    for (hook_state, _), saved_state in zip(
        controller.persist_calls, trainer.saved_states, strict=True
    ):
        assert hook_state is saved_state
    assert [state["step_serial"] for state in trainer.saved_states] == [1, 2]
    assert [state["policy_version"] for state in trainer.saved_states] == [1, 2]
    # The trainer seam keeps the real save_checkpoint signature: the whole
    # state mapping plus the keyword-only optimizer_updated flag.
    save_events = [event for event in events if event[0] == "save_checkpoint"]
    assert [event[2] for event in save_events] == [True, True]
