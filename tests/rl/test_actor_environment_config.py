"""Contracts for CPU actors and GPU vector environment recipes.

``ActorEnvironmentConfig`` is the only environment arm that moves message
sessions onto independently scheduled CPU actors. ``workers`` is a required
strict positive integer so the arms stay disjoint under dict validation: an
inline dump never carries ``workers`` and cannot validate as actor, while an
actor dump carries it and the extra-forbidden inline classes reject it.
All message-environment invariants (context budgets, the synchronous-only
R3 composition opened in Task 5) are inherited unchanged through the root
:class:`RLConfig` validator.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.config import (
    ActorEnvironmentConfig,
    AsyncConfig,
    ColocatedGPUConfig,
    CompositeRubricConfig,
    DisjointGPUConfig,
    GroupTermConfig,
    GSPOConfig,
    MessageEnvironmentConfig,
    PipelinedConfig,
    RLConfig,
    RLGymConfig,
    VectorEnvironmentConfig,
)

if TYPE_CHECKING:
    from titaninfra.rl.environments.vector import VectorEnv

_RECIPE_KWARGS = {"dump_folder": "/tmp/runs", "ckpt_subdir": "ckpt"}
_FACTORY_PATH = "examples.rl.kimi_tool_math:make_environment"


def _actor_payload(*, workers=1, **environment_overrides):
    """The real tool-math recipe dump with only ``environment`` changed."""
    base = make_kimi_tool_math_config(**_RECIPE_KWARGS)
    payload = base.model_dump(mode="python")
    payload["environment"]["workers"] = workers
    payload["environment"].update(environment_overrides)
    return payload


def make_actor_config(*, workers=1):
    """The real tool-math recipe revalidated with only ``workers`` changed."""
    return RLConfig(**_actor_payload(workers=workers))


def test_actor_environment_config_round_trip_is_distinct_from_inline():
    base = make_kimi_tool_math_config(dump_folder="/tmp/runs", ckpt_subdir="ckpt")
    inline = RLConfig(**base.model_dump(mode="python"))
    assert not isinstance(inline.environment, ActorEnvironmentConfig)

    payload = base.model_dump(mode="python")
    payload["environment"]["workers"] = 1
    actor = RLConfig(**payload)
    assert isinstance(actor.environment, ActorEnvironmentConfig)
    assert actor.environment.workers == 1
    assert actor.model_dump(mode="python") == RLConfig(**actor.model_dump(mode="python")).model_dump(mode="python")


def test_actor_environment_accepts_multiple_workers():
    config = make_actor_config(workers=3)
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.workers == 3
    # The widened count survives a full dump/revalidate round trip.
    revalidated = RLConfig(**config.model_dump(mode="python"))
    assert type(revalidated.environment) is ActorEnvironmentConfig
    assert revalidated.environment.workers == 3


@pytest.mark.parametrize(
    "workers",
    [0, -1, True, 1.0, "1", None],
    ids=["zero", "negative", "bool", "float", "string", "none"],
)
def test_actor_environment_workers_requires_a_strict_positive_int(workers):
    # ``workers`` is a required strict int with ``ge=1``: pydantic's lax
    # coercion would silently accept ``True``/``1.0``/``"1"``, so each of
    # those — like ``None``, zero and a missing key — must fail loudly.
    with pytest.raises(ValidationError):
        make_actor_config(workers=workers)


def test_actor_environment_accepts_the_rlgym_paths_with_canonical_kwargs():
    # The actor arm schedules the project RLGym MessageEnv exactly like any
    # other message environment; the pinned paths carry the same derived
    # invariants on this arm as on the typed arm (the root validates them
    # whichever union arm the payload resolved to).
    from titaninfra.config.gym import RL_GYM_DATASET_PATH, RL_GYM_FACTORY_PATH

    config = RLConfig(
        **_actor_payload(
            dataset=RL_GYM_DATASET_PATH,
            factory=RL_GYM_FACTORY_PATH,
            dataset_kwargs=RLGymConfig(size=2).model_dump(mode="json"),
        )
    )
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.dataset == RL_GYM_DATASET_PATH
    assert config.environment.factory == RL_GYM_FACTORY_PATH
    assert config.environment.workers == 1
    assert config.environment.max_turns == 2
    assert config.environment.dataset_mode == "fixed_batch"
    # The actor RLGym dump revalidates onto the same arm with the same
    # canonical kwargs.
    revalidated = RLConfig(**config.model_dump(mode="python"))
    assert type(revalidated.environment) is ActorEnvironmentConfig
    assert revalidated.environment.dataset_kwargs == config.environment.dataset_kwargs

    # Missing/non-canonical kwargs and a gym size that misses
    # num_prompts_per_step (2 in this recipe) fail loudly at the root.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        RLConfig(**_actor_payload(dataset=RL_GYM_DATASET_PATH, factory=RL_GYM_FACTORY_PATH))
    with pytest.raises(ValueError, match="dataset_kwargs"):
        RLConfig(
            **_actor_payload(
                dataset=RL_GYM_DATASET_PATH,
                factory=RL_GYM_FACTORY_PATH,
                dataset_kwargs={"size": 2},
            )
        )
    with pytest.raises(ValueError, match="gym.size"):
        RLConfig(
            **_actor_payload(
                dataset=RL_GYM_DATASET_PATH,
                factory=RL_GYM_FACTORY_PATH,
                dataset_kwargs=RLGymConfig(size=3).model_dump(mode="json"),
            )
        )
    # Either pinned path alone already carries the invariants.
    with pytest.raises(ValueError, match="dataset_kwargs"):
        RLConfig(**_actor_payload(factory=RL_GYM_FACTORY_PATH))
    # The ordinary actor factory path stays valid.
    assert make_actor_config().environment.workers == 1


def test_actor_environment_requires_workers_and_keeps_message_fields():
    import titaninfra.config

    assert "ActorEnvironmentConfig" in titaninfra.config.__all__

    config = make_actor_config()
    environment = config.environment
    assert type(environment) is ActorEnvironmentConfig
    assert isinstance(environment, MessageEnvironmentConfig)
    assert environment.workers == 1
    # Every message-environment field is inherited unchanged.
    assert environment.factory == _FACTORY_PATH
    assert environment.max_turns == 2
    assert environment.max_context_tokens == 1024
    assert environment.dataset == "examples.rl.kimi_tool_math:tool_math_dataset"
    assert environment.dataset_mode == "fixed_batch"

    # ``workers`` is required: stripping it from the actor dump cannot
    # validate as the actor arm.
    without_workers = {
        key: value for key, value in environment.model_dump().items() if key != "workers"
    }
    with pytest.raises(ValidationError):
        ActorEnvironmentConfig(**without_workers)


@pytest.mark.parametrize("value", [1, 2, 3, 8])
def test_actor_environment_inherits_bounded_turn_counts(value):
    config = RLConfig(**_actor_payload(max_turns=value))
    assert config.environment.max_turns == value


@pytest.mark.parametrize("value", [0, -1, 9, True, 1.0, "3"])
def test_actor_environment_rejects_invalid_turn_counts(value):
    # The bounded strict max_turns of MessageEnvironmentConfig is inherited
    # unchanged: bool/float/string coercions and out-of-range ints fail loudly.
    with pytest.raises(ValidationError):
        RLConfig(**_actor_payload(max_turns=value))


def test_inline_and_actor_dumps_never_validate_as_the_other_arm():
    base = make_kimi_tool_math_config(**_RECIPE_KWARGS)
    inline_dump = base.model_dump(mode="python")["environment"]
    assert "workers" not in inline_dump
    assert type(RLConfig(**base.model_dump(mode="python")).environment) is MessageEnvironmentConfig
    with pytest.raises(ValidationError):
        ActorEnvironmentConfig(**inline_dump)

    actor_dump = _actor_payload()["environment"]
    assert actor_dump["workers"] == 1
    assert type(RLConfig(**_actor_payload()).environment) is ActorEnvironmentConfig
    # The inline arm is extra="forbid": the actor dump's ``workers`` key is
    # never silently accepted there.
    with pytest.raises(ValidationError):
        MessageEnvironmentConfig(**actor_dump)


def test_actor_environment_inherits_the_context_budget_validation():
    # The server and trainer have independent upper bounds. Exercise each.
    with pytest.raises(ValueError, match="max_context_tokens"):
        RLConfig(**_actor_payload(max_context_tokens=767))
    with pytest.raises(ValueError, match="generator.max_model_len"):
        RLConfig(**_actor_payload(max_context_tokens=1793))
    payload = _actor_payload(max_context_tokens=1793)
    payload["train"]["seq_len"] = 2048
    payload["generator"]["max_model_len"] = 4096
    with pytest.raises(ValueError, match="train.seq_len"):
        RLConfig(**payload)
    config = RLConfig(**_actor_payload(max_context_tokens=768))
    assert config.environment.max_context_tokens == 768


def test_actor_environment_accepts_r3_expert_replay_on_the_sync_schedule():
    # Task 5 opened the synchronous message family (Actor included) to R3:
    # the per-turn captures stitch into one continuous routing array.
    payload = _actor_payload()
    payload["algorithm"]["expert_replay"]["enabled"] = True
    payload["generator"]["enable_prefix_caching"] = True
    config = RLConfig(**payload)
    assert config.algorithm.expert_replay.enabled is True

    # The same R3 payload stays valid on the single-turn function arm.
    base = make_kimi_tool_math_config(**_RECIPE_KWARGS)
    function_payload = base.model_dump(mode="python")
    function_payload["environment"] = {
        "dataset": "examples.rl.kimi_tool_math:tool_math_dataset",
        "rollout_fn": "examples.rl.math_env:rollout",
        "max_turns": 1,
    }
    function_payload["algorithm"]["expert_replay"]["enabled"] = True
    function_payload["generator"]["enable_prefix_caching"] = True
    config = RLConfig(**function_payload)
    assert config.algorithm.expert_replay.enabled is True


def _vector_factory(device: str, capacity: int, /) -> VectorEnv:
    raise AssertionError("Only the bound environment actor may initialize the simulator")


def _keyword_capacity(device: str, *, capacity: int) -> VectorEnv:
    raise AssertionError("The worker passes both arguments by position")


async def _async_factory(device: str, capacity: int) -> VectorEnv:
    raise AssertionError("The vector engine constructor is synchronous")


def _vector_recipe() -> RLConfig:
    base = make_kimi_tool_math_config(**_RECIPE_KWARGS)
    return base.model_copy(
        update={
            "environment": VectorEnvironmentConfig(
                factory=_vector_factory,
                dataset="simulation.scenes:training",
                dataset_kwargs={"seed": 4},
                timeout_seconds=30,
                max_turns=8,
                max_context_tokens=1024,
                num_envs_per_worker=128,
            ),
            "resources": base.resources.model_copy(update={"device_ids": None, "environment_gpus": 2}),
        }
    )


def test_vector_recipe_keeps_subclass_fields_and_stores_only_the_factory_path():
    import titaninfra.config

    assert "VectorEnvironmentConfig" in titaninfra.config.__all__
    recipe = _vector_recipe()
    env = recipe.environment
    assert type(env) is VectorEnvironmentConfig and isinstance(env, MessageEnvironmentConfig)
    assert env.factory == f"{__name__}:_vector_factory"
    assert env.require_session_score is True and env.batch_wait_seconds == 0.002
    assert env.timeout_seconds == 30 and env.max_turns == 8
    assert recipe.algorithm.expert_replay.enabled
    assert recipe.resources.environment_gpus == 2
    dumped = recipe.model_dump(mode="json")
    assert dumped["environment"] == env.model_dump(mode="json")
    assert dumped["environment"]["num_envs_per_worker"] == 128
    assert "workers" not in dumped["environment"]
    for restored in (
        RLConfig.model_validate(recipe.model_dump()),
        RLConfig.model_validate_json(recipe.model_dump_json()),
        RLConfig.from_manifest(dumped),
    ):
        assert type(restored.environment) is VectorEnvironmentConfig
        assert restored.model_dump(mode="json") == dumped
    edited = recipe.model_copy(update={"environment": {"num_envs_per_worker": 1, "batch_wait_seconds": 0}})
    assert edited.environment.batch_wait_seconds == 0.0
    assert edited.environment.dataset_kwargs == {"seed": 4} and env.num_envs_per_worker == 128


def test_vector_path_is_validated_in_a_fresh_cpu_process_without_the_sdk():
    worker = """
import sys
from titaninfra.config import VectorEnvironmentConfig

env = VectorEnvironmentConfig.model_validate_json(sys.stdin.read())
assert env.factory == "uninstalled_simulator:build"
assert "uninstalled_simulator" not in sys.modules
assert "titaninfra.rl.environments.vector" not in sys.modules
assert not {"vllm", "monarch", "torchtitan"} & sys.modules.keys()
"""
    env = VectorEnvironmentConfig(factory="uninstalled_simulator:build", num_envs_per_worker=1, max_context_tokens=512)
    subprocess.run(
        [sys.executable, "-c", worker],
        cwd=Path(__file__).resolve().parents[2],
        input=env.model_dump_json(),
        text=True,
        check=True,
        timeout=60,
    )


def test_vector_factory_and_capacity_cannot_be_confused_with_scalar_actors():
    fields = {"factory": _vector_factory, "max_context_tokens": 512}
    with pytest.raises(ValidationError, match="num_envs_per_worker"):
        VectorEnvironmentConfig(**fields)
    env = VectorEnvironmentConfig(**fields, num_envs_per_worker=1)
    for module in ("__main__", "__mp_main__"):
        payload = env.model_dump_json().replace(env.factory, f"{module}:make_engine")
        with pytest.raises(ValidationError, match="factory"):
            VectorEnvironmentConfig.model_validate_json(payload)
    for factory in (
        _keyword_capacity,
        _async_factory,
        lambda device, capacity: None,
        "not a trusted path",
        "titaninfra.rl.rl_gym:make_environment",
    ):
        with pytest.raises(ValidationError, match="factory"):
            env.model_copy(update={"factory": factory})
    with pytest.raises(ValidationError, match="workers"):
        env.model_copy(update={"workers": 1})
    with pytest.raises(ValidationError, match="factory"):
        MessageEnvironmentConfig(**fields)
    for scalar in (MessageEnvironmentConfig, ActorEnvironmentConfig):
        with pytest.raises(ValidationError, match="num_envs_per_worker"):
            scalar.model_validate(env.model_dump())


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("num_envs_per_worker", [False, True, -1, 0, 1.0, "1", None]),
        ("batch_wait_seconds", [True, -0.01, "0", float("inf"), float("nan"), None]),
        ("require_session_score", [False, 1, "true", None]),
        ("max_turns", [0, 9, True]),
        ("timeout_seconds", [0, -1, float("inf")]),
        ("rollout_fn", ["simulation:rollout"]),
        ("turn_ledger", ["/tmp/ledger"]),
        ("compaction", [{"trigger_tokens": 256}]),
        ("partial_rollout", [{"mixed_version_policy": "latest_only"}]),
    ],
)
def test_vector_environment_bounds_and_session_contract(key, invalid):
    env = VectorEnvironmentConfig(factory="simulation:build", num_envs_per_worker=2, max_context_tokens=512, max_turns=4)
    for value in invalid:
        with pytest.raises(ValidationError, match=key):
            env.model_copy(update={key: value})


def test_vector_environment_needs_dedicated_gpus_and_synchronous_text_grpo():
    recipe = _vector_recipe()
    original = recipe.model_dump(mode="json")
    for key, value, message in (
        ("resources", ColocatedGPUConfig(gpus=2), "DisjointGPUConfig"),
        ("resources", DisjointGPUConfig(trainer_gpus=2, generator_gpus=2), "environment_gpus"),
        ("schedule", AsyncConfig(), "SyncConfig"),
        ("schedule", PipelinedConfig(), "SyncConfig"),
        ("algorithm", GSPOConfig(group_size=8, num_prompts_per_step=2), "GRPOConfig"),
        ("generator", {"image_inputs": True}, "image_inputs"),
        ("environment", {"max_context_tokens": 767}, "max_context_tokens"),
        ("environment", {"max_context_tokens": 1793}, "generator.max_model_len"),
        ("environment", {"timeout_seconds": 121}, "generator.request_timeout_seconds"),
    ):
        with pytest.raises(ValidationError, match=message):
            recipe.model_copy(update={key: value})
    assert recipe.model_dump(mode="json") == original


def test_vector_environment_rejects_other_reward_sources():
    recipe = _vector_recipe()
    group = CompositeRubricConfig(group=GroupTermConfig(fn="simulation:group", weight=1), normalize="weight_sum")
    pair = dict(
        dataset="simulation:dataset", factory="simulation:build", rubric="simulation:score", tool="search", dataset_seed=0
    )
    detector = dict(min_pattern_size=1, max_pattern_size=4, min_count=3, reward=-1.0)
    for key, value, message in (
        ("rubric", group, "FunctionRubricConfig"),
        ("task_pair", pair, "task_pair"),
        ("rollout", {"repetition_detection": detector}, "repetition_detection"),
        ("algorithm", {"length_penalty": {}}, "length_penalty"),
    ):
        with pytest.raises(ValidationError, match=message):
            recipe.model_copy(update={key: value})


def test_scalar_environment_manifests_keep_their_paths_and_never_reserve_gpu_actors():
    for config in (make_kimi_tool_math_config(**_RECIPE_KWARGS), make_actor_config(workers=2)):
        saved = config.model_dump(mode="json")
        assert "environment_gpus" not in saved["resources"]
        assert "num_envs_per_worker" not in saved["environment"]
        assert saved["environment"]["factory"] == _FACTORY_PATH
        restored = RLConfig.from_manifest(saved)
        assert type(restored.environment) is type(config.environment)
        assert restored.model_dump(mode="json") == saved
        with pytest.raises(ValidationError, match="environment_gpus"):
            restored.model_copy(update={"resources": {"environment_gpus": 1, "device_ids": None}})
