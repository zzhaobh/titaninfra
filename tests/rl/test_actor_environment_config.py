"""Contracts for the explicit CPU environment-actor config arm.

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

import pytest
from pydantic import ValidationError

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.rl import MessageEnvironmentConfig, RLConfig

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
    from titaninfra.rl import ActorEnvironmentConfig, RLConfig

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
    from titaninfra.rl import ActorEnvironmentConfig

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
    from titaninfra.rl import ActorEnvironmentConfig
    from titaninfra.rl.gym import RLGymConfig
    from titaninfra.rl.gym.config import RL_GYM_DATASET_PATH, RL_GYM_FACTORY_PATH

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
    import titaninfra.rl
    from titaninfra.rl import ActorEnvironmentConfig

    assert "ActorEnvironmentConfig" in titaninfra.rl.__all__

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
    from titaninfra.rl import ActorEnvironmentConfig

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
