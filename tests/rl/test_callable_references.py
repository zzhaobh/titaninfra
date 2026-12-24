"""Python recipe callbacks retain the resolved and historical worker contract."""

import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
from pydantic import ValidationError

from examples.rl.math_env import rollout
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import (
    CompositeRubricConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GroupTermConfig,
    RewardTermConfig,
    RLConfig,
)
from titaninfra.rl.rubrics.math import boxed_math_reward

_ROLLOUT = "examples.rl.math_env:rollout"
_REWARD = "titaninfra.rl.rubrics.math:boxed_math_reward"
_DATASET = "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config"


def test_direct_functions_keep_the_exact_recipe_and_resolve_in_a_fresh_worker():
    legacy = _make_config(
        environment=FunctionEnvConfig(dataset=_DATASET, rollout_fn=_ROLLOUT),
        rubric=FunctionRubricConfig(fn=_REWARD),
    )
    direct = _make_config(
        environment=FunctionEnvConfig(dataset=_DATASET, rollout_fn=rollout),
        rubric=FunctionRubricConfig(fn=boxed_math_reward),
    )
    assert direct.environment.dataset == _DATASET
    assert direct.environment.rollout_fn == _ROLLOUT and direct.rubric.fn == _REWARD
    assert direct.model_dump() == legacy.model_dump()
    assert direct.model_dump_json() == legacy.model_dump_json()
    assert RLConfig.from_manifest(legacy.model_dump(mode="json")).model_dump() == direct.model_dump()
    worker = """
import sys
from titaninfra.config import RLConfig

config = RLConfig.model_validate_json(sys.stdin.read())
assert "examples.rl.math_env" not in sys.modules
from titaninfra.rl.runtime.monarch import _resolve_rubric_callables, _resolve_trusted_path

rollout_fn = _resolve_trusted_path(config.environment.rollout_fn, what="environment.rollout_fn")
reward_fn, group_fn = _resolve_rubric_callables(config)
from examples.rl.math_env import rollout
from titaninfra.rl.rubrics.math import boxed_math_reward

assert rollout_fn is rollout
assert reward_fn is boxed_math_reward and group_fn is None
"""
    subprocess.run(
        [sys.executable, "-c", worker],
        cwd=Path(__file__).resolve().parents[2],
        input=direct.model_dump_json(),
        text=True,
        check=True,
        timeout=90,
    )


class _Callbacks:
    @staticmethod
    def reward(sample, completion):
        raise AssertionError("validation must not invoke a callback")

    def __call__(self, sample, completion):
        raise AssertionError("callable instances are not portable")


def test_static_callback_and_nested_edits_keep_paths_without_running_code():
    recipe = _make_config()
    saved = recipe.model_dump_json()
    edited = recipe.model_copy(
        update={"environment": {"rollout_fn": rollout}, "rubric": {"fn": _Callbacks.reward}}, deep=True
    )
    assert edited.environment.rollout_fn == _ROLLOUT
    assert edited.rubric.fn == f"{__name__}:_Callbacks.reward"
    with pytest.raises(ValidationError, match="rollout_fn"):
        recipe.model_copy(update={"environment": {"rollout_fn": lambda sample, ctx: None}})
    assert recipe.model_dump_json() == saved


def test_gym_reward_paths_survive_public_reexports_and_composite_validation():
    from titaninfra.rl.gym import if_turn_rewards, image_qa_reward, rl_gym_reward

    assert FunctionRubricConfig(fn=image_qa_reward).fn == "titaninfra.rl.gym:image_qa_reward"
    assert FunctionRubricConfig(fn=rl_gym_reward).fn == FunctionRubricConfig(fn="titaninfra.rl.rl_gym:rl_gym_reward").fn
    rubric = CompositeRubricConfig(
        terms=(RewardTermConfig(fn=rl_gym_reward, weight=1.0),),
        group=GroupTermConfig(fn=if_turn_rewards, weight=1.0),
        normalize="weight_sum",
    )
    assert rubric.terms[0].fn == "titaninfra.rl.gym:rl_gym_reward"
    assert rubric.group.fn == "titaninfra.rl.gym:if_turn_rewards"
    assert CompositeRubricConfig.model_validate_json(rubric.model_dump_json()) == rubric
    with pytest.raises(ValidationError, match="group fn must differ"):
        rubric.model_copy(update={"terms": (RewardTermConfig(fn=rubric.group.fn, weight=1.0),)})


def _closure():
    captured = 1

    def reward(sample, completion):
        return captured

    return reward


def _wrong_arity(sample, completion, *, required):
    raise AssertionError("wrong signature must be rejected before execution")


@pytest.mark.parametrize(
    "callback",
    [
        lambda sample, ctx: None,
        _closure(),
        _Callbacks(),
        _Callbacks.__call__,
        _Callbacks().__call__,
        partial(rollout),
        len,
        _wrong_arity,
    ],
)
def test_nonportable_references_fail_before_worker_launch(callback):
    with pytest.raises(ValidationError, match="rollout_fn"):
        FunctionEnvConfig(rollout_fn=callback)
    with pytest.raises(ValidationError, match="fn"):
        FunctionRubricConfig(fn=callback)


def test_validation_never_imports_unknown_modules_or_changes_dataset_factory_semantics(monkeypatch):
    class Trap:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "never_import_during_validation":
                raise AssertionError("resolution must happen in the worker")

    monkeypatch.setattr(sys, "meta_path", [Trap(), *sys.meta_path])
    path = "never_import_during_validation:Callbacks.run"
    assert FunctionEnvConfig(rollout_fn=path).rollout_fn == path
    assert FunctionRubricConfig(fn=path).fn == path
    with pytest.raises(ValidationError, match="dataset"):
        FunctionEnvConfig(dataset=rollout)
    for module in ("__main__", "__mp_main__", "never_import_during_validation"):
        monkeypatch.setattr(_Callbacks.reward, "__module__", module)
        with pytest.raises(ValidationError, match="fn"):
            FunctionRubricConfig(fn=_Callbacks.reward)


def test_a_stale_definition_does_not_silently_select_the_new_function(monkeypatch):
    stale = _Callbacks.reward
    monkeypatch.setattr(_Callbacks, "reward", staticmethod(boxed_math_reward))
    with pytest.raises(ValidationError, match="resolve to the supplied function"):
        FunctionRubricConfig(fn=stale)
