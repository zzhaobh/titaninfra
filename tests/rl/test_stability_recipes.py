import pytest
from pydantic import ValidationError

from examples.rl.kimi_openmath_stability import (
    make_kimi_openmath_dapo_clip_higher_config,
    make_kimi_openmath_grpo_baseline_config,
    make_kimi_openmath_grpo_centered_config,
)
from titaninfra.rl import AsyncConfig, DAPOConfig, GRPOConfig, PPOConfig, RLConfig, TISConfig


@pytest.fixture
def roots(tmp_path):
    return dict(dump_folder=str(tmp_path / "runs"), ckpt_subdir=str(tmp_path / "ckpt"))


def test_single_variable_recipes(roots):
    base = make_kimi_openmath_grpo_baseline_config(**roots)
    assert isinstance(base.algorithm, GRPOConfig)
    assert base.algorithm.normalize_advantage and base.algorithm.expert_replay.enabled
    assert base.algorithm.group_size == base.algorithm.num_prompts_per_step == 4
    assert base.algorithm.tis == TISConfig(cap=2.0, replace_denominator=True, sequence_mask="geometric")
    assert base.schedule == AsyncConfig(window_size=2, max_policy_age=1, stale_policy="correct")
    assert (base.train.lr, base.train.ckpt_interval, base.train.steps) == (2e-6, 4, 32)
    assert (base.evaluation.interval, base.evaluation.seed) == (8, 0)
    expected = base.model_dump()
    expected["algorithm"]["normalize_advantage"] = False
    assert make_kimi_openmath_grpo_centered_config(**roots).model_dump() == expected
    expected = base.model_dump()
    algo = expected["algorithm"]
    assert algo.pop("clip_epsilon") == 0.2
    algo.update(name="dapo", ratio_clip_low=0.2, ratio_clip_high=0.28)
    candidate = make_kimi_openmath_dapo_clip_higher_config(**roots)
    assert isinstance(candidate.algorithm, DAPOConfig)
    assert candidate.model_dump() == expected
    assert RLConfig.model_validate_json(candidate.model_dump_json()) == candidate


def test_algorithm_union(roots):
    data = make_kimi_openmath_grpo_baseline_config(**roots).model_dump()
    data["algorithm"].pop("name")
    assert isinstance(RLConfig(**data).algorithm, GRPOConfig)
    data["algorithm"]["name"] = "ppo"
    assert isinstance(RLConfig(**data).algorithm, PPOConfig)
    data = make_kimi_openmath_dapo_clip_higher_config(**roots).model_dump()
    data["algorithm"].pop("name")
    with pytest.raises(ValidationError):
        RLConfig(**data)


def test_live_recipe_flags(tmp_path):
    from internal.scripts.gpu_tests.rl.async_convergence_live import build_recipe

    kwargs = dict(root=tmp_path, mode="async")
    default = build_recipe(**kwargs)
    assert default.model_dump_json() == build_recipe(**kwargs, algorithm="grpo", normalize_advantage=True).model_dump_json()
    centered = build_recipe(**kwargs, normalize_advantage=False)
    assert isinstance(centered.algorithm, GRPOConfig) and not centered.algorithm.normalize_advantage
    dapo = build_recipe(**kwargs, algorithm="dapo")
    assert isinstance(dapo.algorithm, DAPOConfig)
    assert (dapo.algorithm.ratio_clip_low, dapo.algorithm.ratio_clip_high) == (0.2, 0.28)
    assert dapo.algorithm.tis == default.algorithm.tis
