from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.rl.actor_critic_fixtures import _config, _gae_algorithm, _model, _ppo_algorithm
from titaninfra.config import AsyncConfig, DAPOConfig, GRPOConfig, StructuredOutputConfig, TISConfig
from titaninfra.rl.services.trainer import _select_engine_base


def test_optional_tis():
    ppo = _ppo_algorithm()
    grpo = GRPOConfig(**ppo.model_dump(exclude={"name", "critic", "advantage_estimator"}))
    for algo in (ppo, grpo):
        assert algo.tis is None
        enabled = type(algo).model_validate({**algo.model_dump(), "tis": {"sequence_mask": "upper_only"}})
        assert _config(algorithm=enabled).algorithm.tis == TISConfig(sequence_mask="upper_only")
    with pytest.raises(ValidationError):
        TISConfig().cap = 3


@pytest.mark.parametrize("replay_enabled", [False, True], ids=["r3-off", "r3-on"])
def test_dapo_tis_preserves_explicit_replay_choice(replay_enabled):
    ppo = _ppo_algorithm()
    tis = TISConfig(sequence_mask="upper_only")
    algorithm = DAPOConfig(
        name="dapo",
        group_size=ppo.group_size,
        num_prompts_per_step=ppo.num_prompts_per_step,
        tis=tis,
        expert_replay={"enabled": replay_enabled},
    )
    cfg = _config(algorithm=algorithm)
    for recipe in (cfg, type(cfg).model_validate_json(cfg.model_dump_json())):
        assert isinstance(recipe.algorithm, DAPOConfig)
        assert recipe.algorithm.tis == tis
        assert recipe.algorithm.expert_replay.enabled is replay_enabled
        if replay_enabled:
            assert recipe.generator.enable_prefix_caching


@pytest.mark.parametrize(
    "kwargs",
    [
        {"replace_denominator": 1},
        {"replace_denominator": 0},
        {"cap": 1},
        {"cap": float("inf")},
        {"seq_low": 0},
        {"seq_low": 1},
        {"seq_high": 1},
        {"seq_high": float("nan")},
        {"mask_low": 0.5},
        {"mask_high": 2.0},
        {"mask_low": 0, "mask_high": 2.0},
        {"mask_low": 1, "mask_high": 2.0},
        {"mask_low": 0.5, "mask_high": 1},
        {"mask_low": "0.5", "mask_high": 2.0},
        {"mask_low": 0.5, "mask_high": "2"},
        {"mask_low": False, "mask_high": 2.0},
        {"mask_low": float("nan"), "mask_high": 2.0},
        {"mask_low": 0.5, "mask_high": float("inf")},
        {"sequence_mask": "other"},
        {"extra": True},
    ],
)
def test_invalid_tis(kwargs):
    with pytest.raises(ValidationError):
        TISConfig(**kwargs)


@pytest.mark.parametrize("axis", ["pp", "cp", "tp"])
def test_parallelism(axis):
    with pytest.raises(ValidationError, match=f"model.{axis}"):
        _config(algorithm=_ppo_algorithm(tis={}), model=_model().model_copy(update={axis: 2}))


@pytest.mark.parametrize("tis", [{}, {"mask_low": 0.5, "mask_high": 2.0}])
def test_tis_with_expert_replay(tis):
    generator = _config().generator.model_copy(update={"enable_prefix_caching": True})
    cfg = _config(algorithm=_ppo_algorithm(tis=tis, expert_replay={"enabled": True}), generator=generator)
    assert cfg.algorithm.tis == TISConfig(**tis)
    assert cfg.algorithm.expert_replay.enabled


def test_incompatible_arms():
    with pytest.raises(ValidationError, match="algorithm.advantage_estimator"):
        _config(algorithm=_gae_algorithm(tis={}))
    replay = _ppo_algorithm(tis={}, expert_replay={"enabled": True})
    automatic = _config(algorithm=replay)
    assert automatic.generator.enable_prefix_caching
    disabled = automatic.generator.model_copy(update={"enable_prefix_caching": False})
    with pytest.raises(ValidationError, match="enable_prefix_caching"):
        _config(algorithm=replay, generator=disabled)
    cfg = _config(algorithm=_ppo_algorithm(tis={}))
    assert cfg.algorithm.expert_replay.enabled
    with pytest.raises(ValueError, match="mtp_layers"):
        _select_engine_base(cfg, SimpleNamespace(mtp_layers=[object()]))


@pytest.mark.parametrize(
    "section,key,value",
    [("model", "num_mtp_layers", 1), ("schedule", "max_policy_age", 2), ("generator", "structured_outputs", True)],
)
def test_extension_guards(section, key, value):
    cfg = _config(algorithm=_ppo_algorithm(tis={}))
    # The nested copy validates before a malformed override can reach RLConfig.
    with pytest.raises(ValidationError, match=key):
        getattr(cfg, section).model_copy(update={key: value})
    data = cfg.model_dump()
    data[section][key] = value
    with pytest.raises(ValidationError) as caught:
        type(cfg).model_validate(data)
    assert any(loc[0] == section and key in loc for loc in (err["loc"] for err in caught.value.errors()) if loc)


def test_tis_rejects_typed_extensions_at_recipe_validation():
    algorithm = _ppo_algorithm(tis={})
    with pytest.raises(ValidationError, match=r"algorithm\.tis requires schedule\.max_policy_age"):
        _config(algorithm=algorithm, schedule=AsyncConfig(stale_policy="wait", max_policy_age=2))
    generator = _config().generator.model_copy(update={"structured_outputs": StructuredOutputConfig(regex="[ab]")})
    with pytest.raises(ValidationError, match=r"algorithm\.tis conflicts with generator\.structured_outputs"):
        _config(algorithm=algorithm, generator=generator)
