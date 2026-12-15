import pytest
from pydantic import ValidationError

from tests.rl.test_actor_critic_service import _config, _ppo_algorithm
from titaninfra.rl import AsyncConfig, RLConfig, ScheduleMode


def test_defaults():
    s = AsyncConfig()
    assert (s.window_size, s.max_policy_age, s.stale_policy, s.max_consecutive_empty_steps) == (2, 1, "wait", 8)
    cfg = _config(algorithm=_ppo_algorithm(), schedule=s)
    assert isinstance(RLConfig.model_validate(cfg.model_dump()).schedule, AsyncConfig)
    with pytest.raises(ValidationError):
        s.window_size = 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": True},
        {"window_size": 0},
        {"max_policy_age": 1.0},
        {"max_policy_age": -1},
        {"max_consecutive_empty_steps": False},
        {"mode": ScheduleMode.COLOCATED_SLEEP},
        {"mode": ScheduleMode.PIPELINED},
        {"overlap": "train"},
        {"stale_policy": "ignore"},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValidationError):
        AsyncConfig(**kwargs)


def test_root_guards():
    cfg = _config(algorithm=_ppo_algorithm(), schedule=AsyncConfig())
    with pytest.raises(ValidationError, match="colocate_generators"):
        _config(
            algorithm=cfg.algorithm,
            schedule=cfg.schedule,
            resources=cfg.resources.model_copy(update={"colocate_generators": True}),
        )
    with pytest.raises(ValidationError, match="model.pp"):
        _config(algorithm=cfg.algorithm, schedule=cfg.schedule, model=cfg.model.model_copy(update={"pp": 2}))
    correct = AsyncConfig(stale_policy="correct")
    with pytest.raises(ValidationError, match="off_policy_correction"):
        _config(algorithm=cfg.algorithm, schedule=correct)
    assert _config(algorithm=_ppo_algorithm(off_policy_correction="ppo_clip"), schedule=correct).schedule == correct
    with pytest.raises(ValidationError):
        _config(algorithm=cfg.algorithm, schedule={"mode": "pipelined", "window_size": 2})


def test_async_tis_age_pairing():
    from titaninfra.rl import TISConfig

    algorithm = _ppo_algorithm(tis=TISConfig())
    with pytest.raises(ValidationError, match="max_policy_age"):
        _config(algorithm=algorithm, schedule=AsyncConfig(stale_policy="wait", max_policy_age=3))
    cfg = _config(algorithm=algorithm, schedule=AsyncConfig(stale_policy="correct", max_policy_age=3))
    assert cfg.algorithm.tis == TISConfig()
    assert cfg.schedule.effective_window == 2
