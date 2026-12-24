"""Import and plan the published RL examples before starting any controller."""

import importlib
import runpy
from pathlib import Path

import pytest

from titaninfra.config import ClusterConfig, RLConfig, preflight


def _check(config: RLConfig, devices: int):
    report = preflight(cluster=ClusterConfig(gpus_per_node=devices), rl=config)
    candidate = report.require_valid()
    assert candidate.allocation.allocated_gpu_count == devices
    assert candidate.mesh.world_size == config.resources.trainer_gpus
    assert len(candidate.allocation.generator_device_ids) == config.resources.generator_gpus
    assert candidate.allocation.placement == config.resources.placement
    return report


@pytest.mark.parametrize("asset,devices", [("train_grpo", 3), ("train_ppo", 4)])
def test_published_kimi_tutorials(asset, devices, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[1] / "docs" / "assets" / "kimi_vl" / f"{asset}.py"
    scope = runpy.run_path(str(path))
    assert "RLTrainer" not in scope
    config = scope["config"]
    assert isinstance(config, RLConfig)
    report = _check(config, devices)
    assert report.require_valid().mesh.world_size == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "example",
    ["inkling2_mini_grpo", "kimi_math", "kimi_dr_grpo", "kimi_geometry3k", "kimi_openmath16", "kimi_vlm_grpo"],
)
def test_example_factory_and_plan_use_the_same_placement(example):
    config = importlib.import_module(f"examples.rl.{example}").build_config()
    if example in {"kimi_math", "kimi_vlm_grpo"}:
        assert config.resources.device_ids == ("1", "2", "3")
        with pytest.raises(ValueError, match=r"resources\.device_ids=.*cluster\.gpus_per_node=3"):
            preflight(rl=config, cluster=ClusterConfig(gpus_per_node=3)).require_valid()
        candidate = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=4)).require_valid()
        assert candidate.allocation.trainer_device_ids == (1, 2)
        assert candidate.allocation.generator_device_ids == (3,)
        assert candidate.allocation.allocated_gpu_count == 3
        assert candidate.mesh.world_size == 2
        config = config.model_copy(update={"resources": {"device_ids": None}})
    _check(config, config.resources.allocated_gpu_count)
