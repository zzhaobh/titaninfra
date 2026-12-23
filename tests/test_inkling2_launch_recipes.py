"""Verify the public Python recipes and process topology without allocating GPUs."""

import ast
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes/inkling2_mini"
LAUNCHER = ROOT / "scripts/tools/launch_multinode.sh"


@pytest.mark.parametrize("name", ["pretrain", "sft", "grpo"])
def test_import_only_constructs_typed_configs(name, tmp_path, monkeypatch):
    import torch

    import titaninfra
    import titaninfra.rl as rl

    path = RECIPES / f"{name}.py"
    tree = ast.parse(path.read_text())
    assert not any(isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["preview", "--no-cli"])
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("TITANINFRA_INKLING2_RAW", raising=False)
    forbidden = Mock(side_effect=AssertionError("recipe import must be CPU-only"))
    monkeypatch.setattr(titaninfra, "Trainer", forbidden)
    monkeypatch.setattr(rl, "RLTrainer", forbidden)
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    recipe = runpy.run_path(str(path))
    forbidden.assert_not_called()
    assert isinstance(recipe["model"], titaninfra.ModelConfig)
    train = recipe["train"]
    assert isinstance(train, titaninfra.TrainConfig)
    assert train.log_interval == recipe["logging"].metrics.interval == 1
    assert train.ckpt_interval == recipe["logging"].checkpoint.interval == {"pretrain": 10, "sft": 5, "grpo": 1}[name]
    if name == "grpo":
        assert isinstance(recipe["config"], rl.RLConfig)
        assert recipe["config"].resources.trainer_gpus == 4
    else:
        assert isinstance(recipe["streams"][0], titaninfra.StreamConfig)
        assert train.initial_load_in_hf and train.initial_load_path == train.tokenizer_path == recipe["hf"]
    assert "TITANINFRA_INKLING2_RAW" not in os.environ
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["sft", "pretrain"])
@pytest.mark.parametrize("world,local,ep", [(4, 4, 4), (12, 4, 4), (16, 8, 8), (24, 6, 2)])
def test_grain_launcher_passes_the_allocated_mesh_and_input_budget(monkeypatch, name, world, local, ep):
    import titaninfra
    from titaninfra.data.grain_plan import bind_target
    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    trainer = Mock()
    monkeypatch.setattr(titaninfra, "Trainer", trainer)
    recipe = runpy.run_path(str(RECIPES / f"{name}.py"), run_name="__main__")
    model, train, streams = recipe["model"], recipe["train"], recipe["streams"]
    trainer.assert_called_once_with(model=model, train=train, streams=streams)
    assert resolve_data_parallel(model) == (world, local)
    assert (model.dp_replicate, model.ep) == (world // local, ep)
    assert train.global_batch_size == -1 and train.local_batch_size == 1
    assert bind_target(train.seq_len, train.global_batch_size, dp=world, local_batch_size=1) == world * 2048
    saved = 4 * train.seq_len
    assert bind_target(train.seq_len, train.global_batch_size, dp=world, local_batch_size=1, saved=saved) == saved
    (stream,) = streams
    if name == "pretrain":
        assert (train.steps, train.grain_budget_policy, train.grain_end_policy) == (20, "exact", "strict")
        assert (stream.data_type, stream.pack_strategy.value, stream.add_bos_eos) == ("text", "hard_truncate", True)
    else:
        assert (train.steps, train.grain_budget_policy, train.grain_end_policy) == (15, "cumulative", "infinite")
        assert (stream.data_type, stream.pack_strategy.value, stream.add_bos_eos) == ("messages", "full_sample", False)
        assert train.freeze_params == ["vision_encoder"]


@pytest.mark.parametrize("name", ["sft", "pretrain"])
@pytest.mark.parametrize("world,local", [(0, 4), (4, 0), (6, 4)])
def test_grain_rejects_invalid_pod_geometry(monkeypatch, name, world, local):
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    with pytest.raises(ValueError, match="LOCAL_WORLD_SIZE"):
        runpy.run_path(str(RECIPES / f"{name}.py"))


@pytest.mark.parametrize("gpus", [4, 8])
def test_single_grpo_controller_uses_visible_devices(monkeypatch, gpus):
    import torch

    import titaninfra.rl as rl
    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", "unused")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    trainer = Mock()
    trainer.return_value.run.return_value = SimpleNamespace(steps=2)
    monkeypatch.setattr(rl, "RLTrainer", trainer)
    recipe = runpy.run_path(str(RECIPES / "grpo.py"), run_name="__main__")
    cfg = recipe["config"]
    trainer.assert_called_once_with(cfg, hf_ckpt_path=recipe["hf"])
    trainer.return_value.run.assert_called_once_with()
    assert os.environ["TITANINFRA_INKLING2_RAW"] == recipe["raw"]
    assert cfg.resources.trainer_gpus == cfg.resources.generator_gpus == cfg.model.dp_shard == cfg.model.ep == gpus
    assert cfg.algorithm.num_prompts_per_step == gpus // 2
    assert cfg.train.global_batch_size == cfg.algorithm.num_prompts_per_step * cfg.algorithm.group_size == 2 * gpus
    assert (cfg.train.lr, cfg.train.muon_lr) == (1e-6, 1e-4)
    assert cfg.generator.temperature == cfg.rollout.temperature == 0.5
    assert cfg.generator.max_tokens == cfg.rollout.max_response_tokens == 4096
    assert cfg.generator.enable_prefix_caching and cfg.generator.inkling2_r3_cache_isolation
    assert cfg.algorithm.expert_replay.num_experts == MODEL_FLAVORS["Mini"].num_experts
    assert cfg.diagnostics.record_rollouts and cfg.diagnostics.resources.vllm_scrape
    assert cfg.environment.dataset.endswith(":hard_math")


def test_grpo_refuses_torchrun_and_unsupported_allocations(monkeypatch):
    import torch

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="--controller"):
        runpy.run_path(str(RECIPES / "grpo.py"), run_name="__main__")
    monkeypatch.delenv("LOCAL_RANK")
    with pytest.raises(ValueError, match="four or eight"):
        runpy.run_path(str(RECIPES / "grpo.py"), run_name="__main__")


@pytest.fixture
def launch(tmp_path):
    # Stub both executables and all hardware/network probes. Never contact a real store.
    for name in ("torchrun", "python3"):
        stub = tmp_path / name
        stub.write_text(
            "#!/bin/sh\n"
            f"echo executable={name}\n"
            'echo "import=$PYTHONPATH"\n'
            'echo "visible=$CUDA_VISIBLE_DEVICES alloc=$PYTORCH_CUDA_ALLOC_CONF"\n'
            'echo "hub=$HF_HUB_CACHE ranks=$RANK,$WORLD_SIZE,$MASTER_ADDR,$MASTER_PORT,$TORCHELASTIC_RUN_ID"\n'
            'printf "%s\\n" "$@"\n'
        )
        stub.chmod(0o755)
    for name in ("ss", "nc", "ibstat", "show_gids"):
        probe = tmp_path / name
        probe.write_text("#!/bin/sh\nexit 1\n")
        probe.chmod(0o755)

    def capture(*args, **env):
        env = dict(
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            HOME=str(tmp_path),
            LOCAL_CACHE_ROOT=str(tmp_path / "cache"),
            CLEANUP_STALE="0",
            CUDA_VISIBLE_DEVICES="0,1,2,3",
            **env,
        )
        return subprocess.run(["bash", str(LAUNCHER), *args], cwd=ROOT, env=env, text=True, capture_output=True)

    return capture


@pytest.mark.parametrize("name", ["sft", "pretrain"])
@pytest.mark.parametrize(
    "allocation,workers", [({}, "gpu"), ({"PET_NPROC_PER_NODE": "4"}, "4"), ({"CHOGORI_VGPU": "6"}, "6")]
)
def test_grain_uses_shared_torchrun(launch, name, allocation, workers):
    path = f"recipes/inkling2_mini/{name}.py"
    result = launch(path, **allocation)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert {"executable=torchrun", f"import={ROOT}", f"--nproc_per_node={workers}"} <= set(lines)
    assert "visible=0,1,2,3 alloc=expandable_segments:True" in lines
    assert lines[-1] == path


def test_controller_preserves_hub_and_drops_rendezvous(launch):
    path = "recipes/inkling2_mini/grpo.py"
    result = launch(
        "--controller",
        path,
        PET_NPROC_PER_NODE="4",
        HF_HOME="/shared/hf",
        RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="master",
        MASTER_PORT="12345",
        TORCHELASTIC_RUN_ID="outer",
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "executable=python3" in lines and "executable=torchrun" not in lines
    assert "hub=/shared/hf/hub ranks=,,,," in lines
    assert "visible=0,1,2,3 alloc=expandable_segments:True" in lines
    assert lines[-1] == path
    assert launch("--controller", path, NNODES="2").returncode != 0


def test_elastic_rejoin_accepts_a_live_rendezvous_store(launch, tmp_path):
    (tmp_path / "ss").write_text("#!/bin/sh\necho 'LISTEN 0 128 *:29400 *:*'\n")
    env = dict(PET_MASTER_ADDR="leader", PET_NPROC_PER_NODE="4", PET_RDZV_ID="trial")
    joined = launch("recipes/inkling2_mini/sft.py", PET_NNODES="2:4", **env)
    assert joined.returncode == 0 and "--rdzv-endpoint=leader:29400" in joined.stdout
    assert {"--nnodes=2:4", "--rdzv-id=trial"} <= set(joined.stdout.splitlines())
    occupied = launch("recipes/inkling2_mini/sft.py", PET_NNODES="2", PET_NODE_RANK="0", **env)
    assert occupied.returncode != 0 and "already in use" in occupied.stdout


def test_static_pod_environment(launch):
    result = launch(
        "recipes/inkling2_mini/sft.py",
        WORLD_SIZE="3",
        RANK="2",
        MASTER_ADDR="leader",
        MASTER_PORT="31234",
        NPROC_PER_NODE="4",
        ELASTIC="0",
    )
    assert result.returncode == 0, result.stderr
    assert {"--nnodes=3", "--node-rank=2", "--master-port=31234"} <= set(result.stdout.splitlines())


@pytest.mark.parametrize(
    "env",
    [
        {"NNODES": "2"},
        {"NNODES": "2", "NODE_RANK": "2", "MASTER_ADDR": "leader"},
        {"NNODES": "2", "MASTER_ADDR": "leader", "ELASTIC": "0"},
        {"NNODES": "2:4", "MASTER_ADDR": "leader"},
        {"NNODES": "4:2", "MASTER_ADDR": "leader", "JOB_ID": "job"},
        {"NNODES": "2:4", "MASTER_ADDR": "leader", "JOB_ID": "job", "ELASTIC": "0"},
        {"LOCAL_RANK": "0"},
    ],
)
def test_invalid_allocation_fails_before_launch(launch, env):
    result = launch("recipes/inkling2_mini/sft.py", **env)
    assert result.returncode != 0 and "executable=" not in result.stdout
