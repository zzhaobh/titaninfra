"""Verify the public Python recipes and process topology without allocating GPUs."""

import ast
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes/inkling2_mini"
LAUNCHER = ROOT / "scripts/tools/launch_multinode.sh"
CONTROLS = {"pretrain": "pretrain_adamw", "sft": "sft_adamw", "grpo": "grpo_muon_adamw"}


@pytest.fixture(autouse=True)
def recipe_argv(monkeypatch):
    # runpy replaces argv[0] only. Keep pytest's own arguments out of the recipe.
    monkeypatch.setattr(sys, "argv", ["recipe.py"])
    monkeypatch.delenv("NPROC_PER_NODE", raising=False)


@pytest.mark.parametrize("name", [*CONTROLS, *CONTROLS.values()])
def test_fresh_cpu_preview_and_preflight_ignore_the_launch_environment(name, tmp_path):
    # Test cold imports. Other tests in the pytest process may have already initialized the engines.
    script = """
import os
import runpy
import sys
import threading

sys.path.insert(0, sys.argv[1])
runtime = {
    "torch", "torchtitan", "torch_remat", "monarch", "torchstore", "vllm", "deep_ep",
    "transformers", "grain", "datasets", "titaninfra.models", "titaninfra.trainer", "titaninfra.engine",
    "titaninfra.rl.trainer", "titaninfra.rl.services.trainer", "titaninfra.rl.runtime.monarch",
}

attempts = []
def forbidden(reason):
    attempts.append(reason)
    raise AssertionError(reason)

class NoEngines:
    def find_spec(self, fullname, path, target=None):
        if fullname in runtime:
            forbidden(f"runtime import during CPU preview: {fullname}")

def audit(event, args):
    if event in {"os.mkdir", "os.fork", "os.system", "os.posix_spawn", "subprocess.Popen",
                 "socket.connect", "socket.getaddrinfo", "socket.bind"}:
        forbidden(f"unexpected {event} during CPU preview")
    if event == "open":
        path, _, flags = args
        if (isinstance(path, (str, bytes)) and os.fsdecode(path).startswith(("/models/", "/data/", "/runs/"))) or (
            flags & (os.O_CREAT | os.O_RDWR | os.O_WRONLY | os.O_TRUNC)
        ):
            forbidden(f"unexpected file access: {path}")

def no_worker(self):
    forbidden("worker started during CPU preview")

read_env = type(os.environ).__getitem__
def no_allocation(self, key):
    if key in {"CUDA_VISIBLE_DEVICES", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "LOCAL_RANK", "NPROC_PER_NODE"}:
        forbidden(f"read {key} during CPU preview")
    return read_env(self, key)

sys.meta_path.insert(0, NoEngines())
sys.addaudithook(audit)
threading.Thread.start = no_worker
type(os.environ).__getitem__ = no_allocation
recipe = runpy.run_path(sys.argv[2])
from titaninfra.config import preflight
request = {"rl": recipe["config"]} if "config" in recipe else {"model": recipe["model"], "train": recipe["train"]}
preflight(**request, cluster=recipe["cluster"]).require_valid()
assert not attempts, attempts
assert runtime.isdisjoint(sys.modules), runtime.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-IB", "-c", script, str(ROOT), str(RECIPES / f"{name}.py")],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            WORLD_SIZE="7",
            LOCAL_WORLD_SIZE="3",
            LOCAL_RANK="1",
            NPROC_PER_NODE="9",
        ),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["pretrain", "sft", "grpo"])
def test_import_only_constructs_typed_configs(name, tmp_path, monkeypatch):
    from titaninfra.config import (
        ClusterConfig,
        ColocatedGPUConfig,
        ModelConfig,
        RLConfig,
        RLGeneratorConfig,
        StreamConfig,
        TrainConfig,
    )

    path = RECIPES / f"{name}.py"
    tree = ast.parse(path.read_text())
    definitions = [
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    assert definitions == (["geometry3k_config", "run_geometry3k"] if name == "grpo" else [])
    assert not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in definitions
        for node in ast.walk(tree)
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["preview", "--no-cli"])
    monkeypatch.setenv("WORLD_SIZE", "7")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "3")
    monkeypatch.delenv("TITANINFRA_INKLING2_RAW", raising=False)
    recipe = runpy.run_path(str(path))
    assert recipe["cluster"] == ClusterConfig(nodes=1, gpus_per_node=8)
    assert isinstance(recipe["model"], ModelConfig)
    assert recipe["model"].dp_shard == recipe["model"].ep == recipe["cluster"].gpus_per_node
    train = recipe["train"]
    assert isinstance(train, TrainConfig)
    assert train.optimizer.name == "DistMuon"
    assert train.log_interval == recipe["logging"].metrics.interval == 1
    assert train.ckpt_interval == recipe["logging"].checkpoint.interval == {"pretrain": 10, "sft": 5, "grpo": 1}[name]
    if name == "grpo":
        cfg = recipe["config"]
        assert isinstance(cfg, RLConfig)
        assert isinstance(cfg.resources, ColocatedGPUConfig)
        assert isinstance(cfg.generator, RLGeneratorConfig)
        assert cfg.resources.trainer_gpus == cfg.resources.allocated_gpu_count == 8
        assert "data_loading" not in train.model_fields_set
        assert cfg.train.receives_rollouts and not cfg.train.uses_grain
        saved = cfg.model_dump(mode="json")
        offline = {"data_loading", "num_workers", "worker_cpu_cores", "multimodal_worker_cpu_ratio"}
        assert offline.isdisjoint(saved["train"])
        assert saved["resources"]["placement"] == "colocated"
        assert "mode" not in saved["schedule"]
        assert not {
            "gpu_memory_utilization",
            "enable_sleep_mode",
            "sleep_level",
            "sleep_preserve_parameter_names",
            "sleep_mode_offload_cudagraph",
        }.intersection(saved["generator"])
        assert RLConfig.model_validate(saved).model_dump(mode="json") == saved
    else:
        assert isinstance(recipe["streams"][0], StreamConfig)
        assert train.data_loading == "streaming" and train.uses_grain and not train.receives_rollouts
        assert train.initial_load_in_hf and train.initial_load_path == train.tokenizer_path == recipe["hf"]
    assert "TITANINFRA_INKLING2_RAW" not in os.environ
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["pretrain", "sft", "grpo"])
@pytest.mark.parametrize("control", [False, True])
def test_edited_cpu_proposal_matches_awarded_recipe(name, control, tmp_path, monkeypatch):
    import torch

    import titaninfra
    import titaninfra.rl as rl
    from titaninfra.config import preflight

    file = CONTROLS[name] if control else name
    source = (RECIPES / f"{file}.py").read_text()
    nodes = 1 if name == "grpo" else 2
    local = 8 if control or name == "grpo" else 4
    default = (4 if name == "grpo" else 1) if control else 8
    old = f"preview = ClusterConfig(nodes=1, gpus_per_node={default})"
    path = tmp_path / f"{name}.py"
    path.write_text(source.replace(old, f"preview = ClusterConfig(nodes={nodes}, gpus_per_node={local})"))
    proposed = runpy.run_path(str(path))
    assert (proposed["cluster"].nodes, proposed["cluster"].gpus_per_node) == (nodes, local)
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", Mock())
    monkeypatch.setattr(rl, "RLTrainer", Mock())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", "unused")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1" if name == "grpo" else str(nodes * local))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    actual = runpy.run_path(str(path), run_name="__main__")

    def plan(recipe):
        request = {"rl": recipe["config"]} if name == "grpo" else {"model": recipe["model"], "train": recipe["train"]}
        return preflight(cluster=recipe["cluster"], **request)

    preview = plan(proposed)
    preview.require_valid()
    assert preview.to_json() == plan(actual).to_json()


@pytest.mark.parametrize("nodes,gpus,error", [(2, 4, "single host"), (1, 3, "even number"), (1, 10, "hard_math")])
def test_invalid_grpo_proposal_is_rejected_before_allocation(nodes, gpus, error, tmp_path):
    path = tmp_path / "grpo.py"
    source = (RECIPES / "grpo_muon_adamw.py").read_text()
    path.write_text(source.replace("nodes=1, gpus_per_node=4", f"nodes={nodes}, gpus_per_node={gpus}"))
    with pytest.raises(ValueError, match=error):
        runpy.run_path(str(path))


@pytest.mark.parametrize("name", ["sft", "pretrain"])
@pytest.mark.parametrize("world,local,ep", [(4, 4, 4), (12, 4, 4), (16, 8, 8), (24, 6, 2)])
def test_grain_launcher_passes_the_allocated_mesh_and_input_budget(monkeypatch, name, world, local, ep):
    import titaninfra
    from titaninfra.data.grain_plan import bind_target
    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    trainer = Mock()
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", trainer)
    recipe = runpy.run_path(str(RECIPES / f"{name}_adamw.py"), run_name="__main__")
    model, train, streams = recipe["model"], recipe["train"], recipe["streams"]
    trainer.assert_called_once_with(model=model, train=train, streams=streams)
    trainer.return_value.run.assert_called_once_with()
    assert (recipe["cluster"].nodes, recipe["cluster"].gpus_per_node) == (world // local, local)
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
        runpy.run_path(str(RECIPES / f"{name}.py"), run_name="__main__")


def test_torchrun_rebinds_the_awarded_workers_on_rejoin(monkeypatch):
    from titaninfra.config import ClusterConfig
    from titaninfra.planning.allocation import torchrun_cluster

    monkeypatch.setenv("WORLD_SIZE", "12")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    initial = torchrun_cluster()
    monkeypatch.setenv("WORLD_SIZE", "16")
    assert torchrun_cluster() == ClusterConfig(nodes=4, gpus_per_node=4)
    assert initial == ClusterConfig(nodes=3, gpus_per_node=4)


@pytest.mark.parametrize(
    "visible,grant,gpus",
    [(2, None, 2), (4, "gpu", 4), (6, "auto", 6), (8, None, 8), (8, "4", 4), (8, "6", 6)],
)
def test_single_grpo_controller_uses_awarded_devices(monkeypatch, visible, grant, gpus):
    import torch

    import titaninfra.rl as rl
    from titaninfra.config import ScheduleMode, SyncConfig
    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS

    if grant is not None:
        monkeypatch.setenv("NPROC_PER_NODE", grant)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", "unused")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    trainer = Mock()
    trainer.return_value.run.return_value = SimpleNamespace(steps=2)
    monkeypatch.setattr(rl, "RLTrainer", trainer)
    recipe = runpy.run_path(str(RECIPES / "grpo_muon_adamw.py"), run_name="__main__")
    cfg = recipe["config"]
    assert (recipe["cluster"].nodes, recipe["cluster"].gpus_per_node) == (1, gpus)
    assert cfg.resources.sleep_preserve_parameter_names == cfg.resources.serving_preserve_parameter_globs(
        cfg.model.family
    )
    trainer.assert_called_once_with(cfg, hf_ckpt_path=recipe["hf"])
    trainer.return_value.run.assert_called_once_with()
    assert os.environ["TITANINFRA_INKLING2_RAW"] == recipe["raw"]
    assert cfg.resources.trainer_gpus == cfg.resources.generator_gpus == cfg.model.dp_shard == gpus
    assert cfg.resources.allocated_gpu_count == gpus
    assert cfg.resources.device_ids == tuple(map(str, range(gpus)))
    assert cfg.resources.rollout_workers == cfg.resources.max_concurrent_rollout_groups == gpus // 2
    assert cfg.resources.max_concurrent_rollouts == cfg.train.global_batch_size
    assert isinstance(cfg.schedule, SyncConfig)
    assert cfg.physical_schedule == ScheduleMode.COLOCATED_SLEEP
    for index in range(gpus):
        generator = cfg.generator_for_replica(index)
        assert generator.gpu_memory_utilization == 0.45
        assert generator.enable_sleep_mode and generator.sleep_level == 1
        assert generator.sleep_preserve_parameter_names == ["visual.*"]
        assert generator.weight_request_timeout_seconds == cfg.resources.startup_timeout_seconds == 1800.0
    assert cfg.model.ep == math.gcd(gpus, 128)
    assert cfg.algorithm.num_prompts_per_step == gpus // 2
    assert cfg.train.global_batch_size == cfg.algorithm.num_prompts_per_step * cfg.algorithm.group_size == 2 * gpus
    assert (cfg.train.optimizer.lr, cfg.train.optimizer.muon_lr) == (1e-6, 1e-4)
    assert cfg.generator.temperature == cfg.rollout.temperature == 0.5
    assert cfg.generator.max_tokens == cfg.rollout.max_response_tokens == 4096
    assert cfg.generator.enable_prefix_caching and cfg.generator.inkling2_r3_cache_isolation
    assert cfg.algorithm.expert_replay.num_experts == MODEL_FLAVORS["Mini"].num_experts
    assert cfg.train.logging.rl.record_rollouts and cfg.train.logging.diagnostics.resources.vllm_scrape
    assert cfg.environment.dataset.endswith(":hard_math")


@pytest.mark.parametrize("grant", ["", "0", "-2", "4.0", "cpu", "8"])
def test_controller_rejects_invalid_or_unavailable_grant(monkeypatch, grant):
    import torch

    from titaninfra.planning.allocation import controller_gpu_count

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("NPROC_PER_NODE", grant)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    with pytest.raises(ValueError, match="NPROC_PER_NODE"):
        controller_gpu_count()


def test_grpo_refuses_torchrun(monkeypatch):
    import torch

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="--controller"):
        runpy.run_path(str(RECIPES / "grpo.py"), run_name="__main__")


@pytest.mark.parametrize("gpus,error", [(0, "even number"), (1, "even number"), (3, "even number"), (10, "hard_math")])
def test_grpo_rejects_incomplete_groups_or_too_few_questions(monkeypatch, gpus, error):
    import torch

    import titaninfra.rl as rl

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    trainer = Mock(side_effect=AssertionError("invalid allocation reached the trainer"))
    monkeypatch.setattr(rl, "RLTrainer", trainer)
    with pytest.raises(ValueError, match=error):
        runpy.run_path(str(RECIPES / "grpo_muon_adamw.py"), run_name="__main__")
    trainer.assert_not_called()


@pytest.mark.parametrize("name", ["pretrain", "sft", "grpo"])
def test_invalid_preflight_stops_before_trainer_or_raw_weights(monkeypatch, name):
    import torch

    import titaninfra
    import titaninfra.config as configs
    import titaninfra.rl as rl

    check = Mock()
    check.return_value.require_valid.side_effect = ValueError("invalid plan")
    forbidden = Mock(side_effect=AssertionError("invalid plan reached the trainer"))
    monkeypatch.setattr(configs, "preflight", check)
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", forbidden)
    monkeypatch.setattr(rl, "RLTrainer", forbidden)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", "untouched")
    monkeypatch.setenv("WORLD_SIZE", "1" if name == "grpo" else "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("NPROC_PER_NODE", "8")

    with pytest.raises(ValueError, match="invalid plan"):
        runpy.run_path(str(RECIPES / f"{name}.py"), run_name="__main__")
    forbidden.assert_not_called()
    assert os.environ["TITANINFRA_INKLING2_RAW"] == "untouched"
    check.assert_called_once()
    check.return_value.require_valid.assert_called_once_with()
    bound = check.call_args.kwargs
    cluster = bound["cluster"]
    assert cluster == configs.ClusterConfig(nodes=1, gpus_per_node=8)
    if name == "grpo":
        assert set(bound) == {"rl", "cluster"}
        assert bound["rl"].resources.allocated_gpu_count == 8
    else:
        assert set(bound) == {"model", "train", "cluster"}
        assert (bound["model"].dp_replicate, bound["model"].dp_shard) == (1, 8)


def _mini_recipe_spec(path, name, gpus):
    """Execute the public API. Stop before opening a dataset or a distributed engine."""
    import torch
    from torchtitan.training_engine import TrainingEngine

    from titaninfra.engine import grain, pretrain
    from titaninfra.rl import RLTrainer
    from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine
    from titaninfra.rl.services.trainer import _default_engine_factory
    from titaninfra.utils import resume

    if name != "grpo":
        with patch.object(pretrain, "run_train", autospec=True) as launch:
            recipe = runpy.run_path(str(path), run_name="__main__")
        launch.assert_called_once()
        model, train, streams = launch.call_args.args[:3]
        assert (model, train, streams) == (recipe["model"], recipe["train"], recipe["streams"])
        spec = pretrain.build_model_spec(model, train)
        with patch.object(grain, "data_loaders", autospec=True) as data:
            grain.loaders(streams, train, model, spec, recipe["hf"])
        data.assert_called_once()
        assert data.call_args.args[4] is spec
        settings = dict(
            model=model.model_dump(mode="json"),
            train=train.model_dump(mode="json"),
            streams=[s.model_dump(mode="json") for s in streams],
        )
    else:
        with (
            patch.object(torch.cuda, "device_count", return_value=gpus),
            patch.object(RLTrainer, "_run_with_output", autospec=True, return_value=SimpleNamespace(steps=2)) as launch,
        ):
            recipe = runpy.run_path(str(path), run_name="__main__")
        launch.assert_called_once()
        controller = launch.call_args.args[0]
        cfg = controller._config
        assert cfg == recipe["config"] and controller._hf_ckpt_path == recipe["hf"]
        assert cfg.algorithm.expert_replay.enabled and cfg.resources.trainer_gpus == gpus
        model, train = cfg.model, cfg.train
        settings = cfg.model_dump(mode="json")
        setup = resume.CheckpointSetup.for_output(
            ckpt_subdir=train.ckpt_subdir, dump_folder=train.dump_folder, task_name=None
        )
        with (
            patch.object(resume, "resolve_checkpoint_config", return_value=setup),
            patch.object(TrainingEngine, "__init__", side_effect=AssertionError("unexpected distributed engine")),
            patch.object(ExpertReplayTrainingEngine, "__init__", autospec=True, return_value=None) as engine,
        ):
            _default_engine_factory(cfg, controller._hf_ckpt_path)
        engine.assert_called_once()
        assert engine.call_args.kwargs["expert_replay_expected_layers"] == tuple(range(48))
        spec = engine.call_args.kwargs["model_config"]
    return model, train, spec, settings


@pytest.mark.parametrize("name", ["pretrain", "sft", "grpo"])
@pytest.mark.parametrize("gpus", [2, 4, 6, 8])
def test_mini_backend_is_the_only_recipe_change(name, gpus, tmp_path, monkeypatch):
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher
    from titaninfra.models.inkling2_loop.model import Inkling2Mini

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", "unused")
    if name == "grpo":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpus))))
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("WORLD_SIZE", str(gpus))
        monkeypatch.setenv("LOCAL_WORLD_SIZE", str(gpus))
    # The CPU-only spec and the standard dispatcher must work without DeepEP installed.
    monkeypatch.setitem(sys.modules, "deep_ep", None)
    path = tmp_path / f"{name}.py"
    source = (RECIPES / f"{CONTROLS[name]}.py").read_text()
    assert source.count('ep_backend="standard"') == 1
    payloads = []
    for backend, owner in (("standard", AllToAllTokenDispatcher), ("deepep", GroupUniformDeepEPTokenDispatcher)):
        path.write_text(source.replace('ep_backend="standard"', f'ep_backend="{backend}"'))
        model, train, spec, settings = _mini_recipe_spec(path, name, gpus)
        assert settings["model"].pop("ep_backend") == model.ep_backend == backend
        payloads.append(settings)
        assert model.name == "inkling2_loop/Mini" and isinstance(spec, Inkling2Mini.Config)
        assert model.dp_shard == gpus and model.ep == math.gcd(gpus, 128)
        assert (len(spec.layers), spec.effective_layers) == (24, 48)
        budget = 8192 if name == "grpo" else 2048
        assert train.local_batch_size * train.seq_len == spec.max_context_length == budget
        visits = [*range(6), *(list(range(6, 18)) * 3), *range(18, 24)]
        for index, layer in enumerate(spec.layers):
            if name == "grpo":
                router = layer.feed_forward.router
                assert router.replay_layer_index == index
                assert router.replay_visit_slots == tuple(
                    i for i, layer_index in enumerate(visits) if layer_index == index
                )
            experts = layer.feed_forward.routed_experts
            dispatcher = experts.token_dispatcher
            assert type(dispatcher) is owner.Config and dispatcher._owner is owner
            assert (experts.w13.in_features, experts.w2.in_features) == (2304, 1152)
            assert (dispatcher.num_experts, dispatcher.top_k) == (128, 8)
            if backend == "deepep":
                assert (dispatcher.hidden_dim, dispatcher.num_max_tokens_per_rank) == (2304, budget)
            else:
                assert type(dispatcher.build()) is AllToAllTokenDispatcher
    assert payloads[0] == payloads[1]


@pytest.mark.parametrize("name", [*CONTROLS, *CONTROLS.values()])
def test_direct_recipe_rejects_arguments_before_cuda_or_trainer(monkeypatch, name):
    import torch

    import titaninfra
    import titaninfra.rl as rl

    forbidden = Mock(side_effect=AssertionError("unexpected device probe or training"))
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", forbidden)
    monkeypatch.setattr(rl, "RLTrainer", forbidden)
    monkeypatch.setattr(sys, "argv", [name, "--lr=-1"])
    with pytest.raises(SystemExit, match="accepts no script arguments"):
        runpy.run_path(str(RECIPES / f"{name}.py"), run_name="__main__")
    forbidden.assert_not_called()


@pytest.fixture
def launch(tmp_path):
    # Stub both executables and all hardware/network probes. Never contact a real store.
    for name in ("torchrun", "python3"):
        stub = tmp_path / name
        stub.write_text(
            "#!/bin/sh\n"
            f"echo executable={name}\n"
            'echo "proof=${TITANINFRA_ADMITTED_PLAN-unset},${TITANINFRA_ELASTIC_OWNER-unset},'
            '${TITANINFRA_ELASTIC_EPOCH-unset},${TITANINFRA_ELASTIC_GENERATION-unset},${TITANINFRA_ELASTIC_BINDING-unset}"\n'
            'echo "import=$PYTHONPATH"\n'
            'echo "grant=$NPROC_PER_NODE"\n'
            'echo "visible=$CUDA_VISIBLE_DEVICES alloc=$PYTORCH_CUDA_ALLOC_CONF"\n'
            'echo "hub=$HF_HUB_CACHE ranks=$RANK,$WORLD_SIZE,$MASTER_ADDR,$MASTER_PORT,$TORCHELASTIC_RUN_ID"\n'
            'printf "%s\\n" "$@"\n'
        )
        stub.chmod(0o755)
    for name in ("ss", "nc", "ibstat", "show_gids", "rm", "pkill"):
        probe = tmp_path / name
        probe.write_text("#!/bin/sh\nexit 1\n")
        probe.chmod(0o755)

    def capture(*args, **env):
        env = dict(
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            HOME=str(tmp_path),
            LOCAL_CACHE_ROOT=str(tmp_path / "cache"),
            TITANINFRA_ADMITTED_PLAN="stale",
            TITANINFRA_ELASTIC_OWNER="stale",
            TITANINFRA_ELASTIC_EPOCH="stale",
            TITANINFRA_ELASTIC_GENERATION="9",
            TITANINFRA_ELASTIC_BINDING="stale",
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
    assert {"executable=torchrun", "--rdzv-backend=c10d", f"import={ROOT}", f"--nproc_per_node={workers}"} <= set(lines)
    assert "proof=unset,unset,unset,unset,unset" in lines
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
    assert "grant=4" in lines
    assert "hub=/shared/hf/hub ranks=,,,," in lines
    assert "proof=unset,unset,unset,unset,unset" in lines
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
    assert "proof=unset,unset,unset,unset,unset" in result.stdout.splitlines()
    assert {
        "executable=torchrun",
        "--rdzv-backend=static",
        "--nnodes=3",
        "--node-rank=2",
        "--master-port=31234",
    } <= set(result.stdout.splitlines())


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


@pytest.mark.parametrize(
    "env,field",
    [
        ({"ELASTIC": "2", "NNODES": "2", "MASTER_ADDR": "leader"}, "ELASTIC"),
        ({"ELASTIC": ""}, "ELASTIC"),
        ({"DEBUG": "01"}, "DEBUG"),
        ({"CLEANUP_STALE": "false"}, "CLEANUP_STALE"),
        ({"DEBUG": "1"}, "TORCHRUN_LOG_DIR"),
    ],
)
def test_bad_flags_fail_before_cache_setup(launch, tmp_path, env, field):
    result = launch("recipes/inkling2_mini/sft.py", **env)
    assert result.returncode != 0 and field in result.stderr
    assert "executable=" not in result.stdout and not (tmp_path / "cache").exists()


@pytest.mark.parametrize("name", [*CONTROLS, *CONTROLS.values()])
def test_mini_rejects_script_arguments_before_launch(launch, tmp_path, name):
    path = RECIPES / f"{name}.py"
    alias = tmp_path / "alias.py"
    alias.symlink_to(path)
    prefix = ["--controller"] if name in {"grpo", CONTROLS["grpo"]} else []
    for target in (path.relative_to(ROOT), alias):
        result = launch(*prefix, str(target), "--lr=-1")
        assert result.returncode != 0 and "accepts no script arguments" in result.stderr
        assert "executable=" not in result.stdout and not (tmp_path / "cache").exists()


@pytest.mark.parametrize("prefix", [[], ["--controller"]])
def test_custom_script_with_same_name_keeps_all_arguments(launch, tmp_path, prefix):
    script = tmp_path / "sft.py"
    script.touch()
    args = [str(script), "--note", "one argument", "--lr=0.02"]
    result = launch(*prefix, *args)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-len(args) :] == args
