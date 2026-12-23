"""Check launcher topology and typed recipe contracts without starting GPU workers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from recipes.inkling2_mini import train
from recipes.inkling2_mini.grain_config import MINI_EXPERTS
from recipes.inkling2_mini.grpo_config import build_grpo
from recipes.inkling2_mini.pretrain_config import build_pretrain
from recipes.inkling2_mini.sft_config import build_sft

LAUNCHER = Path(__file__).resolve().parents[1] / "recipes/inkling2_mini/run.sh"


@pytest.fixture
def launch(tmp_path):
    # Exercise the project launcher up to exec. Never touch host caches,
    # GPUs, other training processes, or a real rendezvous endpoint.
    stub = tmp_path / "torchrun"
    stub.write_text(
        "#!/bin/sh\n"
        'echo "visible=$CUDA_VISIBLE_DEVICES alloc=$PYTORCH_CUDA_ALLOC_CONF cleanup=$CLEANUP_STALE"\n'
        'echo "allocated=$RECIPE_GPUS_PER_NODE"\n'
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
            CUDA_VISIBLE_DEVICES="0,1,2,3",
            **env,
        )
        return subprocess.run(["bash", str(LAUNCHER), *args], env=env, text=True, capture_output=True)

    return capture


@pytest.mark.parametrize("stage,workers", [("pretrain", 4), ("sft", 4), ("vision-sft", 4), ("grpo", 1)])
def test_torchrun_topology_and_check_isolation(launch, stage, workers):
    for action in ("check", "train"):
        args = [stage, action, "--ep", "4"]
        if action == "train":
            args += ["--output", "path with spaces"]
        result = launch(*args, NPROC_PER_NODE="4")
        assert result.returncode == 0, result.stderr
        output = result.stdout.splitlines()
        visible = "" if action == "check" else "0,1,2,3"
        assert f"visible={visible} alloc=expandable_segments:True cleanup=0" in output
        assert f"--nproc_per_node={workers}" in output
        assert output[-len(args) - 1 :] == ["recipes/inkling2_mini/train.py", *args]
        if stage == "grpo":
            assert "allocated=4" in output


@pytest.mark.parametrize("stage", ["pretrain", "sft", "vision-sft"])
@pytest.mark.parametrize("rows", [-1, 24])
def test_offline_plan_matches_live_mesh_and_grain_budget(stage, rows, launch, monkeypatch, tmp_path):
    from titaninfra.data.grain_plan import bind_target
    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS

    # No rendezvous address, weights, dataset or JOB_ID. torchrun is stubbed
    # and would produce non-JSON output if the planner accidentally called it.
    result = launch(
        stage, "plan", "--seq-len", "4096", "--global-batch-size", str(rows), NNODES="2:4", NPROC_PER_NODE="6"
    )
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert MINI_EXPERTS == MODEL_FLAVORS["Mini"].num_experts
    assert [item["pods"] for item in plan["fresh_starts"]] == [2, 3, 4]
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "6")
    for item in plan["fresh_starts"]:
        dp = item["pods"] * 6
        monkeypatch.setenv("WORLD_SIZE", str(dp))
        opts = dict(
            hf="hf",
            data="data",
            output=tmp_path,
            ep=None,
            resume_step=None,
            check=False,
            seq_len=4096,
            global_batch_size=rows,
        )
        if stage == "pretrain":
            model, cfg, _ = build_pretrain(**opts)
        else:
            model, cfg, _ = build_sft(mode=stage, trim=False, **opts)
        target = bind_target(cfg.seq_len, cfg.global_batch_size, dp=dp, local_batch_size=cfg.local_batch_size)
        assert plan["budget_policy"] == cfg.grain_budget_policy
        assert (item["dp_shard"], item["dp_replicate"], item["ep"]) == (model.dp_shard, model.dp_replicate, model.ep)
        assert item["target_inputs_per_step"] == target
        assert item["target_inputs_total"] == target * cfg.steps
    assert not (tmp_path / "cache").exists()


def test_reject_invalid_intermediate_mesh_at_plan_and_launch(launch, monkeypatch):
    # Sixteen divides both 2x8 and 4x8, but not 3x8.
    result = launch("pretrain", "plan", "--dp-shard", "16", NNODES="2:4", NPROC_PER_NODE="8")
    assert result.returncode == 2 and "WORLD_SIZE=24" in result.stderr
    monkeypatch.setenv("RECIPE_NODE_RANGE", "2:4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(sys, "argv", ["train", "sft", "train", "--dp-shard", "16", "--output", "new"])
    with pytest.raises(SystemExit):
        train.parse_args()


def test_pretrain_uses_finite_text_and_full_state_resume(monkeypatch, tmp_path):
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    options = dict(hf="hf", data="text.jsonl", output=tmp_path / "fresh", ep=None, check=False)
    model, cfg, (stream,) = build_pretrain(**options, resume_step=None)
    assert (model.dp_shard, model.dp_replicate, model.ep) == (8, 2, 8)
    assert (cfg.initial_load_path, cfg.initial_load_in_hf) == ("hf", True)
    assert (stream.data_type, stream.pack_strategy.value, stream.add_bos_eos) == ("text", "hard_truncate", True)
    assert (cfg.grain_budget_policy, cfg.grain_end_policy) == ("exact", "strict")
    assert cfg.freeze_params is None and cfg.grain_trim_alignment is None
    assert (cfg.steps, cfg.warmup_steps, cfg.lr) == (20, 5, 1e-5)
    step = tmp_path / "step-10"
    step.mkdir()
    (step / ".metadata").touch()
    _, resumed, _ = build_pretrain(**options, resume_step=step)
    assert resumed.initial_load_path == str(step)
    assert resumed.initial_load_in_hf is False and resumed.initial_load_model_only is False
    assert resumed.steps == cfg.steps and resumed.layer_lr_overrides == cfg.layer_lr_overrides


def test_help_and_misplaced_action_never_launch_workers(launch, tmp_path):
    help_result = launch("vision-sft", "--help")
    assert help_result.returncode == 0 and "--seq-len" in help_result.stdout
    misplaced = launch("sft", "--ep", "4", "check", NPROC_PER_NODE="4")
    assert misplaced.returncode == 2 and "before all options" in misplaced.stderr
    assert not (tmp_path / "cache").exists()


def test_elastic_rejoin_accepts_a_live_rendezvous_store(launch, tmp_path):
    (tmp_path / "ss").write_text("#!/bin/sh\necho 'LISTEN 0 128 *:29400 *:*'\n")
    env = dict(PET_MASTER_ADDR="leader", PET_NPROC_PER_NODE="4", JOB_ID="trial")
    joined = launch("sft", "check", PET_NNODES="2:4", **env)
    assert joined.returncode == 0 and "--rdzv-endpoint=leader:29400" in joined.stdout
    occupied = launch("sft", "check", PET_NNODES="2", PET_NODE_RANK="0", **env)
    assert occupied.returncode != 0 and "already in use" in occupied.stdout


def test_pod_environment_and_rendezvous(launch):
    static = launch(
        "sft",
        "check",
        WORLD_SIZE="3",
        RANK="2",
        MASTER_ADDR="leader",
        MASTER_PORT="31234",
        NPROC_PER_NODE="4",
        ELASTIC="0",
    )
    assert static.returncode == 0, static.stderr
    assert {"--nnodes=3", "--node-rank=2", "--master-port=31234"} <= set(static.stdout.splitlines())
    elastic = launch(
        "vision-sft",
        "check",
        PET_NNODES="2:5",
        PET_MASTER_ADDR="leader",
        PET_NPROC_PER_NODE="4",
        JOB_ID="trial",
        RDZV_PORT="30088",
    )
    assert elastic.returncode == 0, elastic.stderr
    assert {"--nnodes=2:5", "--rdzv-id=trial", "--rdzv-endpoint=leader:30088"} <= set(elastic.stdout.splitlines())
    assert launch("sft", "check", NNODES="2", NODE_RANK="0").returncode != 0
    assert launch("sft", "check", NNODES="2:5", MASTER_ADDR="leader").returncode != 0
    assert launch("sft", "train", LOCAL_RANK="0").returncode != 0
    assert launch("grpo", "train", NNODES="2", NODE_RANK="0", MASTER_ADDR="leader", NPROC_PER_NODE="4").returncode != 0


@pytest.mark.parametrize("world,local", [(4, 4), (12, 4), (16, 8), (24, 6)])
def test_auto_mesh_and_fixed_input_budget(monkeypatch, tmp_path, world, local):
    from titaninfra.data.grain_plan import bind_target

    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    opts = dict(mode="sft", hf="hf", data="data", output=tmp_path, ep=None, resume_step=None, trim=False, check=False)
    model, train_cfg, _ = build_sft(**opts)
    assert (model.dp_shard, model.dp_replicate) == (local, world // local)
    assert model.ep == (2 if local == 6 else local)
    dims = dict(dp=world, local_batch_size=train_cfg.local_batch_size)
    assert bind_target(2048, train_cfg.global_batch_size, **dims) == world * 2048
    assert bind_target(2048, train_cfg.global_batch_size, saved=16384, **dims) == 16384
    _, fixed, _ = build_sft(**opts, global_batch_size=48)
    assert fixed.global_batch_size == 48
    with pytest.raises(ValueError, match="dp_shard"):
        build_sft(**opts, dp_shard=world + 1)


@pytest.mark.parametrize("mode", ["sft", "vision-sft"])
def test_trim_preserves_sft_budget_and_supervision(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    options = dict(
        mode=mode, hf="hf", data="data", output=tmp_path, ep=4, resume_step=None, check=False, global_batch_size=8
    )
    model, full, streams = build_sft(**options, trim=False)
    _, trimmed, other_streams = build_sft(**options, trim=True)
    assert (model.ep, model.dp_shard, model.dp_replicate) == (4, 4, 2)
    assert streams == other_streams
    assert (streams[0].resolution_policy is not None) == (mode == "vision-sft")
    assert "vision_encoder" in full.freeze_params
    assert full.steps == 15 and full.global_batch_size * full.seq_len == 16384
    settings = trimmed.model_dump()
    assert settings.pop("grain_trim_alignment") == 128
    assert settings == full.model_dump()


def test_grpo_scaling_and_full_state_resume(tmp_path):
    opts = dict(output=tmp_path, gpus=8, ep=None, long_context=False, saturated=False, resume_step=None)
    cfg = build_grpo(**opts, record_routes=True)
    assert cfg.train.global_batch_size == 16
    assert cfg.algorithm.expert_replay.enabled and cfg.algorithm.expert_replay.record_artifacts
    assert cfg.generator.max_model_len == cfg.train.seq_len == 8192
    assert cfg.rollout.max_response_tokens == 4096
    small = build_grpo(**(opts | {"gpus": 4}), steps=4)
    assert small.train.global_batch_size == 8 and small.resources.trainer_gpus == 4
    step = tmp_path / "source" / "step-10"
    cfg = build_grpo(
        output=tmp_path / "new", gpus=8, ep=4, long_context=True, saturated=True, resume_step=step, steps=100
    )
    assert (cfg.model.dp_shard, cfg.model.dp_replicate) == (4, 2)
    assert cfg.train.steps == 100 and cfg.train.resume_from == str(step)
    assert cfg.train.global_batch_size == 128 and cfg.resources.trainer_gpus == 8
    assert cfg.generator.max_model_len == cfg.train.seq_len == 32768
    assert cfg.environment.dataset_kwargs["max_samples"] == 4000
    assert cfg.algorithm.expert_replay.enabled and not cfg.algorithm.expert_replay.record_artifacts


def test_resume_rejects_checkpoint_root_and_missing_rl_state(monkeypatch, tmp_path):
    step = tmp_path / "step-1"
    step.mkdir()
    (step / ".metadata").touch()
    for source in (tmp_path, step):
        argv = ["train", "grpo", "train", "--output", "new", "--resume-step", str(source)]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            train.parse_args()
    (step / "rl_state.json").touch()
    assert train.parse_args().resume_step == step.resolve()


def test_elastic_rejoin_keeps_receipt_and_refuses_config_drift(monkeypatch, tmp_path):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("JOB_ID", "job-a")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job-a")
    monkeypatch.setattr(sys, "argv", ["train", "sft", "train", "--output", str(tmp_path / "new")])
    args = train.parse_args()
    train.start_run(args, {"model": {"dp_replicate": 1, "ep": 4}})
    original = (args.output / "recipe.json").read_bytes()
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    train.start_run(args, {"model": {"dp_replicate": 2, "ep": 4}})
    assert (args.output / "recipe.json").read_bytes() == original
    with pytest.raises(ValueError, match="changed"):
        train.start_run(args, {"model": {"dp_replicate": 2, "ep": 2}})
    monkeypatch.setenv("JOB_ID", "job-b")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job-b")
    with pytest.raises(ValueError, match="changed"):
        train.start_run(args, {"model": {"dp_replicate": 1, "ep": 4}})


def test_refuse_existing_output_and_duplicate_controllers(monkeypatch, tmp_path):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(sys, "argv", ["train", "grpo", "train", "--output", str(tmp_path)])
    with pytest.raises(ValueError, match="Expected 1 torchrun"):
        train.main()
    with pytest.raises(FileExistsError):
        train.start_run(train.parse_args(), {})
    assert not (tmp_path / "recipe.json").exists()
