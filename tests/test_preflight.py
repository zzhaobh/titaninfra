"""The scheduler checks every offered size without sampling launch state."""

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, ColocatedGPUConfig, DisjointGPUConfig, StreamConfig, preflight
from titaninfra.planning.admission import admit, bind_grain_target, bind_launch


def _sweep(**updates):
    model = make_test_model_config(
        name="inkling2_loop/Mini",
        dp_replicate=2,
        dp_shard=-1,
        ep=8,
        ac_mode="full",
        attn_mask_type="block_causal",
        freeze_expert_bias=True,
    )
    train = make_test_train_config(
        data_loading="streaming",
        global_batch_size=192,
        optimizer={"state_dtype": "bf16"},
        chunked_loss=True,
        loss_num_chunks=8,
    )
    cluster = ClusterConfig(nodes=2, gpus_per_node=8)
    return dict(model=model, train=train, cluster=cluster, node_counts=range(1, 9)) | updates


def test_elastic_mesh_holes_are_deterministic_and_preserve_auto_fields(monkeypatch):
    recipe = _sweep()
    model = recipe["model"]
    before = model.model_dump_json(), model.model_fields_set.copy()
    monkeypatch.setenv("WORLD_SIZE", "103")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "11")
    plan = preflight(**recipe)
    assert plan.valid_node_counts == (2, 4, 6, 8)
    assert plan.invalid_node_counts == (1, 3, 5, 7)
    with pytest.raises(ValueError, match="nodes=3.*dp_shard=12.*ep=8"):
        plan.require_valid(3)
    assert plan.require_valid().mesh.dp_shard == 8
    assert plan.require_valid(6).mesh.edp_shard == 3
    assert plan.require_valid(6).inputs.token_target == 192 * recipe["train"].seq_len
    assert plan.require_valid(2).mesh.groups("ep") == (tuple(range(8)), tuple(range(8, 16)))
    assert plan.require_valid(2).mesh.groups("dp_replicate") == tuple((i, i + 8) for i in range(8))
    assert plan.require_valid(2).pending
    with pytest.raises(FrozenInstanceError):
        plan.require_valid(2).mesh.dp = 2
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert plan.to_json() == preflight(**(recipe | {"node_counts": reversed(range(1, 9))})).to_json()
    assert (model.model_dump_json(), model.model_fields_set) == before
    assert model.dp_shard == -1
    assert json.loads(plan.to_json())["valid_node_counts"] == [2, 4, 6, 8]


@pytest.mark.parametrize("nodes", [[], [True], [1, 1.5], [-1], ["2"]])
def test_bad_candidates(nodes):
    with pytest.raises(ValueError, match="node_counts"):
        preflight(**_sweep(node_counts=nodes))


@pytest.mark.parametrize("value", [0, -1, True, 2.0, "1"])
def test_cluster_counts_are_strict(value):
    with pytest.raises(ValueError, match="gpus_per_node"):
        ClusterConfig(gpus_per_node=value)


@pytest.mark.parametrize("legacy", [False, True], ids=["grain-records", "legacy-rows"])
def test_mesh_valid_but_batch_rejected_and_no_valid_sizes(tmp_path, legacy):
    if legacy:
        train = make_test_train_config(data_loading="full_preload", global_batch_size=4)
        plan = preflight(**_sweep(train=train))
    else:
        # Fixed record batches must fill whole waves. Packed token targets need not.
        stream = StreamConfig(
            stream_id="chat", local="chat.jsonl", data_type="messages", pack_strategy="no_pack", choose=128,
        )
        train = make_test_train_config(global_batch_size=4, grain_budget_policy="cumulative")
        recipe = _sweep(model=make_test_model_config(name="qwen3/8B"), train=train, streams=[stream])
        plan = preflight(**recipe)
        valid = train.model_copy(update={"global_batch_size": 32})
        assert preflight(**(recipe | {"train": valid})).valid_node_counts == (1, 2, 4)
    assert not plan.valid_node_counts
    assert plan.candidates[1].mesh.dp == 16
    with pytest.raises(ValueError, match="global_batch_size"):
        plan.require_valid()
    path = tmp_path / "empty.json"
    path.write_text(plan.to_json())
    with pytest.raises(ValueError, match="empty"):
        admit(path, nodes="2", gpus_per_node=8)


@pytest.mark.parametrize(
    "decoder,options,reason",
    [
        (
            {"name": "qwen3_5/0.8B", "attn_mask_type": "block_causal"},
            {},
            "hybrid vision requires routed block-causal Flex",
        ),
        (
            {"name": "qwen3/0.6B", "tp": 2},
            {"optimizer": {"layer_lr_overrides": {"layers.0": 0.5}}},
            "layer_lr_overrides",
        ),
        (
            {"name": "qwen3/0.6B"},
            {"grain_trim_alignment": 256, "chunked_loss": True, "loss_num_chunks": 8},
            "grain_trim_alignment",
        ),
    ],
)
def test_grain_decoder_rejections_keep_mesh_evidence_and_block_admission(tmp_path, decoder, options, reason):
    model = make_test_model_config(**decoder)
    cluster = ClusterConfig(gpus_per_node=2 * model.tp)
    train = make_test_train_config(data_loading="streaming", **options)
    plan = preflight(model=model, train=train, cluster=cluster, node_counts=(1, 2))
    assert plan.valid_node_counts == () and plan.invalid_node_counts == (1, 2)
    assert [c.mesh.dp for c in plan.candidates] == [2, 4]
    with pytest.raises(ValueError, match=reason):
        plan.require_valid()
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    with pytest.raises(ValueError, match="empty"):
        admit(path, nodes="1:2", gpus_per_node=cluster.gpus_per_node)
    # A dense hybrid vision decoder has no routed Grain path even without overrides.
    ordinary = make_test_train_config() if options else make_test_train_config(data_loading="full_preload")
    assert preflight(model=model, train=ordinary, cluster=cluster).require_valid().mesh.dp == 2


def test_grain_attention_fails_before_runtime_setup(monkeypatch):
    from titaninfra.engine import pretrain

    model = make_test_model_config(name="qwen3/0.6B", attn_backend="varlen")
    train = make_test_train_config(data_loading="streaming")
    cluster = ClusterConfig(gpus_per_node=1)
    packed = model.model_copy(update={"attn_mask_type": "block_causal"})
    assert preflight(model=packed, train=train, cluster=cluster).require_valid().inputs.kind == "grain"
    plan = preflight(model=model, train=train, cluster=cluster)
    monkeypatch.setattr(pretrain, "check_grain_runtime", lambda: pytest.fail("ran runtime setup"))
    with pytest.raises(ValueError, match="block_causal"):
        plan.require_valid()
    with pytest.raises(ValueError, match="block_causal"):
        pretrain.run_train(model, train, [])


def test_explicit_shard_and_mesh_eligibility_are_independent():
    recipe = _sweep()
    recipe["model"] = recipe["model"].model_copy(update={"dp_shard": 8})
    plan = preflight(**recipe)
    assert plan.valid_node_counts == (2,)
    assert not plan.candidates[3].valid
    assert recipe["model"].dp_shard == 8


@pytest.mark.parametrize(
    ("resources", "trainer_ids", "generator_ids"),
    [
        (ColocatedGPUConfig(gpus=8), tuple(range(8)), tuple(range(8))),
        (ColocatedGPUConfig(gpus=8, trainer_gpus=4), tuple(range(4)), tuple(range(8))),
        (DisjointGPUConfig(trainer_gpus=4, generator_gpus=4), tuple(range(4)), tuple(range(4, 8))),
        (DisjointGPUConfig(trainer_gpus=2, generator_gpus=6), (0, 1), tuple(range(2, 8))),
        (DisjointGPUConfig(trainer_gpus=2, generator_gpus=1, device_ids=("6", "3", "2")), (6, 3), (2,)),
    ],
)
def test_rl_uses_only_assigned_trainer_slots(monkeypatch, resources, trainer_ids, generator_ids):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = _make_config(resources=resources).model_copy(update={"model": {"ep": 2}})
    cluster = ClusterConfig(gpus_per_node=8)
    report = preflight(rl=config, cluster=cluster, node_counts=[1, 2])
    c = report.require_valid()
    assert report.invalid_node_counts == (2,)
    assert c.mesh.dp_shard == len(trainer_ids)
    assert c.allocation.trainer_device_ids == trainer_ids
    assert c.allocation.generator_device_ids == generator_ids
    assert c.allocation.allocated_gpu_count == len(set(trainer_ids + generator_ids))
    assert c.inputs.kind == "rl" and config.train.receives_rollouts
    assert c.inputs.rollout_slots == config.algorithm.group_size * config.algorithm.num_prompts_per_step
    with pytest.raises(ValueError, match="full rl=RLConfig"):
        preflight(model=config.model, train=config.train, cluster=cluster)
    assert c.allocation.physical_schedule == config.physical_schedule.value
    with pytest.raises(ValueError, match="resources.device_ids"):
        preflight(rl=config, cluster=ClusterConfig(gpus_per_node=2)).require_valid()
    with pytest.raises(ValueError, match="Omit model"):
        preflight(rl=config, model=config.model, cluster=cluster)


def test_scheduler_rejects_uncovered_middle_wrong_mode_and_stale_recipe(tmp_path, monkeypatch):
    recipe = _sweep()
    plan = preflight(**recipe)
    path = tmp_path / "allocation.json"
    path.write_text(plan.to_json())
    admit(path, nodes="2", gpus_per_node=8)
    with pytest.raises(ValueError, match="nodes=3"):
        admit(path, nodes="2:4", gpus_per_node=8)
    with pytest.raises(ValueError, match="workload"):
        admit(path, nodes="2", gpus_per_node=8, controller=True)
    with pytest.raises(ValueError, match="NPROC_PER_NODE"):
        admit(path, nodes="2", gpus_per_node=4)
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    model, train = recipe["model"], recipe["train"]
    assert bind_launch(model=model, train=train, world_size=16) == plan.require_valid(2)
    assert bind_launch(model=model, train=train, world_size=32) == plan.require_valid(4)
    with pytest.raises(ValueError, match="nodes=3"):
        bind_launch(model=model, train=train, world_size=24)
    with pytest.raises(ValueError, match="stale"):
        bind_launch(model=model, train=train.model_copy(update={"seq_len": 2048}), world_size=16)
    path.write_text(plan.to_json().replace('"valid_node_counts":[2', '"valid_node_counts":[1,2'))
    with pytest.raises(ValueError, match="checksum"):
        admit(path, nodes="1", gpus_per_node=8)


def test_scheduler_rejects_reordered_first_match_learning_rates(tmp_path, monkeypatch):
    model = make_test_model_config(name="qwen3/8B")
    rules = {r"layers\.0\.": 0.5, "attention": 0.2}
    train = make_test_train_config(optimizer={"layer_lr_overrides": rules})
    path = tmp_path / "plan.json"
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    assert plan.require_valid().inputs.kind == "grain"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert bind_launch(model=model, train=train, world_size=2).inputs.kind == "grain"
    reordered = train.model_copy(update={"optimizer": {"layer_lr_overrides": dict(reversed(list(rules.items())))}})
    with pytest.raises(ValueError, match="stale"):
        bind_launch(model=model, train=reordered, world_size=2)


def test_documented_sweep_in_a_fresh_cpu_process(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    docs = (root / "docs/en/config.md").read_text()
    example = next(block.split("```", 1)[0] for block in docs.split("```python\n")[1:] if "node_counts=range(" in block)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("WORLD_SIZE", "31")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "13")
    guard = """
import sys
class Block:
    def find_spec(self, fullname, path, target=None):
        if fullname in {
            "torch", "torchtitan", "vllm", "monarch", "titaninfra.engine", "titaninfra.rl", "titaninfra.monitoring",
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
def audit(event, args):
    if event in {"socket.connect", "subprocess.Popen", "os.mkdir"}:
        raise AssertionError(event)
sys.addaudithook(audit)
"""
    tutorials = """
import runpy
from examples.rl import math_env, qa_env
from titaninfra.config import ClusterConfig, preflight
assert math_env.build_dataset().num_samples == 16
assert qa_env.build_dataset().revision
analysis = preflight(cluster=cluster, model=model, train=train, analyze_shapes=True).require_valid()
assert analysis.shapes.layouts and len(analysis.costs.ranks) == 16 and analysis.pending
for stage, devices in (("grpo", 3), ("ppo", 4)):
    scope = runpy.run_path(f"docs/assets/kimi_vl/train_{stage}.py")
    config = scope["config"]
    assert config.algorithm.expert_replay.num_route_layers == 27
    planned = preflight(cluster=ClusterConfig(gpus_per_node=devices), rl=config)
    assert planned.require_valid().allocation.allocated_gpu_count == devices
"""
    subprocess.run([sys.executable, "-B", "-c", guard + example + tutorials], cwd=root, check=True, timeout=30)


def test_grain_automatic_sweep_pins_one_budget_and_rejects_conflicting_dcp(tmp_path, monkeypatch):
    recipe = _sweep()
    train = recipe["train"].model_copy(update={"global_batch_size": -1})
    recipe["train"] = train
    plan = preflight(**recipe)
    target = 16 * train.seq_len
    assert {c.inputs.token_target for c in plan.candidates if c.valid} == {target}
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    candidate = bind_launch(model=recipe["model"], train=train, world_size=32)
    assert bind_grain_target(candidate, recipe["model"], train, SimpleNamespace(data=None)) == target
    assert candidate.inputs.target_source == "planned"


def test_checkpoint_replay_keeps_cursor_and_rejects_earlier_metadata(tmp_path, monkeypatch):
    from tests.test_preflight_recovery import _next, _selection

    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(data_loading="streaming", seq_len=8)
    checkpoint = _selection()
    plan = preflight(
        model=model,
        train=train,
        cluster=ClusterConfig(gpus_per_node=2),
        node_counts=[1, 2],
        checkpoint=checkpoint,
        next_step=asdict(_next()),
    )
    small, large = plan.require_valid(1), plan.require_valid(2)
    assert small.inputs.token_target == large.inputs.token_target == 16
    assert small.recovery.cursor == large.recovery.cursor
    assert small.recovery.row_indices != large.recovery.row_indices
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    candidate = bind_launch(model=model, train=train, world_size=4)
    assert bind_grain_target(candidate, model, train, SimpleNamespace(**checkpoint)) == 16
    with pytest.raises(ValueError, match="expects a Grain checkpoint"):
        bind_grain_target(candidate, model, train, SimpleNamespace(data=None))


def test_shape_analysis_rejects_only_proven_storage_floor():
    recipe = _sweep(node_counts=[2], cluster=ClusterConfig(nodes=2, gpus_per_node=8, gpu_memory_gb=1))
    candidate = preflight(**recipe, analyze_shapes=True).candidates[0]
    assert not candidate.valid
    assert candidate.costs.capacity_violations
    assert candidate.shapes.num_experts == 128
    assert candidate.shapes.effective_layers == 48


@pytest.mark.parametrize("loader", ["streaming", "full_preload"])
def test_historical_mix_is_distinct_from_a_fresh_plan(loader):
    from titaninfra.config import TrainConfig

    model = make_test_model_config(name="qwen3/8B")
    fresh = make_test_train_config(data_loading=loader, seq_len=8)
    archived = TrainConfig.from_manifest(fresh.model_dump() | {"mix_unit": "loss_tokens"})
    assert archived.model_dump() == fresh.model_dump()
    options = dict(model=model, cluster=ClusterConfig(gpus_per_node=2))
    historical = preflight(train=archived, **options)
    candidate = historical.require_valid()
    assert any("loss_tokens cursor" in check.reason for check in candidate.pending)
    assert historical.recipe_sha256 != preflight(train=fresh, **options).recipe_sha256
    with pytest.raises(ValueError, match="Recipe differs"):
        historical.explain(model=model, train=fresh)
    if loader == "streaming":
        assert candidate.inputs.token_target is None and candidate.inputs.target_source is None
        assert candidate.recovery is not None and candidate.recovery.saved_target is None
    else:
        assert candidate.recovery is None


def test_historical_mix_still_requires_grain_cursor_with_a_saved_budget():
    from tests.test_preflight_recovery import _data, _seal
    from titaninfra.config import TrainConfig

    train = TrainConfig.from_manifest(make_test_train_config(seq_len=8).model_dump() | {"mix_unit": "loss_tokens"})
    options = dict(model=make_test_model_config(name="qwen3/8B"), cluster=ClusterConfig(gpus_per_node=2), train=train)
    budget_only = preflight(**options, saved_target=16).require_valid()
    assert budget_only.inputs.token_target == 16
    assert any("loss_tokens cursor" in check.reason for check in budget_only.pending)
    cursor = _data()
    with pytest.raises(ValueError, match="loss_tokens cursor"):
        preflight(**options, checkpoint=cursor).require_valid()
    cursor["mix_unit"] = cursor["planner"]["mix_unit"] = "loss_tokens"
    restored = preflight(**options, checkpoint=_seal(cursor)).require_valid()
    assert restored.recovery.step == 1
    assert not any("loss_tokens cursor" in check.reason for check in restored.pending)
