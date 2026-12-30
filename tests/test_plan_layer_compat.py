"""Plan inspection stays optional and does not extend the version-2 launch record."""

import os
import subprocess
import sys
from pathlib import Path

from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, preflight
from titaninfra.planning.admission import bind_report
from titaninfra.planning.plan import Candidate, canonical, digest


def test_mini_recipes_plan_without_a_plan_file_or_runtime_imports():
    script = """
import sys

blocked = {
    "torch", "torchtitan", "monarch", "vllm", "torchstore", "titaninfra.engine",
    "titaninfra.rl", "titaninfra.rl.services", "titaninfra.rl.backends", "titaninfra.rl.trainer",
}
class Block:
    def find_spec(self, fullname, path, target=None):
        if fullname in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())

from recipes.inkling2_mini import pretrain, sft
from titaninfra.config import MTPConfig, preflight
from titaninfra.planning.admission import bind_launch

for recipe in (pretrain, sft):
    assert "mtp" not in recipe.train.model_dump()
    enabled = recipe.train.model_copy(update={"mtp": MTPConfig(raw_model_path="/unused/draft")})
    for train in (recipe.train, enabled):
        assert bind_launch(model=recipe.model, train=train, world_size=8) is None
        plan = preflight(model=recipe.model, train=train, cluster=recipe.cluster)
        before = plan.to_json()
        assert plan.explain(model=recipe.model, train=train).rl_batch is None
        assert plan.to_json() == before

# GRPO imports the lightweight reward and rollout types.
blocked.remove("titaninfra.rl")
from recipes.inkling2_mini import grpo
assert bind_launch(rl=grpo.config) is None
plan = preflight(rl=grpo.config, cluster=grpo.cluster)
assert plan.explain(rl=grpo.config).rl_batch.update_target == "fixed_draw"
"""
    env = {key: value for key, value in os.environ.items() if not key.startswith("TITANINFRA_")}
    subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=Path(__file__).resolve().parents[1], env=env, check=True, timeout=30
    )


def test_v2_fixed_draw_rebinds_the_original_positional_candidate(tmp_path, monkeypatch):
    rl = _make_config()
    cluster = ClusterConfig(gpus_per_node=3)
    plan = preflight(rl=rl, cluster=cluster)
    c = plan.require_valid()
    old = Candidate(c.nodes, c.allocation, c.mesh, c.execution, c.inputs, c.checks, c.shapes, c.costs, c.recovery)
    row = old._report()
    assert row.keys() == {"nodes", "allocation", "mesh", "execution", "inputs", "checks", "shapes", "costs", "recovery"}
    assert {"update_target", "draw_limit"}.isdisjoint(row["inputs"])
    assert "lora" not in row["shapes"]
    assert "environment_device_ids" not in row["allocation"]
    payload = {
        "version": 2,
        "workload": "rl",
        "cluster": cluster.model_dump(mode="json"),
        "recipe_sha256": digest(rl.model_dump(mode="json")),
        "candidates": [row],
        "valid_node_counts": [1],
        "invalid_node_counts": [],
    }
    path = tmp_path / "v2.json"
    path.write_text(canonical({**payload, "sha256": digest(payload)}))
    assert plan.to_json() == path.read_text()
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", "3")
    rebound, sha = bind_report(rl=rl)
    assert sha == digest(payload) and rebound == old
    assert rebound.inputs.update_target == "fixed_draw"
