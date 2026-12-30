"""Mini Base's finite screen binds a draw budget and an ordered training manifest."""

import json

import pytest

from recipes.inkling2_mini.grpo import geometry3k_config
from tests.rl.test_geometry3k_split import _single_shard, _synthetic_rows
from titaninfra.config import ClusterConfig, RLConfig, preflight
from titaninfra.config.task_pair import screened_draw_ids
from titaninfra.planning.admission import bind_report
from titaninfra.planning.inputs import RLInputPlan, plan_inputs
from titaninfra.planning.plan import digest
from titaninfra.rl.task_pair import resolve_task_pair, verify_task_pair


def _recipe(root, ids):
    recipe = geometry3k_config(path=str(root), train_ids=ids, output=str(root / "output"))
    return RLConfig.model_validate_json(recipe.model_dump_json())


def test_full_screen_preserves_order_and_fixed_draw_across_admission(tmp_path, monkeypatch):
    calls, shard = _single_shard(tmp_path, monkeypatch, "train", _synthetic_rows("train"))
    ids = [f"geometry3k:train:{i}" for i in reversed(range(80))]
    recipe = _recipe(tmp_path, ids)
    monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
    cluster = ClusterConfig(gpus_per_node=8)
    direct = plan_inputs(recipe.model, recipe.train, dp=None, rl=recipe)
    plan = preflight(rl=recipe, cluster=cluster)
    trace = plan.explain(rl=recipe)
    assert calls == []
    pair = resolve_task_pair(recipe)
    assert pair.content["sample_ids"] == ids == list(screened_draw_ids(recipe))
    assert pair.content["splits"]["train"]["sha256"] == shard
    assert calls == ["train"]

    path = tmp_path / "plan.json"
    path.write_text(plan.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    admitted, _ = bind_report(rl=recipe)
    inputs = admitted.inputs
    assert isinstance(inputs, RLInputPlan)
    assert inputs == direct == plan.require_valid().inputs
    assert inputs.update_target == trace.rl_batch.update_target == "fixed_draw"
    assert (inputs.prompt_groups, inputs.group_size, inputs.rollout_slots) == (4, 4, 16)
    assert (inputs.max_candidate_groups, inputs.max_candidate_requests) == (4, 16)
    assert inputs.draw_limit == trace.rl_batch.draw_limit == recipe.train.steps == 20
    assert inputs.draw_limit * inputs.max_candidate_requests == 320
    assert trace.rl_batch.optimizer_steps is trace.rl_batch.effective_loss_tokens is None
    assert trace.rl_execution.denominator == "global_eligible_action_tokens"
    assert inputs.nonempty_update_groups is inputs.rows_per_step is None

    # Swapping the last two IDs keeps all capacity fields identical. Both
    # independent guards must still reject the earlier order.
    reordered = _recipe(tmp_path, ids[:-2] + ids[-2:][::-1])
    assert preflight(rl=reordered, cluster=cluster).require_valid().inputs == inputs
    with pytest.raises(ValueError, match="plan is stale"):
        bind_report(rl=reordered)
    with pytest.raises(ValueError, match="task pair digest mismatch"):
        verify_task_pair(reordered, pair.digest)
    assert calls == ["train", "train"]

    # A self-consistent transport checksum cannot authorize an 8x2 layout
    # or a different admission rule while retaining the recipe fingerprint.
    for edit in ({"prompt_groups": 8, "group_size": 2, "max_candidate_groups": 8}, {"update_target": "bounded_refill"}):
        payload = json.loads(plan.to_json())
        payload.pop("sha256")
        payload["candidates"][0]["inputs"].update(edit)
        path.write_text(json.dumps({**payload, "sha256": digest(payload)}))
        with pytest.raises(ValueError, match="Worker inputs"):
            bind_report(rl=recipe)


def test_valid_budget_cannot_authorize_a_filtered_last_question(tmp_path, monkeypatch):
    calls, _ = _single_shard(tmp_path, monkeypatch, "train", _synthetic_rows("train"))
    # The final ordinal is a duplicate of a sealed test example. Checking
    # retained membership belongs to task binding, before any prompt is read.
    ids = [f"geometry3k:train:{i}" for i in range(79)] + ["geometry3k:train:867"]
    recipe = _recipe(tmp_path, ids)
    plan = preflight(rl=recipe, cluster=ClusterConfig(gpus_per_node=8))
    assert plan.require_valid().inputs.draw_limit == 20
    with pytest.raises(ValueError, match="retained Geometry3K training sample IDs"):
        resolve_task_pair(recipe)
    assert calls == []
