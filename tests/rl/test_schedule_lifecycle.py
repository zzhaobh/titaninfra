"""Replay the same actions and ordered routing evidence at the five driver boundaries."""

import base64
import json
from collections import deque
from dataclasses import replace

import numpy as np
import pytest

from tests.rl import test_rl_trainer as driver
from tests.rl.test_async_group_driver import GroupRuntime
from tests.rl.test_driver_lifecycle import _attempt
from tests.rl.test_training_samples import _artifact
from titaninfra.config import AsyncConfig, ExpertReplayConfig, LoggingConfig, RLDiagnosticsConfig
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.scheduling.async_controller import AsyncStepResult
from titaninfra.rl.scheduling.controller import RunState


class _FIFO(driver._FakeRuntime):
    def __init__(self, results, initial_state):
        super().__init__(results, initial_state=initial_state)
        self.pending = deque()

    @property
    def in_flight_count(self):
        return len(self.pending)

    def submit_step(self, samples):
        self.pending.append(samples)

    def commit_next(self):
        return self.run_step(self.pending.popleft())

    def aclose(self):
        self.pending.clear()


def _fixed_groups(samples, version, *, empty):
    # Keep actions independent of how early the schedule requested the final rollout.
    source = driver._FakeRuntime([], reward_pattern=lambda _, __, i: float(i == 0 and not empty))
    for group in source._build_groups(samples, version, "fixed"):
        pos = int(group.sample_id.rsplit("-", 1)[1])
        siblings = []
        for i, rollout in enumerate(group.rollouts):
            turn, = rollout.turns
            routes = np.arange(5 * 27 * 6, dtype=np.uint8).reshape(5, 27, 6)
            artifact = _artifact((routes + 2 * pos + i) % 64)
            action = replace(turn.completion, token_ids=(41, pos, i), routed_experts=artifact)
            siblings.append(replace(rollout, turns=(replace(turn, completion=action),)))
        yield replace(group, group_id=f"fixed-{pos}", rollouts=tuple(siblings))


@pytest.mark.parametrize("mode", ["sync", "pipeline", "age1", "async", "groups"])
@pytest.mark.parametrize("failed", [False, True], ids=["saved", "failed"])
def test_resumed_fixed_actions_after_empty_draw(tmp_path, mode, failed):
    state = {
        "policy_version": 1, "step_serial": 1, "data_cursor": 2,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }
    recipe = driver._make_config
    options = {}
    if mode == "pipeline":
        recipe = driver._pipeline_config
    elif mode == "age1":
        recipe = driver._age1_config
    elif mode == "async":
        options["schedule"] = AsyncConfig()
    elif mode == "groups":
        options["schedule"] = AsyncConfig(group_mode=True, max_policy_age=0, stale_policy="drop")
    logging = LoggingConfig(rl=RLDiagnosticsConfig(record_rollouts=True))
    config = recipe(
        tmp_path, train=driver._train(tmp_path, steps=3, logging=logging),
        algorithm=driver._algorithm(expert_replay=ExpertReplayConfig(record_artifacts=True),
                                    off_policy_correction="ppo_clip"),
        **options,
    )
    results = []
    ages = [None] * 3 if mode == "sync" else [0, 0, int(mode in ("age1", "async"))]
    for index, age in enumerate(ages):
        positions = (2 * index + 2, 2 * index + 3)
        samples = tuple(driver._ITERABLE_DATASET[pos] for pos in positions)
        base = 2 if index == 2 else 1
        groups = tuple(_fixed_groups(samples, base - (age or 0), empty=index == 0))
        error = failed and index == 2
        updated = index > 0 and not error
        results.append(AsyncStepResult(
            RunState.FAILED if error else RunState.COMMITTED, base + int(updated),
            4 if updated else 0, 0 if updated else 4, 0, updated, "publish fault" if error else None,
            policy_age=age, source_positions=positions, rollout_groups=groups,
            # A failed publication follows rollout resolution, whose metrics certify the raw evidence.
            rollout_metrics=summarize_rollout_groups(groups),
            trained_version=base + 1 if index else None,
            published_version=base + 1 if updated else None, checkpoint_saved=updated,
        ))
    if mode == "groups":
        runtime = GroupRuntime([(2, False, False, r.source_positions, r) for r in results], initial_state=state)
    elif mode == "async":
        runtime = _FIFO(results, state)
    elif mode in ("pipeline", "age1"):
        runtime = driver._FakePipelineRuntime(results, initial_state=state)
    else:
        runtime = driver._FakeRuntime(results, initial_state=state)

    if failed:
        with pytest.raises(RuntimeError, match="publish fault"):
            driver._run_trainer(config, runtime)
    else:
        result, _ = driver._run_trainer(config, runtime)
        assert result.steps == 2
    root = _attempt(config)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = manifest["step_results"]
    assert [row["index"] for row in rows] == [1, 2, 3]
    assert [row.get("policy_age") for row in rows] == ages
    assert [row["sample_ids"] for row in rows] == [[f"arith-0-{i}", f"arith-0-{i+1}"] for i in (2, 4, 6)]
    assert [row["optimizer_updated"] for row in rows] == [False, True, not failed]
    assert manifest["failures"] == ([{"index": 3, "error": "publish fault"}] if failed else [])
    assert manifest["totals"] == {"accepted": 8 if failed else 12, "excluded": 8 if failed else 4, "pending": 0}
    assert manifest["trained_version"] == 3
    assert manifest["final_policy_version"] == manifest["published_version"] == (2 if failed else 3)
    assert manifest["last_durable_checkpoint"] == manifest["published_version"]
    assert runtime.close_calls == 1
    lines = (root / "rollouts.jsonl").read_text().splitlines()
    actions = [turn.completion for r in results for g in r.rollout_groups for s in g.rollouts for turn in s.turns]
    assert len(actions) == 12
    for line, action in zip(lines, actions, strict=True):
        entry = json.loads(line)
        assert entry["completion_token_ids"] == list(action.token_ids)
        assert entry["policy_version"] == action.policy_version
        assert base64.b64decode(entry["routed_experts"]) == action.routed_experts.data
