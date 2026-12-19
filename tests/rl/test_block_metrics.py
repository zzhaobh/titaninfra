import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torchtitan.rl.trainer.batcher")
from tests.rl.test_message_env import _TOOL_CALL, _make_renderer, _sample
from tests.rl.test_message_supervision import _run

from titaninfra.rl.config import DiagnosticsConfig, GRPOConfig, MessageEnvironmentConfig
from titaninfra.rl.environments.message import LocalToolEnv
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, RubricOutput


def test_block_metrics(tmp_path):
    assert not DiagnosticsConfig().block_metrics
    cfg = DiagnosticsConfig(block_metrics=True)
    from titaninfra.rl.diagnostics.blocks import policy_counts
    from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
    from titaninfra.rl.metrics_export import RLMetricsExporter, RLWandBLogger
    from titaninfra.rl.scheduling.controller import RunState

    renderer, tok = _make_renderer()

    class Generator:
        async def generate(self, request_id, ids, **kwargs):
            text = _TOOL_CALL if request_id.endswith("turn-0") else "4"
            tokens = (*tok.encode(text), 163586)
            return Completion(
                tokens, (-0.5,) * len(tokens), "stop", 0, dict(role="assistant", content=text), "r", stop_reason=163586
            )

    svc = RolloutService(
        renderer,
        Generator(),
        reward_fn=lambda *_: RubricOutput(1.0, {"task_success": True}),
        config=MessageEnvironmentConfig(factory="tests:env", max_context_tokens=1024),
        environment_factory=lambda: LocalToolEnv("calculator", lambda _: "4"),
        block_metrics=cfg.block_metrics,
    )
    group = asyncio.run(svc.run_group(_sample(), "g", 1, 0))
    summary = summarize_rollout_groups([group])
    m = summary["block_metrics"]
    assert m["tools/calls_per_rollout"] == m["tools/execution_success_rate"] == m["agent/task_success_rate"] == 1
    assert m["tools/execution_failure_rate"] == 0
    from dataclasses import replace

    r = group.rollouts[0]
    assert len(r.turns) == 2
    t = r.turns[-1]
    sample = rollout_to_training_sample(
        replace(r, turns=(replace(t, prompt_token_ids=(1, 2), bridge_action=None, prompt_prefix_len=None),)), 1.0
    )
    _, _, _, mb = _run(GRPOConfig, [sample], vocab=163600)
    metrics = policy_counts([[mb]])
    assert metrics["rl_block_tokens/text"] == metrics["rl_block_tokens/stop"] == 1
    mb.loss_mask[1] = False
    assert policy_counts([[mb]])["rl_block_tokens/text"] == 0
    rows = []
    logger = object.__new__(RLWandBLogger)
    logger.tag = None
    logger.wandb = SimpleNamespace(log=rows.append)
    path = tmp_path / "metrics.jsonl"
    sink = SimpleNamespace(emit=lambda row: path.write_text(json.dumps(row)))
    exporter = RLMetricsExporter(sink=sink, loggers=[logger], task="rl", run_id="x", attempt=1)
    result = SimpleNamespace(
        state=RunState.COMMITTED,
        committed_version=3,
        optimizer_updated=True,
        rollout_metrics=summary,
        training_metrics=metrics,
        error=None,
        accepted=1,
        excluded=0,
        pending=0,
        rewards={},
    )
    exporter.export_step(serial=7, result=result)
    assert json.loads(path.read_text())["rollout_metrics"]["block_metrics"] == m
    assert len(rows) == 2 and rows[0]["rl/step_serial"] == 7 and rows[0]["tools/execution_success_rate"] == 1
    assert rows[1]["trainer/step"] == 3 and rows[1]["rl_block_tokens/text"] == 1


def test_denominators_and_rank_replicas():
    from titaninfra.rl.diagnostics.blocks import rollout_counts
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars

    def summary(events):
        r = SimpleNamespace(tool_events=events, block_observed=True, reward=RubricOutput(1.0))
        return rollout_counts([SimpleNamespace(rollouts=[r])])["block_metrics"]

    m = summary(("success", "failure", "schema", "parse"))
    assert m["tools/execution_success_rate"] == m["tools/execution_failure_rate"] == 0.5
    assert m["tools/schema_error_rate"] == m["tools/parse_error_rate"] == 0.25
    assert "agent/task_success_rate" not in m
    assert "tools/execution_failure_rate" not in summary(("parse",))
    assert "tools/calls_per_rollout" not in summary(None)
    key = "rl_block_tokens/tool_use"
    assert train_scalars({key: [3, 3, 4, 4], "block_dp_rank": [0, 0, 1, 1]})[key] == 7
    assert key not in train_scalars({key: [3, 4], "block_dp_rank": [0, 0]})
