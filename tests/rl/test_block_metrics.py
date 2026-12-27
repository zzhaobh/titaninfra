import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torchtitan.rl.trainer.batcher")
from tests.rl.test_message_env import _TOOL_CALL, _make_renderer, _sample
from tests.rl.test_message_supervision import _run
from titaninfra.config import GRPOConfig, MessageEnvironmentConfig, RLDiagnosticsConfig
from titaninfra.rl.environments.message import LocalToolEnv
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, RubricOutput


def test_block_metrics(tmp_path):
    assert not RLDiagnosticsConfig().block_metrics
    cfg = RLDiagnosticsConfig(block_metrics=True)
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
                tokens, (-0.5,) * len(tokens), "stop", 0, dict(role="assistant", content=text), request_id,
                stop_reason=163586,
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
    cut = replace(r, status="truncated_max_turns", reward=RubricOutput(0.0, {"task_success": False}))
    mixed = replace(group, rollouts=(r, cut))
    assert summarize_rollout_groups([mixed])["block_metrics"] == m
    assert "block_metrics" not in summarize_rollout_groups([replace(group, rollouts=(cut,))])
    assert len(r.turns) == 2
    t = r.turns[-1]
    sample = rollout_to_training_sample(
        replace(r, turns=(replace(t, prompt_token_ids=(1, 2), bridge_action=None, prompt_prefix_len=None),)), 1.0
    )
    _, _, _, mb = _run(GRPOConfig, [sample], vocab=163600)
    metrics = policy_counts([[mb]])
    assert metrics["rl_block_tokens/text"] == metrics["rl_block_tokens/stop"] == 1
    assert "rl_block_tokens/action" not in metrics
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


def test_action_block_counts_use_the_original_mask_and_shifted_ids():
    import torch
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    from titaninfra.recipes.action.parsing import parse_inkling_action
    from titaninfra.rl.diagnostics.blocks import KINDS, classify, policy_counts
    from titaninfra.rl.diagnostics.metrics_projection import train_scalars
    from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics
    from titaninfra.rl.services.trainer import _default_batcher_factory
    from titaninfra.rl.types import Rollout, RolloutStatus, Turn

    class Tokenizer:
        def get_added_vocab(self):
            return {"<|content_action|>": 200007}

        def decode(self, ids):
            assert ids == [18, 11, 19]
            return "3,4"

    renderer = SimpleNamespace(parse_completion=lambda tokens, finish: parse_inkling_action(Tokenizer(), tokens, finish))
    ids = (200001, 200007, 18, 11, 19, 200010, 200006)
    completion = Completion(ids, (-0.5,) * len(ids), "stop", 0, {"role": "assistant", "content": "3,4"}, "action")
    weights = (0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0)
    rollout = Rollout("sample", 0, RolloutStatus.COMPLETED, (Turn(completion, (1, 2), token_scales=weights),))
    classified = classify(rollout, renderer)
    assert classified.turns[0].token_scales == weights
    assert classified.turns[0].block_spans == (
        (0, 1, "unclassified"),
        (1, 5, "action"),
        (5, 6, "unclassified"),
        (6, 7, "stop"),
    )
    assert KINDS[:5] == ("unclassified", "text", "thinking", "tool_use", "stop")
    original = rollout_to_training_sample(rollout, 1.0)
    sample = rollout_to_training_sample(classified, 1.0)
    assert sample.loss_mask.tolist() == original.loss_mask.tolist()
    assert sample.loss_weight.tolist() == original.loss_weight.tolist()
    assert sample.block_ids.tolist() == [0, 0, 0, 5, 5, 5, 5, 0, 4]

    batcher = _default_batcher_factory(
        num_tokens_per_microbatch_per_dp_rank=32,
        max_context_length=32,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="",
    )
    batch, _ = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=[sample], metrics=[])
    )
    (mb,) = batch.microbatch_groups[0][0]
    key = "rl_block_tokens/action"
    counts = policy_counts([[mb]], include_action=True)
    assert counts[key] == batch.global_loss_token_counts.item() == 4
    assert sum(counts.values()) == counts[key]
    mb.generator_logprobs[2] = float("nan")
    counts = policy_counts([[mb]], include_action=True)
    assert counts[key] == 3 and sum(counts.values()) == 3

    empty = SimpleNamespace(loss_mask=torch.zeros_like(mb.loss_mask), generator_logprobs=mb.generator_logprobs)
    assert key not in policy_counts([[empty]])
    zero = policy_counts([[empty]], include_action=True)
    assert zero[key] == 0
    combined = combine_rank_metrics([dict(counts, block_dp_rank=0)] * 2 + [dict(zero, block_dp_rank=1)] * 2)
    assert train_scalars(combined)[key] == 3
