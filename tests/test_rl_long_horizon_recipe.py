import asyncio
from pathlib import Path

import pytest


def test_recipe(tmp_path):
    from examples.rl.kimi_long_horizon_agent import dataset, make_kimi_long_horizon_agent_config
    from titaninfra.rl.config import GRPOConfig, MessageEnvironmentConfig, SyncConfig

    cfg = make_kimi_long_horizon_agent_config(dump_folder=str(tmp_path), ckpt_subdir="checkpoints")
    assert isinstance(cfg.environment, MessageEnvironmentConfig)
    assert isinstance(cfg.schedule, SyncConfig) and isinstance(cfg.algorithm, GRPOConfig)
    assert cfg.algorithm.num_loss_chunks == 8 and cfg.algorithm.tis is None
    assert not cfg.algorithm.expert_replay.enabled and cfg.generator.enable_prefix_caching
    assert cfg.train.keep_latest_k == 3 and cfg.train.ckpt_interval == 1
    assert cfg.environment.max_turns == 4 and cfg.evaluation.seed == 0
    train = list(dataset())
    held = list(dataset(**cfg.evaluation.dataset_kwargs))
    assert len(held) == cfg.evaluation.sample_count
    assert {s.sample_id for s in train}.isdisjoint(s.sample_id for s in held)
    assert all(s.messages != t.messages for s in train for t in held)


def test_chain_compacts():
    from transformers import AutoTokenizer

    from examples.rl.kimi_long_horizon_agent import TRIGGER, CalculatorChain, dataset
    from titaninfra.rl.agent.compaction import compact
    from titaninfra.rl.environments.renderer import KimiVLRenderer

    tokenizer = AutoTokenizer.from_pretrained(Path("tests/fixtures/tokenizers/kimi_vl"), trust_remote_code=True)
    renderer = KimiVLRenderer(tokenizer)
    env = CalculatorChain()
    sample = next(dataset())
    messages = asyncio.run(env.init(sample)).messages
    starts = []
    window = None
    events = 0
    for expression in sample.metadata["expressions"]:
        starts.append(len(messages))
        action = {"role": "assistant", "content": expression}
        step = asyncio.run(env.step(action))
        assert not step.done and "Observation:" in step.messages[0]["content"]
        messages += (action, *step.messages)
        before = tuple(renderer.render(messages, history=window).token_ids)
        if len(before) > TRIGGER:
            window, event = compact(renderer, messages, tuple(starts), before, TRIGGER, previous=window)
            assert event.tokens_after <= TRIGGER < event.tokens_before
            events += 1
    assert events == 2
    assert asyncio.run(env.step({"content": sample.metadata["answer"]})).done


@pytest.mark.parametrize("key", ["salt", "event", "spans"])
def test_invalid_wire_receipt(key):
    from internal.scripts.gpu_tests.rl.long_horizon_agent_live import check_request

    request = dict(salt="rl:r:v0:seg-1", event={"tokens_after": 2}, spans=[[0, 1, 0]], cached_tokens=None)
    expected = request.copy()
    request[key] = None
    with pytest.raises(ValueError, match="request"):
        check_request(request, expected)


def test_partial_credit_requires_correct_calls():
    from types import SimpleNamespace

    from examples.rl.kimi_long_horizon_agent import dataset, score
    from titaninfra.rl.types import RolloutStatus

    sample = next(dataset())
    calls = sample.metadata["expressions"]

    def reward(messages):
        turns = [
            SimpleNamespace(completion=SimpleNamespace(message={"content": text}, finish_reason="stop"))
            for text in messages
        ]
        rollout = SimpleNamespace(status=RolloutStatus.COMPLETED, turns=turns)
        return score(sample, [rollout])[0].reward

    assert reward([*calls, sample.metadata["answer"]]) == 1
    assert reward([calls[0], "bad", "bad", sample.metadata["answer"]]) == 0.25
    assert reward(["bad"] * 4) == 0


def test_replica_parity_checks_values(tmp_path):
    import json

    from internal.scripts.gpu_tests.rl.long_horizon_agent_live import read_weights

    pair = [dict(version="1", weights={"k": value}) for value in ("a", "b")]
    (tmp_path / "weights-1.json").write_text(json.dumps(pair))
    with pytest.raises(ValueError, match="checksum parity"):
        read_weights(tmp_path, 1)


def test_stale_cache_rejected():
    from internal.scripts.gpu_tests.rl.long_horizon_agent_live import check_request

    request = dict(salt="rl:r:v0:seg-1", event={"tokens_after": 2}, spans=[[0, 1, 0]], cached_tokens=1)
    with pytest.raises(ValueError, match="cache hit"):
        check_request(request, request.copy())
