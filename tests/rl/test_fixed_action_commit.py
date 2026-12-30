"""Check the trainer commit boundary using fixed actions and the CPU engine recorder."""

import asyncio
from dataclasses import replace

import pytest
import torch

from tests.rl import test_trainer_service as trainer
from titaninfra.config import StreamTrainingConfig
from titaninfra.rl.services.policy_age import LOSS_TOKENS_BY_POLICY_AGE
from titaninfra.rl.services.supervision import MessageBatcher
from titaninfra.rl.services.trainer import StaleVersionError, _default_batcher_factory


def _group(name, responses):
    group = trainer._trainable_group(name)
    rollouts = []
    for rollout, tokens in zip(group.rollouts, responses, strict=True):
        (turn,) = rollout.turns
        completion = replace(turn.completion, token_ids=tokens, behavior_logprobs=(-0.5,) * len(tokens))
        rollouts.append(replace(rollout, sample_id=name, turns=(replace(turn, completion=completion),)))
    return replace(group, sample_id=name, rollouts=tuple(rollouts))


def _actions(grid):
    pairs = []
    for group in grid:
        for leaf in group:
            active = leaf.loss_mask.bool()
            assert not (active & leaf.padding_mask).any()
            assert (leaf.generator_logprobs[active] == -0.5).all()
            pairs.extend(zip(leaf.input[active].tolist(), leaf.labels[active].tolist(), strict=True))
    return sorted(pairs)


@pytest.mark.parametrize("split", [False, True], ids=["ordinary", "serial"])
@pytest.mark.parametrize("fail_release", [False, True], ids=["success", "release_error"])
def test_fixed_actions_commit_once_at_optimizer_step(monkeypatch, tmp_path, split, fail_release):
    recipe = trainer._config(
        train=trainer._train(global_batch_size=-1, ckpt_subdir=str(tmp_path / "rl-ckpt")),
        **({"stream_training": StreamTrainingConfig()} if split else {}),
    )
    job = trainer._make_service(
        monkeypatch,
        tmp_path,
        config=recipe,
        real_bridge=True,
        engine_loss=torch.tensor(0.5),
        lr_values={"lr/test": 1e-4},
    )
    service, engine = job.service, job.engine
    service._batcher_factory = lambda **kw: _default_batcher_factory(**{**kw, "pad_id": 0})
    trainer._initialize(job)
    groups = (_group("few", ((21,), (31, 32))), _group("many", ((41, 42, 43), (51, 52, 53, 54))))
    # Both prompts are (10, 11). Only the transitions into actions count.
    few = [(11, 21), (11, 31), (31, 32)]
    many = [(11, 41), (11, 51), (41, 42), (42, 43), (51, 52), (52, 53), (53, 54)]
    denominators = []
    stream_end = []
    if split:
        engine.begin_update = lambda denominator: None
        engine.accumulate = lambda **kw: engine.forward_backward(global_loss_token_counts=None, **kw)
        engine.finalize_gradients = denominators.append
        engine.finish_update = lambda: stream_end.append("finish")
        engine.abort_update = lambda: stream_end.append("abort")

    releases = []
    release = MessageBatcher.maybe_release_oldest_batch

    async def observe_release(batcher):
        await release(batcher)
        releases.append((service._version, engine.num_completed_steps))
        if fail_release:
            raise RuntimeError("release fault")

    monkeypatch.setattr(MessageBatcher, "maybe_release_oldest_batch", observe_release)

    async def train():
        if split:
            return await service.train_stream_with_metrics(tuple((group,) for group in groups), expected_version=0)
        return await service.train_with_metrics(groups, expected_version=0)

    if fail_release:
        with pytest.raises(RuntimeError, match="release fault"):
            asyncio.run(train())
    else:
        result = asyncio.run(train())
        assert result.policy_version == 1
        assert result.metrics["batch/num_loss_tokens"] == 10
        assert result.metrics[LOSS_TOKENS_BY_POLICY_AGE] == {"0": 10}
        assert result.metrics["lr/test"] == 1e-4

    # Serial dispatches release before finalization. Ordinary training releases after commit.
    committed = not (split and fail_release)
    if committed:
        with pytest.raises(StaleVersionError):
            asyncio.run(train())
    assert service._version == engine.num_completed_steps == int(committed)
    assert engine.calls.count(("optim_step",)) == int(committed)
    assert engine.optim.lr_schedulers.calls == ([0] if committed else [])
    calls = [call for call in engine.calls if call[0] == "forward_backward"]
    if split:
        assert [_actions(call[1]) for call in calls] == ([few] if fail_release else [few, many])
        assert releases == [(0, 0)] * len(calls)
        assert stream_end == (["abort"] if fail_release else ["finish"])
        assert service._stream_update is None
    else:
        assert [_actions(call[1]) for call in calls] == [sorted(few + many)]
        assert releases == [(1, 1)]
        denominators = [call[2].item() for call in calls]
    assert denominators == ([10] if committed else [])
