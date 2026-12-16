import asyncio
from dataclasses import replace

import pytest

from tests.rl.test_async_controller import make
from tests.rl.test_generator_service import _detokenize
from tests.rl.test_message_env import _KimiTokenizerDouble, _RecordingRubric, _run, _sample
from tests.rl.test_pipelined_controller import _SAMPLES, _ZERO_VARIANCE_REWARDS, _services
from tests.test_rl_agent_trajectory import turn
from titaninfra.rl.agent.config import PartialRolloutConfig
from titaninfra.rl.agent.trajectory import version_counts
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.environments import LocalToolEnv
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.scheduling.controller import ControllerStateError
from titaninfra.rl.types import Rollout, RolloutStatus


def test_cancel_disconnects_before_response_and_skips_reward():
    async def scenario():
        started = asyncio.Event()
        disconnected = asyncio.Event()

        async def serve(reader, writer):
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                length = headers.lower().split(b"content-length: ")[1].splitlines()[0]
                await reader.readexactly(int(length))
                started.set()
                if not await reader.read():
                    disconnected.set()
            finally:
                writer.close()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            config = VLLMConfig(base_url=f"http://127.0.0.1:{port}", request_timeout_seconds=5)
            client = VLLMGenerateClient(config, detokenize=_detokenize)
            reward = _RecordingRubric()
            task = asyncio.create_task(_run(
                _sample(), environment=LocalToolEnv("calc", lambda _: 1),
                renderer=KimiVLRenderer(_KimiTokenizerDouble()), generate_ids_fn=client.generate,
                reward_fn=reward, prompt_token_ids=(1,), policy_version=0,
            ))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(disconnected.wait(), 1)
            assert not reward.calls

    asyncio.run(scenario())


@pytest.mark.parametrize("field,value", [
    ("weight_version_spans", ((1, 2, 1),)),
    ("weight_version_spans", ((0, 1, 1), (0, 2, 1))),
    ("weight_version_spans", ((0, 1, 1),)),
    ("weight_version_spans", ((0, 1, 1), (0, 2, 1))),
    ("behavior_logprobs", (-1.0,)),
    ("behavior_logprobs", (-1.0, float("nan"))),
])
def test_untrusted_turn_revalidated_before_counting_or_training(field, value):
    from titaninfra.rl.training import rollout_to_training_sample

    item = turn(1)
    rollout = Rollout("s", 1, RolloutStatus.COMPLETED, (item,))
    object.__setattr__(item.completion, field, value)
    with pytest.raises(ValueError, match=field):
        version_counts((item,))
    with pytest.raises(ValueError, match=field):
        rollout_to_training_sample(rollout, 1.0)


def test_cancelled_request_logs_abort_failure_and_preserves_cancellation(caplog):
    async def scenario():
        client = VLLMGenerateClient(
            VLLMConfig(base_url="http://127.0.0.1:1", request_timeout_seconds=5),
            detokenize=_detokenize,
        )
        generation_started = asyncio.Event()
        abort_started = asyncio.Event()
        abort_release = asyncio.Event()

        async def request(method, path, **kwargs):
            if path == "/inference/v1/abort_requests":
                abort_started.set()
                await abort_release.wait()
                raise RuntimeError("abort failed")
            generation_started.set()
            await asyncio.Event().wait()

        client._transport.request = request
        task = asyncio.create_task(client.generate("cancel-test", (1,), max_tokens=1))
        await asyncio.wait_for(generation_started.wait(), 2)
        task.cancel()
        await asyncio.wait_for(abort_started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        abort_release.set()
        await asyncio.sleep(0)

    asyncio.run(scenario())
    assert "failed to abort cancelled vLLM request" in caplog.text


def test_empty_version_spans_use_completion_policy_version():
    from titaninfra.rl.agent.trajectory import validate_completion_versions

    item = turn(1).completion
    object.__setattr__(item, "weight_version_spans", ())
    assert validate_completion_versions(item, 1) == {1: 2}
    rollout = Rollout("s", 1, RolloutStatus.COMPLETED, (turn(1),))
    object.__setattr__(rollout.turns[0].completion, "weight_version_spans", ())
    from titaninfra.rl.training import _validate_training_versions
    _validate_training_versions(rollout)


def test_audit_counts_only_no_mixed_training_documents():
    from titaninfra.rl.training import rollout_to_training_documents

    turns = (turn(1), turn(2))
    with pytest.raises(ValueError, match="mixed"):
        version_counts(turns)
    assert version_counts(turns, PartialRolloutConfig(mixed_version_policy="audit")) == {1: 2, 2: 2}
    for view in (turns, turns[:1]):
        with pytest.raises(ValueError, match="policy_version"):
            rollout_to_training_documents(Rollout("s", 2, RolloutStatus.COMPLETED, view), 1, group_index=0, rollout_index=0)


def test_partial_checkpoint_replay_once():
    async def scenario():
        s = _services(_ZERO_VARIANCE_REWARDS)
        c = make(s)
        original = s.rollout.run_group
        entered = asyncio.Event()

        async def partial(sample, gid, *args):
            if gid == "g2-1":
                entered.set()
                await asyncio.Event().wait()
            return await original(sample, gid, *args)

        s.rollout.run_group = partial
        await c.submit_step(_SAMPLES)
        await c.submit_step(_SAMPLES)
        await asyncio.wait_for(entered.wait(), 2)
        await c.commit_next(force_checkpoint=True)
        saved = s.trainer.saved_states[-1]
        await c.aclose()
        assert saved["data_cursor"] == 2
        assert saved["totals"] == dict(accepted=0, excluded=4, pending=0)
        saved["async_state"]["in_flight"] *= 2
        fresh = _services()
        resumed = make(fresh, saved)
        assert len(resumed.interrupted) == 1
        assert await resumed.submit_step(_SAMPLES) == 2
        assert (await resumed.commit_next()).accepted == 4
        assert await resumed.commit_next() is None
        final = fresh.trainer.saved_states[-1]
        assert final["totals"] == dict(accepted=4, excluded=4, pending=0)
        assert final["data_cursor"] == 4 and final["async_state"]["in_flight"] == []
        assert len(fresh.trainer.received_groups) == 1
        await resumed.aclose()
        with pytest.raises(ControllerStateError, match="serial"):
            make(_services(), {**saved, "step_serial": 2, "data_cursor": 4})

    asyncio.run(scenario())


def test_interrupted_replay_validation_preserves_ledger_and_serial():
    async def scenario():
        saved = {
            "policy_version": 0,
            "data_cursor": 2,
            "step_serial": 1,
            "totals": {"accepted": 0, "excluded": 0, "pending": 0},
            "async_state": {
                "committed_batch_serial": 1,
                "in_flight": [{"batch_serial": 2, "behavior_version": 0, "sample_ids": ["s1", "s2"]}],
            },
        }
        controller = make(_services(), saved)
        with pytest.raises(ControllerStateError, match="sample ids"):
            await controller.submit_step((_SAMPLES[1], _SAMPLES[0]))
        assert controller._step_serial == 1
        assert controller.interrupted == saved["async_state"]["in_flight"]
        assert list(controller._interrupted_by_serial) == [2]
        await controller.aclose()

    asyncio.run(scenario())


def test_duplicate_sibling_rejected_before_commit():
    async def scenario():
        s = _services()
        original = s.rollout.run_group

        async def duplicated(*args):
            group = await original(*args)
            return replace(group, rollouts=group.rollouts[:1] * 2)

        s.rollout.run_group = duplicated
        c = make(s)
        await c.submit_step(_SAMPLES)
        with pytest.raises(ControllerStateError, match="duplicate"):
            await c.commit_next()
        assert not s.trainer.saved_states and not s.trainer.received_groups

    asyncio.run(scenario())
