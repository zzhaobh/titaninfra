"""Drive real rollout admission and token packing across a controller restart on CPU."""

import asyncio
from dataclasses import replace

import pytest
import torch

from tests.rl import test_trainer_service as trainer
from tests.rl.test_pipelined_controller import _SAMPLES, _services
from titaninfra.config import AsyncConfig, StreamTrainingConfig, SyncConfig
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.services.trainer import _default_batcher_factory


@pytest.mark.parametrize(
    "mode,consumed,admitted",
    [("fixed", 2, 1), ("refill", 3, 2), ("async", 3, 2), ("stream", 2, 2)],
)
def test_update_counts_masked_tokens_and_restores_raw_cursor(monkeypatch, tmp_path, mode, consumed, admitted):
    schedule = AsyncConfig(group_mode=True, stale_policy="drop", max_policy_age=0) if mode == "async" else SyncConfig()
    recipe = trainer._config(
        train=trainer._train(global_batch_size=-1, ckpt_subdir=str(tmp_path / "rl-ckpt")),
        algorithm=trainer._algorithm(max_candidate_groups=3 if mode == "refill" else None),
        schedule=schedule,
        stream_training=StreamTrainingConfig() if mode == "stream" else None,
    )
    job = trainer._make_service(monkeypatch, tmp_path, config=recipe, real_bridge=True, engine_loss=torch.tensor(0.5))
    job.service._batcher_factory = lambda **kw: _default_batcher_factory(**{**kw, "pad_id": 0})
    trainer._initialize(job)
    denominators = []
    if mode == "stream":
        # Record the count the service passes to the final gradient rescale.
        job.engine.begin_update = lambda denominator: None
        job.engine.accumulate = lambda **kw: job.engine.forward_backward(global_loss_token_counts=None, **kw)
        job.engine.finalize_gradients = denominators.append
        job.engine.finish_update = job.engine.abort_update = lambda: None

    async def run_group(sample, group_id, group_size, policy_version):
        rewards = (0.0, 0.0) if mode != "stream" and sample.sample_id == "s2" else (1.0, 0.0)
        group = trainer._trainable_group(group_id, rewards, policy_version)
        return replace(group, sample_id=sample.sample_id, rollouts=tuple(
            replace(r, sample_id=sample.sample_id) for r in group.rollouts
        ))

    async def step(state):
        services = _services()
        services.rollout.run_group = run_group
        services.trainer.train_with_metrics = job.service.train_with_metrics
        services.trainer.train_stream_with_metrics = job.service.train_stream_with_metrics
        args = services.rollout, services.trainer, services.generator, recipe.algorithm
        extra = replace(_SAMPLES[0], sample_id="s3")
        if mode == "async":
            controller = AsyncController(*args, initial_state=state, config=schedule)
            try:
                for sample in (*_SAMPLES, extra):
                    await controller.submit_group(sample)
                await controller.seal_group_input()
                result = await controller.commit_next(wait_for_group_progress=True)
            finally:
                await controller.aclose()
        else:
            controller = SyncController(*args, initial_state=state, stream_training=recipe.stream_training)
            kwargs = {"refill": lambda n: [extra][:n]} if mode == "refill" else {}
            result = await controller.run_step(_SAMPLES, **kwargs)
        assert result.optimizer_updated, result.error
        assert result.training_metrics["batch/num_loss_tokens"] == 4 * admitted
        checkpoint, = services.trainer.saved_states
        return checkpoint

    state = None
    for version in (1, 2):
        state = asyncio.run(step(state))
        assert (state["policy_version"], state["data_cursor"]) == (version, consumed * version)
        assert job.engine.num_completed_steps == version
    calls = [call for call in job.engine.calls if call[0] == "forward_backward"]
    if mode == "stream":
        assert len(calls) == 4
    else:
        denominators = [call[2].item() for call in calls]
    assert denominators == [4 * admitted] * 2
