"""Exercise the packed RL grid on CPU, independently of live weight publication."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ExpertReplayConfig, RLConfig
from titaninfra.rl.services.trainer import (
    TrainerStateError,
    _batcher_layout,
    _default_batcher_factory,
    _validate_packed_grid,
)


def test_rl_rejects_pipeline_publication_on_nested_edit_and_restore():
    from tests.rl.actor_critic_fixtures import _config, _ppo_algorithm

    cfg = _config(algorithm=_ppo_algorithm(expert_replay=ExpertReplayConfig(enabled=False)))
    pipeline = cfg.model.model_copy(update={"pp": 2, "num_pp_microbatches": 2})
    with pytest.raises(ValidationError, match="weight publication.*model.pp=1"):
        cfg.model_copy(update={"model": pipeline})
    with pytest.raises(ValidationError, match="weight publication.*model.pp=1"):
        RLConfig.model_validate({**cfg.model_dump(), "model": pipeline.model_dump()})
    assert cfg.model.pp == cfg.model.num_pp_microbatches == 1


def _layout(count, *, slots=16):
    model = make_test_model_config(name="qwen3/8B", pp=1 if count == 1 else 2, num_pp_microbatches=count)
    train = _make_config().train.model_copy(update={"local_batch_size": 1, "seq_len": 16})
    engine = SimpleNamespace(
        parallelism_context=SimpleNamespace(dp_size=2),
        config=SimpleNamespace(
            parallelism=model.to_torchtitan_parallelism_config(),
            training=SimpleNamespace(num_tokens_per_microbatch_per_dp_rank=slots),
        ),
    )
    return _batcher_layout(model, train, engine)


@pytest.mark.parametrize(("count", "groups"), [(1, 3), (2, 2), (3, 1)])
def test_real_message_batcher_rounds_five_rows_to_complete_pipeline_groups(count, groups):
    from torchtitan.rl.rollout.types import RolloutTurnID
    from torchtitan.rl.trainer.training_sample_builder import TrainingSample, TrainingSampleGroup

    layout = _layout(count)
    batcher = _default_batcher_factory(
        **layout, num_prompts_per_train_step=1, pad_id=0, temperature=1.0, rdma_min_tensor_bytes=None, hf_assets_path=""
    )
    samples = [
        TrainingSample(
            min_policy_version=0,
            max_policy_version=0,
            rollout_id=RolloutTurnID(group_id=0, rollout_id=i, turn_id=0),
            token_ids=np.arange(17, dtype=np.int64),
            loss_mask=np.arange(17) > 0,
            logprobs=np.zeros(17, dtype=np.float32),
            advantage=np.ones(17, dtype=np.float32),
        )
        for i in range(5)
    ]
    batch, admitted = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=samples, metrics=[])
    )
    assert admitted and batch is not None
    grid = batch.microbatch_groups
    _validate_packed_grid(grid, SimpleNamespace(), layout)
    assert len(grid) == groups
    assert all(len(group) == count for group in grid)
    assert all(len(row) == 2 for group in grid for row in group)
    assert sum(leaf.input.numel() for group in grid for row in group for leaf in row) == groups * count * 2 * 16
    assert batch.global_loss_token_counts.item() == batch.global_routing_token_counts.item() == 5 * 16


def test_packed_grid_rejects_incomplete_groups_and_physical_slot_drift():
    with pytest.raises(TrainerStateError, match="engine token capacity"):
        _layout(2, slots=8)
    layout = _layout(2)
    engine = SimpleNamespace()
    row = [SimpleNamespace(input=torch.zeros(16)) for _ in range(2)]
    with pytest.raises(TrainerStateError, match="num_pp_microbatches=2"):
        _validate_packed_grid([[row]], engine, layout)
    with pytest.raises(TrainerStateError, match="DP degree 2"):
        _validate_packed_grid([[row, row[:1]]], engine, layout)
    row[1].input = torch.zeros(15)
    with pytest.raises(TrainerStateError, match="16 slots"):
        _validate_packed_grid([[row, row]], engine, layout)


def test_all_groups_capture_fails_before_forward_and_releases_an_unexpected_grid(monkeypatch, tmp_path):
    from tests.rl.test_trainer_service import _admitted_groups, _initialize, _make_service, _run

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    fakes.engine._forward_backward_accelerator_graph_enabled = True
    fakes.engine._accelerator_graph_per_microbatch_group_enabled = False
    with pytest.raises(TrainerStateError, match="all_groups"):
        _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    assert fakes.batcher.released == 1 and fakes.engine.num_completed_steps == 0
    assert not any(call[0] in ("forward_backward", "optim_step") for call in fakes.engine.calls)
    fakes.engine._accelerator_graph_per_microbatch_group_enabled = True
    assert _run(fakes.service.train(_admitted_groups(fakes), expected_version=0)) == 1
    assert fakes.batcher.released == 2
