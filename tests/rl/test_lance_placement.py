"""CPU-only: two real DP columns, fake engine updates and a real Lance delivery."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.rl.test_sync_controller import _SAMPLES, _controller, _services
from tests.rl.test_trainer_service import _config, _make_service, _train, _trainable_group
from titaninfra.config import LoggingConfig, RLDiagnosticsConfig
from titaninfra.rl.diagnostics.lance import read_rollout_lance
from titaninfra.rl.diagnostics.lance_driver import LanceDelivery
from titaninfra.rl.diagnostics.lance_records import encode_rows
from titaninfra.rl.runtime.monarch import _TrainerServiceAdapter
from titaninfra.rl.scheduling.controller import RunState
from titaninfra.rl.services.trainer import _default_batcher_factory


def _batcher(**kwargs):
    # One document per leaf forces siblings of the same group onto different ranks.
    return _default_batcher_factory(**{**kwargs, "pad_id": 0, "max_num_documents": 1})


def _output(root):
    return SimpleNamespace(
        paths=SimpleNamespace(attempt_root=root),
        schedule=SimpleNamespace(rl=RLDiagnosticsConfig(rollout_lance=True, rollout_lance_queue_size=4)),
        identity=SimpleNamespace(run_id="pack", attempt=1),
        state={"resolved_config_sha256": "config"},
    )


@pytest.mark.asyncio
async def test_lance_real_packing_two_updates_and_an_empty_draw(tmp_path, monkeypatch):
    workers = []
    for rank in range(2):
        root = tmp_path / f"worker-{rank}"
        root.mkdir()
        config = _config(
            train=_train(ckpt_subdir=str(root / "rl-ckpt"), logging=LoggingConfig(rl=_output(root).schedule.rl))
        )
        worker = _make_service(monkeypatch, root, config=config, dp_size=2, dp_rank=rank, real_bridge=True)
        worker.service._batcher_factory = _batcher
        await worker.service.initialize()
        workers.append(worker)

    services = _services({})
    controller = _controller(services, num_prompts_per_step=1)
    controller.enable_lance_admission()
    delivery = LanceDelivery(_output(tmp_path), None)
    adapter = _TrainerServiceAdapter(services.trainer, trainer_ranks=2)
    decisions = iter(((1.0, 0.0), (0.0, 0.0), (0.0, 1.0)))

    async def resolve(sample, group_id, group_size, policy_version):
        group = _trainable_group(group_id, next(decisions), policy_version)
        # Distinct tokens and widths ensure that a sibling swap is observable.
        left, right = group.rollouts
        (turn,) = right.turns
        changed = replace(turn.completion, token_ids=(91, 92, 17), behavior_logprobs=(-0.2, -0.4, -0.3))
        right = replace(right, turns=(replace(turn, completion=changed),))
        return replace(group, rollouts=(left, right))

    async def train(groups, expected_version):
        ranks = {
            rank: await worker.service.train_with_metrics(groups, expected_version)
            for rank, worker in reversed(list(enumerate(workers)))
        }
        return adapter._training_result("train_with_metrics", ranks)

    services.rollout.run_group = resolve
    services.trainer.train_with_metrics = train
    results = []
    try:
        for draw in (1, 2, 3):
            result = await controller.run_step(_SAMPLES[:1])
            assert result.state is RunState.COMMITTED, result.error
            assert "lance_columns" not in json.dumps(result.training_metrics)
            assert '"documents":' not in json.dumps(result.training_metrics)
            delivery.submit(draw, result, drawn_groups=1)
            results.append(result)
    finally:
        for worker in workers:
            await worker.service.close()

    assert delivery.close()["complete"]
    first, empty, last = read_rollout_lance(tmp_path, expected_steps=[1, 2, 3])
    assert [d.committed_version for d in (first, empty, last)] == [1, 1, 2]
    assert not empty.optimizer_updated and empty.admitted == () and empty.columns is None
    assert empty.training_samples == () and empty.rank_loss_tokens is None
    for index, draw in enumerate((first, last)):
        assert draw.optimizer_updated and draw.rank_by_group is None
        assert draw.index_by_group == {draw.admitted[0].group_id: index}
        assert [s.rollout_id.group_id for s in draw.training_samples] == [index, index]
        assert sorted(draw.rank_loss_tokens.values()) == [2, 3]
        for column in draw.columns:
            rank = column["rank"]
            calls = [c for c in workers[rank].engine.calls if c[0] == "forward_backward"]
            assert len(calls) == 2
            _, groups, global_loss, _ = calls[index]
            leaf = groups[0][0]
            assert int(global_loss.item()) == column["global_tokens"] == 5
            assert int(leaf.loss_mask.sum()) == draw.rank_loss_tokens[rank]
            (document,) = column["documents"]
            ((origin, offset, width),) = leaf.lance_spans
            assert document[:5] == [index, origin.rollout_id, 0, offset, width]
            sample = draw.training_samples[origin.rollout_id]
            assert leaf.labels[offset : offset + width].tolist() == sample.token_ids[1:].tolist()

    for fault in ("missing", "duplicated", "denominator", "slot", "index", "extent"):
        columns = copy.deepcopy(last.columns)
        if fault == "missing":
            columns = columns[1:]
        elif fault == "duplicated":
            columns = (columns[0], columns[0])
        elif fault == "denominator":
            columns[0]["tokens"] += 1
        elif fault == "slot":
            columns[0]["documents"][0][1] ^= 1
        elif fault == "index":
            columns[0]["indices"][last.admitted[0].group_id] = 0
        else:
            columns[0]["documents"].clear()
        with pytest.raises(ValueError):
            encode_rows(replace(last, columns=columns), tmp_path, writing=False)

    # A missing worker receipt cannot silently fall back to draw-local numbering.
    (tmp_path / "lost").mkdir()
    failed = LanceDelivery(_output(tmp_path / "lost"), None)
    failed.submit(3, replace(results[-1], lance_columns=None), drawn_groups=1)
    report = failed.close()
    assert not report["complete"] and report["lost_steps"] == [3]
    assert results[-1].optimizer_updated and results[-1].committed_version == 2
