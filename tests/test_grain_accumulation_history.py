"""Ordered no_pack recovery across changes in local batch size and DP."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_record_loader import _SIZE, _reader
from tests.test_grain_repeating_history import _commit, _verify
from tests.test_grain_repeating_recovery import _recover, _repeating
from titaninfra.checkpointing.grain import logical
from titaninfra.planning.admission import verify_grain_step


@pytest.mark.parametrize("messages", [False, True], ids=["text", "sft"])
def test_accumulation_preserves_the_saved_update_and_committed_history(tmp_path, messages):
    cfg = _repeating(tmp_path, messages, shuffle=False)
    history, checkpoint = tmp_path / "steps.jsonl", tmp_path / "dcp"
    with _reader(cfg, local=1) as original:
        assert _commit(original, history).gas == 4
        state = original.state_dict()
        dcp.save({"dataloader": original}, checkpoint_id=checkpoint, no_dist=True)
        expected = original.prepare_step()
        following = original.pending
        assert _commit(original, history) == expected
        after = original.state_dict()

    data = json.loads(after["data_plan"])
    events = [json.loads(line) for line in history.read_text().splitlines()]
    _verify(data, events)
    plan = _recover(state, following, local_batch_size=2, shuffle=False)
    assert plan.row_indices == (((0, 1), (2, 3)),)
    candidate = SimpleNamespace(
        recovery=plan,
        mesh=SimpleNamespace(dp=1),
        inputs=SimpleNamespace(tokens_per_microbatch_per_dp_rank=2 * _SIZE),
    )
    selected = SimpleNamespace(info={"step": 1})
    with _reader(cfg, local=2) as restored:
        dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
        assert restored.state_dict() == state
        live = restored.prepare_step()
        assert live.gas == 2 and expected.gas == 4
        assert live.plan_digest == expected.plan_digest == plan.next_step_digest
        assert live.row_hashes == expected.row_hashes
        assert live.rank_inputs == expected.rank_inputs and live.rank_losses == expected.rank_losses
        verify_grain_step(candidate, selected, restored)
        candidate.recovery = replace(plan, next_step_digest="0" * 64)
        with pytest.raises(ValueError, match="digest"):
            verify_grain_step(candidate, selected, restored)
        candidate.recovery = replace(plan, row_indices=(((0, 2), (1, 3)),))
        with pytest.raises(ValueError, match="placement"):
            verify_grain_step(candidate, selected, restored)

        batches = iter(restored)
        for slots in plan.row_indices[0]:
            batch = next(batches)
            inputs = sum(following.rows[i].input_tokens for i in slots)
            labels = sum(following.rows[i].loss_tokens for i in slots)
            assert int(batch.routing_token_counts.sum()) == int((~batch.padding_mask).sum()) == inputs
            assert int(batch.loss_token_counts) == int(batch.labels.ne(-100).sum()) == labels
        restored.commit(live.step)
        assert restored.state_dict() == after

    # Replay the second event under a DP2 restart. Wave 0 takes rows
    # (0, 1) and wave 1 takes (2, 3), in rank order within each wave.
    resized = _recover(state, following, dp=2, local_batch_size=1, shuffle=False)
    assert resized.next_step_digest == plan.next_step_digest
    assert resized.row_indices == (((0,), (2,)), ((1,), (3,)))
    event = events[1]
    event.update(start=1, attempt=2, parent="saved", gas=2)
    for field, attr in (("rank_inputs", "input_tokens"), ("rank_losses", "loss_tokens")):
        counts = [getattr(row, attr) for row in following.rows]
        event[field] = [sum(counts[::2]), sum(counts[1::2])]
    event["rank_input_skew"] = abs(event["rank_inputs"][0] - event["rank_inputs"][1])
    assert logical(event) == event["logical"]
    _verify(data, events, boundary=1)
    for gas in (0, True, 3):
        with pytest.raises(ValueError):
            _verify(data, [events[0], dict(event, gas=gas)], boundary=1)

    # Rank-major placement has the same global totals, but sends a
    # different second row to both ranks.
    wrong = deepcopy(events)
    for field, attr in (("rank_inputs", "input_tokens"), ("rank_losses", "loss_tokens")):
        counts = [getattr(row, attr) for row in following.rows]
        wrong[1][field] = [sum(counts[:2]), sum(counts[2:])]
    wrong[1]["rank_input_skew"] = abs(wrong[1]["rank_inputs"][0] - wrong[1]["rank_inputs"][1])
    assert wrong[1]["rank_inputs"] != event["rank_inputs"]
    with pytest.raises(ValueError):
        _verify(data, wrong, boundary=1)
