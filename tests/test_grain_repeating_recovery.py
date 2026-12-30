"""Offline admission and live placement for repeating single-stream Grain records."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_grain_loader import config
from tests.test_grain_loader_cumulative import consume
from tests.test_grain_record_loader import _SIZE, _reader, _text
from tests.test_preflight_recovery import _digest, _plan, _seal
from titaninfra.config import StreamConfig
from titaninfra.planning.admission import verify_grain_step


def _repeating(tmp_path, messages, shuffle):
    # Three valid records. Every four-row update crosses an epoch, with
    # offset 1, 2, 3 while the global row count advances through 4, 8, 12.
    if messages:
        cfg, _ = _text(tmp_path)
        path = Path(cfg.streams[0].local)
        path.write_text("".join(path.read_text().splitlines(keepends=True)[:4]))
    else:
        path = tmp_path / "text.jsonl"
        path.write_text("".join(json.dumps({"text": text}) + "\n" for text in ("abc", "defgh", "ijklmno")))
        cfg = config(StreamConfig(
            local=str(path), stream_id="text", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
        ))
    return replace(cfg, mode="infinite", budget_policy="cumulative", steps=3, global_batch_size=4, shuffle=shuffle)


def _recover(checkpoint, next_step=None, *, dp=1, **kwargs):
    options = dict(
        seq_len=_SIZE, steps=3, scheduler={"warmup_steps": 0}, grain_end_policy="infinite",
        grain_budget_policy="cumulative", global_batch_size=4, local_batch_size=4 // dp, shuffle=True,
    )
    return _plan(
        checkpoint, dp=dp, next_step=asdict(next_step) if next_step else None, **(options | kwargs)
    )


@pytest.mark.parametrize("messages", [False, True])
@pytest.mark.parametrize("shuffle", [False, True])
def test_repeating_record_recovery_binds_real_epoch_and_next_update(tmp_path, messages, shuffle):
    cfg = _repeating(tmp_path, messages, shuffle)
    with _reader(cfg) as loader:
        assert _recover(loader.state_dict(), shuffle=shuffle).cursor == (0, 0, 0, -1)
        loader.commit(consume(loader).step)
        first = loader.state_dict()
        data = json.loads(first["data_plan"])
        assert data["weighted"] is messages and data["record_batch_size"] == 4
        assert "finite_budget" not in data
        update = consume(loader)
        following = loader.pending
        assert update.global_trajectories == (4 if messages else 0)
        assert update.gas == 1 and update.dummy_slots == 0
        loader.commit(update.step)
        second = loader.state_dict()
        loader.commit(consume(loader).step)
        terminal = json.loads(loader.state_dict()["data_plan"])

    for dp, expected in (
        (1, (((0, 1, 2, 3),),)),
        (2, (((0, 1),), ((2, 3),))),
        (4, (((0,),), ((1,),), ((2,),), ((3,),))),
    ):
        plan = _recover(first, following, dp=dp, shuffle=shuffle)
        assert plan.cursor == (1, 1, 1, 3)
        assert plan.row_indices == expected
        assert plan.next_step_digest == update.plan_digest
    assert terminal["terminal"] is None
    completed = {"data": terminal, "info": {"auto": False, "next": _digest(["end", 3, None])}}
    assert _recover(completed, shuffle=shuffle).cursor == (3, 3, 3, 11)
    with pytest.raises(ValueError, match="horizon"):
        _recover(completed, following, shuffle=shuffle)

    candidate = SimpleNamespace(
        recovery=_recover(first, following, shuffle=shuffle),
        mesh=SimpleNamespace(dp=1), inputs=SimpleNamespace(tokens_per_microbatch_per_dp_rank=4 * _SIZE),
    )
    with _reader(cfg) as restored:
        restored.load_state_dict(first)
        assert consume(restored) == update
        verify_grain_step(candidate, SimpleNamespace(info={"step": 1}), restored)
        restored.commit(update.step)
        assert restored.state_dict() == second


@pytest.mark.parametrize("messages", [False, True])
def test_repeating_record_recovery_rejects_resealed_drift(tmp_path, messages):
    with _reader(_repeating(tmp_path, messages, True)) as loader:
        loader.commit(consume(loader).step)
        data = json.loads(loader.state_dict()["data_plan"])
        consume(loader)
        following = loader.pending
    sid = following.rows[0].stream_id
    for path, value in (
        (("weighted",), not messages),
        (("finite_budget",), [100, 32]),
        (("terminal",), {}),
        (("visual", 0), {"image": 1}),
        (("planner", "target"), 4 * _SIZE - 1),
        (("planner", "cursor", "last_row_id"), 4),
        (("planner", "state", "positions", sid, 1), 1),
        (("planner", "state", "draw"), 2),
        (("planner", "trained", sid, 2), 3),
        (("planner", "trained", sid, 1), 0 if messages else 4),
        (("occurrences", sid, "pending"), 1),
        (("occurrences", sid, "partial_tokens"), 1),
    ):
        changed = deepcopy(data)
        branch = changed
        for key in path[:-1]:
            branch = branch[key]
        branch[path[-1]] = value
        with pytest.raises(ValueError):
            _recover(_seal(changed))
    with pytest.raises(ValueError, match="explicit steps"):
        _recover({"data": data, "info": {"auto": True}})
    with pytest.raises(ValueError, match="explicit steps"):
        _plan(
            data, dp=1, seq_len=_SIZE, grain_end_policy="infinite", grain_budget_policy="cumulative",
            local_batch_size=4, global_batch_size=4,
        )
    with pytest.raises(ValueError, match="horizon"):
        _recover(data, steps=4)
    with pytest.raises(ValueError, match="global_batch_size"):
        _recover(data, global_batch_size=-1)
    assert _recover(data, following, local_batch_size=2).row_indices == (((0, 1), (2, 3)),)
    with pytest.raises(ValueError, match="divisible"):
        _recover(data, local_batch_size=3)
    with pytest.raises(ValueError, match="supervised records"):
        _recover(data, replace(following, rows=following.rows[:-1]))
    for edit in (dict(trajectories=int(not messages)), dict(loss_tokens=0 if messages else 1), dict(visual_patches=1)):
        rows = (replace(following.rows[0], **edit), *following.rows[1:])
        with pytest.raises(ValueError, match="supervised records|nonvisual"):
            _recover(data, replace(following, rows=rows))
