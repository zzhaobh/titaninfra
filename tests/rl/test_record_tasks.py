import json

import pytest

from tests.rl.test_sync_controller import RunState, _controller, _run, _services
from titaninfra.data.grain_records import convert
from titaninfra.rl.rubrics.math import math_reward
from titaninfra.rl.trainer import _resolve_dataset_iterator, _take_samples

DATASET = "titaninfra.rl.datasets.records:tasks"
ROW = dict(prompt="1+1?", ground_truth="2", reward_type="math", context={"source": "demo"})


def load(path, **kwargs):
    return _resolve_dataset_iterator(DATASET, dict(path=str(path), max_samples=3, **kwargs))


def test_handoff(tmp_path):
    p = tmp_path / "x.jsonl"
    rows = [dict(ROW, id="9"), dict(ROW, prompt="3+4?", ground_truth="7", id="1"), dict(ROW, id="c")]
    p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    expected = _take_samples(load(p), 2, 0, DATASET)
    assert [s.sample_id for s in expected] == ["9", "1"]
    for sample, row in zip(expected, rows[:2], strict=True):
        assert sample.messages == ({"role": "user", "content": row["prompt"]},)
        truth = row["ground_truth"]
        assert sample.metadata == dict(row, expected=truth, answer=truth)
        assert math_reward(sample, truth).reward == 1
    paths = [p]
    for fmt in ["parquet", "lance", "jsonl"]:
        dst = tmp_path / f"out.{fmt}"
        m = convert(paths[-1], dst, stream_id="math-train")
        paths.extend([m.data_path, dst])
    for path in paths:
        batch = _take_samples(load(path, batch_size=1), 2, 0, DATASET)
        assert batch == expected
        services = _services({s.sample_id: (1.0, 0.0) for s in expected})
        received = []
        original = services.rollout.run_group

        async def capture(sample, group_id, group_size, policy_version, run=original, seen=received):
            seen.append((sample, policy_version))
            return await run(sample, group_id, group_size, policy_version)

        services.rollout.run_group = capture
        controller = _controller(services)
        for version in (0, 1):
            result = _run(controller.run_step(batch))
            assert result.state is RunState.COMMITTED and result.committed_version == version + 1
            assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
            assert received[-2:] == [(s, version) for s in expected]


def test_bounds(tmp_path):
    p = tmp_path / "x.jsonl"
    msg = [{"role": "system", "content": "math"}, {"role": "user", "content": "1+1?"}]
    p.write_text((json.dumps(dict(messages=msg, ground_truth=2)) + "\n") * 4)
    rows = list(load(tmp_path, split=p.name, batch_size=2))
    assert len(rows) == 3 and len({s.sample_id for s in rows}) == 3 and rows[0].messages == tuple(msg)
    identity = dict(split=p.name, stream_id="math-train")
    dst = tmp_path / "renamed.parquet"
    convert(tmp_path, dst, **identity)
    assert list(load(dst)) == rows
    assert list(load(dst, **identity)) == rows
    for conflict in (dict(split="valid"), dict(stream_id="other")):
        with pytest.raises(ValueError, match="conflicts with bundle"):
            next(load(dst, **conflict))
    it = load(p, batch_size=1)
    next(it)
    p.write_text("{}")
    with pytest.raises(ValueError, match="drift"):
        next(it)


@pytest.mark.parametrize(
    "bad", [{"prompt": ""}, {"reward_type": "os:system"}, {"ground_truth": None}, {"id": " "}, {"messages": []}]
)
def test_invalid(tmp_path, bad):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(ROW | bad))
    with pytest.raises(ValueError, match="ordinal 0"):
        list(load(p))


def test_limits(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("")
    with pytest.raises(ValueError, match="empty"):
        list(load(p))
    p.write_text(json.dumps(dict(ROW, task_id=9)) + "\n" + json.dumps(dict(ROW, id="9")))
    dst = tmp_path / "duplicate.parquet"
    convert(p, dst)
    for path in (p, dst):
        with pytest.raises(ValueError, match="duplicate"):
            list(load(path, batch_size=1))
    with pytest.raises(ValueError, match="budget"):
        list(load(p, max_bytes=1))
    for value in (True, 0, 1025):
        with pytest.raises(ValueError):
            list(load(p, batch_size=value))


def test_failure_keeps_version(tmp_path):
    from titaninfra.rl.scheduling.controller import ControllerStateError

    p = tmp_path / "tasks.jsonl"
    p.write_text("".join(json.dumps(dict(ROW, id=i)) + "\n" for i in ("a", "b")))
    batch = tuple(load(p))
    services = _services({"a": (1.0, 0.0), "b": (1.0, 0.0)})

    async def fail(*args, **kwargs):
        raise RuntimeError("rollout failed")

    services.rollout.run_group = fail
    controller = _controller(services)
    result = _run(controller.run_step(batch))
    assert result.state is RunState.FAILED and result.committed_version == 0
    assert result.pending == 4 and not result.optimizer_updated
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(batch))
