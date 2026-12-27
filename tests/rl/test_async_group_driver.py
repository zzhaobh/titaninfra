import json
from pathlib import Path

import pytest

from tests.rl.test_rl_trainer import _environment, _FakeRuntime, _make_config, _run_trainer, _train
from titaninfra.config import AsyncConfig
from titaninfra.rl.scheduling.async_controller import AsyncStepResult
from titaninfra.rl.scheduling.controller import RunState


class GroupRuntime(_FakeRuntime):
    def __init__(self, commits, *, initial_state=None):
        super().__init__([], initial_state=initial_state)
        self.commits = iter(commits)
        self.active = set()
        self.submissions = []
        self.reservations = []
        self.sealed = False
        self.close_async_calls = 0
        state = initial_state or {}
        self.next_position = state.get("data_cursor", 0)
        self.consumed = {int(key) for key in state.get("async_group_state", {}).get("consumed_positions", {})}

    @property
    def available_group_slots(self):
        return 0 if self.sealed else 6 - len(self.active)

    @property
    def in_flight_count(self):
        return len(self.active)

    def submit_group(self, sample, *, include_groups, reserve_for_checkpoint=False):
        assert include_groups and not self.sealed
        while self.next_position in self.consumed:
            self.next_position += 1
        position = self.next_position
        self.next_position += 1
        if reserve_for_checkpoint:
            self.reservations.append(position)
        self.active.add(position)
        self.submissions.append((position, sample.sample_id))
        return position

    def seal_group_input(self):
        assert not self.sealed
        self.sealed = True

    def commit_next(self, *, force_checkpoint=False, wait_for_group_progress):
        assert wait_for_group_progress
        depth, force, sealed, released, result = next(self.commits)
        assert (self.in_flight_count, force_checkpoint, self.sealed) == (depth, force, sealed)
        self.active.difference_update(released)
        return result

    def aclose(self):
        self.close_async_calls += 1
        self.active.clear()


def _config(tmp_path, *, steps=2, max_empty=8, num_samples=16):
    return _make_config(
        tmp_path,
        train=_train(tmp_path, steps=steps, ckpt_interval=3),
        environment=_environment(dataset_kwargs={"num_samples": num_samples}),
        schedule=AsyncConfig(
            window_size=3, group_mode=True, max_policy_age=0, stale_policy="drop",
            max_consecutive_empty_steps=max_empty,
        ),
    )


def _manifest(config):
    manifests = list(Path(config.train.dump_folder).rglob("manifest.json"))
    assert len(manifests) == 1
    return json.loads(manifests[0].read_text())


def test_group_driver_records_admission_order_and_caps_final_draw(tmp_path):
    config = _config(tmp_path)
    runtime = GroupRuntime([
        (4, False, False, (2, 0, 1), AsyncStepResult(
            RunState.COMMITTED, 1, 4, 2, 0, True, source_positions=(2, 0, 1), policy_age=0,
        )),
        (2, True, False, (3, 4), AsyncStepResult(
            RunState.COMMITTED, 2, 4, 0, 0, True, source_positions=(3, 4), checkpoint_saved=True,
        )),
    ])

    result, _ = _run_trainer(config, runtime)

    manifest = _manifest(config)
    assert result.steps == manifest["last_durable_checkpoint"] == 2
    rows = manifest["step_results"]
    assert [row["source_positions"] for row in rows] == [[2, 0, 1], [3, 4]]
    assert rows[0]["sample_ids"] == ["arith-0-2", "arith-0-0", "arith-0-1"]
    assert [row["attempted_groups"] for row in rows] == [3, 2]
    assert rows[0]["policy_age"] == 0
    assert len(runtime.submissions) == 5
    assert runtime.close_async_calls == 1


def test_group_driver_resume_skips_committed_out_of_order_positions(tmp_path):
    config = _config(tmp_path)
    state = {
        "policy_version": 1, "data_cursor": 2, "step_serial": 1,
        "async_group_state": {
            "consumed_positions": {"3": "arith-0-3"}, "pending_groups": [{"position": 2}],
        },
    }
    runtime = GroupRuntime([
        (2, True, False, (2, 4), AsyncStepResult(
            RunState.COMMITTED, 2, 4, 0, 0, True, source_positions=(2, 4), checkpoint_saved=True,
        )),
    ], initial_state=state)

    result, _ = _run_trainer(config, runtime)

    assert result.steps == 1
    manifest = _manifest(config)
    assert manifest["interrupted"] == [{"position": 2}]
    row, = manifest["step_results"]
    assert row["index"] == 1
    assert row["sample_ids"] == ["arith-0-2", "arith-0-4"]


def test_group_driver_seals_partial_input_without_an_update(tmp_path):
    config = _config(tmp_path, steps=1, num_samples=1)
    runtime = GroupRuntime([
        (1, True, True, (0,), AsyncStepResult(
            RunState.FAILED, 0, 0, 2, 0, False, "1 of 2 eligible groups", source_positions=(0,),
        )),
    ])

    with pytest.raises(RuntimeError, match="exhausted.*1 of 2 eligible groups"):
        _run_trainer(config, runtime)

    manifest = _manifest(config)
    assert manifest["final_policy_version"] == 0
    row, = manifest["step_results"]
    assert row["state"] == "failed"
    assert row["sample_ids"] == ["arith-0-0"]
    assert row["optimizer_updated"] is False
    assert runtime.close_async_calls == 1


def test_group_driver_bounds_replacements_for_one_update(tmp_path):
    config = _config(tmp_path, steps=1, max_empty=1)
    runtime = GroupRuntime([
        (2, True, False, (0, 1), None),
        (2, True, False, (2, 3), None),
        (0, True, True, (), AsyncStepResult(
            RunState.FAILED, 0, 0, 8, 0, False, "input sealed", source_positions=(0, 1, 2, 3),
        )),
    ])

    with pytest.raises(RuntimeError, match="group attempt limit 4 reached"):
        _run_trainer(config, runtime)

    assert len(runtime.submissions) == 4
    assert _manifest(config)["final_policy_version"] == 0


def test_group_driver_only_reserves_a_prefix_for_nonfinal_checkpoint(tmp_path):
    config = _config(tmp_path).model_copy(update={
        "train": {"ckpt_interval": 1},
        "schedule": {"checkpoint_prefetch_groups": 1},
    })
    runtime = GroupRuntime([
        (3, False, False, (0, 1), AsyncStepResult(
            RunState.COMMITTED, 1, 4, 0, 0, True, source_positions=(0, 1), checkpoint_saved=True,
        )),
        (2, False, False, (2, 3), AsyncStepResult(
            RunState.COMMITTED, 2, 4, 0, 0, True, source_positions=(2, 3), checkpoint_saved=True,
        )),
    ])
    _run_trainer(config, runtime)
    assert runtime.reservations == [2]
    assert len(runtime.submissions) == 4
