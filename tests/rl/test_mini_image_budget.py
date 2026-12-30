"""Exercise the native RLTrainer loop with a finite screened Mini image stream.

The runtime seam supplies transaction receipts. No training, renderer or
accelerator behavior is inferred from these controller tests.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.rl import test_rl_trainer as facade
from titaninfra.rl import RLTrainer
from titaninfra.rl import trainer as driver
from titaninfra.rl.scheduling.controller import RunState, StepResult
from titaninfra.rl.types import Sample


def _ids(draws):
    # An explicitly non-source order catches accidental sorting.
    return [f"geometry3k:train:{i}" for i in range(draws * 4, 0, -1)]


def _recipe(tmp_path, draws):
    from recipes.inkling2_mini.grpo import geometry3k_config

    cfg = geometry3k_config(path=str(tmp_path / "geometry"), train_ids=_ids(draws), output=str(tmp_path / "outputs"))
    # The CPU controller double does not return raw rollout groups.
    return cfg.model_copy(update={"train": {"logging": {"enabled": False, "rl": {"record_rollouts": False}}}})


def _initial(draws, version, *, empty=0):
    return {
        "policy_version": version,
        "data_cursor": draws * 4,
        "step_serial": draws,
        "totals": {"accepted": version * 3, "excluded": draws * 16 - version * 3, "pending": 0},
        "consecutive_empty": empty,
    }


@pytest.fixture
def source(monkeypatch):
    pulled = []

    def resolve(_dataset, kwargs):
        ids = kwargs["train_ids"]
        assert kwargs["split"] == "train"
        for sid in ids:
            pulled.append(sid)
            yield Sample(sample_id=sid, messages=({"role": "user", "content": "fixture"},))
        pytest.fail("finite screen was read past its final ID")

    monkeypatch.setattr(driver, "_resolve_dataset_iterator", resolve)
    return pulled


class _Runtime:
    def __init__(self, updates, initial=None):
        self.initial_state = initial
        self.version = (initial or {}).get("policy_version", 0)
        self.updates = iter(updates)
        self.calls = []
        self.closed = 0

    def run_step(self, samples, *, force_checkpoint=False):
        updated = next(self.updates)
        self.calls.append(([s.sample_id for s in samples], force_checkpoint))
        self.version += int(updated)
        return StepResult(
            state=RunState.COMMITTED,
            committed_version=self.version,
            accepted=3 if updated else 0,
            excluded=13 if updated else 16,
            pending=0,
            optimizer_updated=updated,
            checkpoint_saved=force_checkpoint and self.version > 0,
            trained_version=self.version if updated else None,
            published_version=self.version if updated else None,
        )

    def close(self):
        self.closed += 1


def _run(config, runtime):
    def create(recipe, _path):
        assert recipe.rollout.effort is None and recipe.renderer.reasoning_effort is None
        return runtime

    return RLTrainer(config, hf_ckpt_path="/unused-base", runtime_factory=create).run()


@pytest.mark.parametrize("last_update", [False, True])
def test_exact_screen_stops_after_twenty_draws_and_forces_final_checkpoint(tmp_path, source, last_update):
    cfg = _recipe(tmp_path, 20)
    runtime = _Runtime([False] * 10 + [True] + [False] * 8 + [last_update])
    result = _run(cfg, runtime)
    assert runtime.closed == 1 and source == _ids(20)
    assert runtime.calls == [(source[4 * i : 4 * i + 4], i == 19) for i in range(20)]
    assert result.final_policy_version == result.steps == 1 + int(last_update)
    report = json.loads(Path(result.manifest_path).read_bytes())
    assert report["target_draws"] == report["final_step_serial"] == 20
    assert report["initial_data_cursor"] == report["initial_step_serial"] == 0
    assert report["final_data_cursor"] == 80
    assert report["effective_updates"] == report["last_durable_checkpoint"] == result.steps
    assert report["totals"] == _initial(20, result.steps)["totals"]
    assert report["step_results"][-1]["checkpoint_saved"] is True
    assert report["step_results"][-1]["optimizer_updated"] is last_update


@pytest.mark.parametrize(
    "initial,updates",
    [
        (_initial(2, 1, empty=1), [True, False]),
        (_initial(2, 1, empty=1), [False, False]),
        (_initial(1, 0, empty=1), [False, True, False]),
        (_initial(4, 1, empty=3), []),
    ],
)
def test_restart_consumes_only_remaining_draws_even_if_last_was_empty(tmp_path, source, initial, updates):
    runtime = _Runtime(updates, initial)
    result = _run(_recipe(tmp_path, 4), runtime)
    assert source == (_ids(4) if updates else [])
    remaining = _ids(4)[initial["data_cursor"] :]
    assert [sid for batch, _ in runtime.calls for sid in batch] == remaining
    assert [force for _, force in runtime.calls] == [i == len(updates) - 1 for i in range(len(updates))]
    assert result.steps == sum(updates)
    assert result.final_policy_version == initial["policy_version"] + sum(updates)
    report = json.loads(Path(result.manifest_path).read_bytes())
    assert report["initial_data_cursor"] == initial["data_cursor"]
    assert report["initial_step_serial"] == initial["step_serial"]
    assert report["final_step_serial"] == 4 and report["final_data_cursor"] == 16
    assert report["last_durable_checkpoint"] == result.final_policy_version
    assert report["totals"] == _initial(4, result.final_policy_version)["totals"]
    assert [r["index"] for r in report["step_results"]] == list(range(initial["step_serial"], 4))


@pytest.mark.parametrize("consumed", [0, 20])
def test_all_empty_screen_is_exhausted_but_not_successful(tmp_path, source, consumed):
    runtime = _Runtime([False] * (20 - consumed), _initial(consumed, 0, empty=consumed))
    with pytest.raises(RuntimeError, match="without an optimizer update"):
        _run(_recipe(tmp_path, 20), runtime)
    assert source == (_ids(20) if not consumed else []) and runtime.closed == 1
    report = json.loads((facade._only_run_dir(tmp_path) / "manifest.json").read_bytes())
    assert report["failures"] and report["effective_updates"] == report["final_policy_version"] == 0
    assert report["final_data_cursor"] == 80 and report["last_durable_checkpoint"] is None
    assert report["totals"] == _initial(20, 0)["totals"]
    assert len(report["step_results"]) == 20 - consumed


@pytest.mark.parametrize(
    "bad",
    [
        {"data_cursor": 7},
        {"step_serial": 3},
        {"policy_version": 3},
        {"consecutive_empty": 2},
        {"totals": {"accepted": 0, "excluded": 32, "pending": 0}},
        {"totals": {"accepted": 1, "excluded": 31, "pending": 0}},
        {"totals": {"accepted": 4, "excluded": 27, "pending": 1}},
        {"totals": {"accepted": 4, "excluded": 27, "pending": 0}},
        _initial(5, 2),
    ],
)
def test_bad_restore_stops_before_reading_data(tmp_path, source, bad):
    runtime = _Runtime([], {**_initial(2, 1), **bad})
    with pytest.raises(ValueError, match="data_cursor"):
        _run(_recipe(tmp_path, 4), runtime)
    assert not source and not runtime.calls and runtime.closed == 1


@pytest.mark.parametrize("swap", [0, 4])
def test_reordered_restore_prefix_or_next_draw_fails_before_rollout(tmp_path, monkeypatch, swap):
    def reordered(_dataset, kwargs):
        ids = list(kwargs["train_ids"])
        ids[swap], ids[swap + 1] = ids[swap + 1], ids[swap]
        return iter(Sample(sid, ({"role": "user", "content": "fixture"},)) for sid in ids)

    monkeypatch.setattr(driver, "_resolve_dataset_iterator", reordered)
    runtime = _Runtime([], _initial(1, 1))
    with pytest.raises(ValueError, match="ordered train_ids"):
        _run(_recipe(tmp_path, 2), runtime)
    assert not runtime.calls and runtime.closed == 1
    report = json.loads((facade._only_run_dir(tmp_path) / "manifest.json").read_bytes())
    assert report["final_data_cursor"] == 4
    assert [record["index"] for record in report["step_results"]] == ([1] if swap else [])


@pytest.mark.parametrize(
    "changes",
    [
        {"checkpoint_saved": False},
        {"checkpoint_saved": None},
        {"published_version": 0},
        {"trained_version": True},
        {"committed_version": 2},
        {"accepted": 1, "excluded": 15},
    ],
)
def test_checkpoint_and_version_receipts_must_be_real(tmp_path, source, changes):
    class Broken(_Runtime):
        def run_step(self, *args, **kwargs):
            return replace(super().run_step(*args, **kwargs), **changes)

    runtime = Broken([True])
    with pytest.raises(RuntimeError, match="durable checkpoint|committed policy"):
        _run(_recipe(tmp_path, 1), runtime)
    assert source == _ids(1) and runtime.closed == 1


def test_last_empty_draw_still_needs_durable_cursor(tmp_path, source):
    class Broken(_Runtime):
        def run_step(self, *args, **kwargs):
            return replace(super().run_step(*args, **kwargs), checkpoint_saved=False)

    runtime = Broken([True, False])
    with pytest.raises(RuntimeError, match="durable checkpoint"):
        _run(_recipe(tmp_path, 2), runtime)
    assert runtime.calls == [(source[:4], False), (source[4:], True)]
    report = json.loads((facade._only_run_dir(tmp_path) / "manifest.json").read_bytes())
    assert report["last_durable_checkpoint"] is None
    assert report["final_policy_version"] == 1 and report["final_data_cursor"] == 8


def test_other_sync_recipes_still_target_optimizer_updates(tmp_path):
    config = facade._make_config(tmp_path)
    runtime = facade._FakeRuntime([facade._empty_step(), facade._committed(1), facade._committed(2)])
    result, _ = facade._run_trainer(config, runtime)
    assert result.steps == 2 and len(runtime.received_sample_batches) == 3
    assert "target_draws" not in json.loads(Path(result.manifest_path).read_bytes())
