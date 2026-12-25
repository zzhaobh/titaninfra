"""Replay a cancelled refill through the real driver, controller and checkpoint service."""

import asyncio
import json
from copy import deepcopy

import pytest

from tests.rl import test_rl_trainer as facade
from tests.rl import test_trainer_service as trainer
from tests.rl.test_generator_pool import _FakeGenerator
from tests.rl.test_sync_request_topology import _factory
from titaninfra.config import FunctionRubricConfig, SyncConfig
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.types import RubricOutput


def _reward(sample, completion):
    # The first draw and its refill admit groups 0 and 2. All four groups
    # of the next draw are flat. A third draw can train on groups 7 and 9.
    first = completion.request_id.split("-")[2] == "0"
    return RubricOutput(
        reward=float(first and sample.sample_id in {"arith-0-0", "arith-0-2", "arith-0-7", "arith-0-9"})
    )


def _empty_tail(sample, completion):
    return _reward(sample, completion) if sample.sample_id in {"arith-0-0", "arith-0-2"} else RubricOutput(reward=0.0)


class _LocalRuntime:
    """Replace the worker transport with direct calls and retain the request seeds."""

    def __init__(self, job, monkeypatch, *, interrupt):
        self.job = job
        self.initial_state = trainer._run(job.service.resume_state())
        self.receiver = _FakeGenerator("local")
        self.rollout, self.generator = _factory(
            job.config, monkeypatch, attempt=1 + bool(self.initial_state["step_serial"])
        )
        self.generator.policy_version = self.initial_state["policy_version"]
        if interrupt:
            generate = self.generator.generate

            async def cancel_during_refill(request_id, token_ids):
                reply = await generate(request_id, token_ids)
                if request_id == "g3-9-0-19":
                    raise asyncio.CancelledError
                return reply

            self.generator.generate = cancel_during_refill
        self.controller = SyncController(
            rollout_service=self.rollout,
            trainer_service=job.service,
            generator_service=self.receiver,
            algorithm=job.config.algorithm,
            initial_state=self.initial_state,
        )

    def run_step(self, samples, **options):
        step = trainer._run(self.controller.run_step(samples, include_groups=True, **options))
        if step.published_version is not None:
            self.generator.policy_version = step.published_version
        return step

    def close(self):
        trainer._run(self.rollout.close())
        trainer._run(self.job.service.close())


def _attempt(monkeypatch, root, *, empty_tail, interrupt=False, source=None, short_refill=False, source_error=None):
    root.mkdir()
    ckpt = str(root / "rl-ckpt")
    rubric = "_short_refill_reward" if short_refill else "_empty_tail" if empty_tail else "_reward"
    recipe = trainer._config(
        train=trainer._train(steps=2, ckpt_interval=1, dump_folder=str(root / "outputs"), ckpt_subdir=ckpt),
        algorithm=trainer._algorithm(max_candidate_groups=4),
        environment=facade._environment(f"{facade.__name__}:_RecordingDataset.Config"),
        rubric=FunctionRubricConfig(fn=f"{__name__}:{rubric}"),
        schedule=SyncConfig(max_consecutive_empty_steps=1),
    )
    restore = {}
    if source is not None:
        # Copy the immutable physical mirror separately from the newer
        # on-disk sidecar. The cancelled draw must have changed neither.
        (mirror,) = source.job.engine.saved_resume_values
        trainer._write_sidecar(ckpt, 1, trainer._read_sidecar(source.job.ckpt_root, 1))
        restore = dict(num_completed_steps=1, restored_resume=deepcopy(mirror))
    job = trainer._initialize(trainer._make_service(monkeypatch, root, config=recipe, **restore))
    runtime = _LocalRuntime(job, monkeypatch, interrupt=interrupt)
    pulls = []
    monkeypatch.setattr(facade, "_RECORDED_PULLS", pulls)
    if source_error is not None:
        with pytest.raises(type(source_error)) as raised:
            facade._run_trainer(recipe, runtime)
        assert raised.value is source_error
    elif interrupt:
        with pytest.raises(asyncio.CancelledError):
            facade._run_trainer(recipe, runtime)
    elif empty_tail:
        with pytest.raises(RuntimeError, match="2 consecutive empty steps exceeded"):
            facade._run_trainer(recipe, runtime)
    else:
        result, _ = facade._run_trainer(recipe, runtime)
        assert result.steps == (2 if source is None else 1)
    assert job.engine.closed == 1
    runtime.manifest = json.loads((facade._only_run_dir(root) / "manifest.json").read_text())
    runtime.pulls = pulls
    return runtime


@pytest.mark.parametrize("empty_tail", [False, True])
def test_cancelled_refill_restarts_after_empty_sidecar_at_the_original_horizon(monkeypatch, tmp_path, empty_tail):
    reference = _attempt(monkeypatch, tmp_path / "continuous", empty_tail=empty_tail)
    before = _attempt(monkeypatch, tmp_path / "cancelled", empty_tail=empty_tail, interrupt=True)
    after = _attempt(monkeypatch, tmp_path / "resumed", empty_tail=empty_tail, source=before)
    (mirror,) = before.job.engine.saved_resume_values
    sidecar = trainer._read_sidecar(before.job.ckpt_root, 1)
    assert (mirror["step_serial"], mirror["data_cursor"]) == (1, 3)
    assert (sidecar["step_serial"], sidecar["data_cursor"]) == (2, 7)
    assert after.initial_state == {**sidecar, "consecutive_empty": 1}
    assert sidecar["totals"] == before.manifest["totals"] == {"accepted": 4, "excluded": 10, "pending": 0}
    assert (after.manifest["initial_policy_version"], after.manifest["initial_data_cursor"]) == (1, 7)

    end = 11 if empty_tail else 10
    stream = [f"arith-0-{i}" for i in range(end)]
    assert before.pulls == after.pulls == reference.pulls == stream
    first, empty, cancelled = before.manifest["step_results"]
    (last,) = after.manifest["step_results"]
    assert first["sample_ids"] == stream[:3] and first["published_version"] == 1
    assert empty["sample_ids"] == stream[3:7] and "published_version" not in empty
    assert cancelled["state"] == "failed" and cancelled["sample_ids"] == last["sample_ids"] == stream[7:]
    assert last["index"] == 2 and last["refill_groups"] == end - 9
    assert last["rewards"] == reference.manifest["step_results"][-1]["rewards"]
    requests = {f"g3-{i}-{k}-{2 * i + k + 1}" for i in range(7, end) for k in range(2)}
    assert set(after.generator.seeds) == requests
    assert after.generator.seeds == {key: reference.generator.seeds[key] for key in requests}
    assert before.generator.seeds["g3-9-0-19"] == after.generator.seeds["g3-9-0-19"]

    version = 1 if empty_tail else 2
    assert after.manifest["final_policy_version"] == reference.manifest["final_policy_version"] == version
    assert before.job.transfer.send_calls == 1
    assert after.job.transfer.send_calls == after.job.engine.num_completed_steps - 1 == version - 1
    assert [g.group_id for g in before.job.batcher.added] == ["g1-0", "g1-2"]
    assert [g.group_id for g in after.job.batcher.added] == ([] if empty_tail else ["g3-7", "g3-9"])
    final = trainer._read_sidecar(after.job.ckpt_root, version)
    control = trainer._read_sidecar(reference.job.ckpt_root, version)
    assert (final["data_cursor"], final["step_serial"]) == (end, 3)
    accepted = 4 * version
    assert final["totals"] == control["totals"] == after.manifest["totals"] == reference.manifest["totals"]
    assert final["totals"] == {"accepted": accepted, "excluded": 2 * end - accepted, "pending": 0}
    for key in ("weight_receipt", "weight_verification"):
        assert final[key]["policy_version"] == control[key]["policy_version"] == version
        assert final[key]["weight_version"] == control[key]["weight_version"] == str(version)
        if empty_tail:
            assert final[key] == sidecar[key]
    if empty_tail:
        assert not after.job.engine.saved_resume_values
        assert "published_version" not in last
    else:
        assert last["published_version"] == 2
        (saved,) = after.job.engine.saved_resume_values
        assert json.loads(json.dumps(saved)) == final


def _short_refill_reward(sample, completion):
    if sample.sample_id == "arith-0-7":
        return RubricOutput(reward=0.0)
    return _reward(sample, completion)


@pytest.mark.parametrize("read_count", [9, 10])
def test_refill_source_error_preserves_barrier_and_replays_until_real_eof(monkeypatch, tmp_path, read_count):
    # The first two draws commit v1, then refresh it through cursor 7.
    # Draw three has two flat groups (7, 8), so it requests both 9 and 10.
    from itertools import islice

    from titaninfra.rl.scheduling.controller import ControllerStateError

    build = facade._RecordingDataset.Config.build
    failure = OSError("candidate stream read failed")

    def broken(config):
        yield from islice(build(config), read_count)
        raise failure

    def finite(config):
        yield from islice(build(config), 10)

    monkeypatch.setattr(facade._RecordingDataset.Config, "build", broken)
    before = _attempt(monkeypatch, tmp_path / "broken", empty_tail=False, short_refill=True, source_error=failure)
    stream = [f"arith-0-{i}" for i in range(10)]
    assert before.pulls == stream[:read_count]
    first, empty, failed = before.manifest["step_results"]
    assert first["published_version"] == 1 and not empty["optimizer_updated"]
    assert failed["sample_ids"] == stream[7:read_count]
    assert failed["error"] == str(failure) and failed["state"] == "failed"
    assert not failed["optimizer_updated"] and "published_version" not in failed
    assert before.manifest["final_policy_version"] == before.job.transfer.send_calls == 1
    assert before.controller._data_cursor == 7
    (mirror,) = before.job.engine.saved_resume_values
    sidecar = trainer._read_sidecar(before.job.ckpt_root, 1)
    assert (mirror["step_serial"], mirror["data_cursor"]) == (1, 3)
    assert (sidecar["step_serial"], sidecar["data_cursor"]) == (2, 7)
    assert before.manifest["totals"] == sidecar["totals"] == {"accepted": 4, "excluded": 10, "pending": 0}
    assert not trainer._sidecar_path(before.job.ckpt_root, 2).exists()
    assert "g3-9-0-19" not in before.generator.seeds
    with pytest.raises(ControllerStateError, match="FAILED"):
        trainer._run(before.controller.run_step((), refill=lambda _: ()))

    # StopIteration before item 10 is an ordinary short refill. Group 9 is
    # consumed and published once, with the same request seeds as a clean run.
    monkeypatch.setattr(facade._RecordingDataset.Config, "build", finite)
    after = _attempt(monkeypatch, tmp_path / "restored", empty_tail=False, short_refill=True, source=before)
    direct = _attempt(monkeypatch, tmp_path / "direct", empty_tail=False, short_refill=True)
    assert after.initial_state == {**sidecar, "consecutive_empty": 1}
    assert after.pulls == direct.pulls == stream
    (last,) = after.manifest["step_results"]
    assert last["sample_ids"] == stream[7:]
    assert (last["candidate_groups"], last["refill_groups"], last["published_version"]) == (3, 1, 2)
    assert after.job.transfer.send_calls == 1
    for run, admitted in ((after, ["g3-9"]), (direct, ["g1-0", "g1-2", "g3-9"])):
        assert [call["num_prompts_per_train_step"] for call in run.job.batcher_factory_calls] == [2, 1]
        assert [group.group_id for group, _ in run.job.bridge_calls] == admitted
    expected = {rid: seed for rid, seed in direct.generator.seeds.items() if rid.startswith("g3-")}
    assert len(expected) == 6 and after.generator.seeds == expected
    assert all(before.generator.seeds[rid] == seed for rid, seed in expected.items() if rid in before.generator.seeds)
    final = trainer._read_sidecar(after.job.ckpt_root, 2)
    (saved,) = after.job.engine.saved_resume_values
    assert json.loads(json.dumps(saved)) == final
    assert (final["step_serial"], final["data_cursor"]) == (3, 10)
    assert final["totals"] == after.manifest["totals"] == direct.manifest["totals"]
    assert final["totals"] == {"accepted": 6, "excluded": 14, "pending": 0}


def _fixed_gap_reward(sample, completion):
    # Two prompts per draw. Updates at draws 2 and 4 reset the empty budget.
    trainable = sample.sample_id in {"arith-0-2", "arith-0-3", "arith-0-6", "arith-0-7"}
    return RubricOutput(reward=float(trainable and completion.request_id.split("-")[2] == "0"))


def test_fixed_sync_restore_counts_only_empties_since_last_update(monkeypatch, tmp_path):
    """An empty before v1, another before v2, then two consecutive failures."""
    snapshots = {}

    def run(name, version=0, serial=0):
        root = tmp_path / name
        root.mkdir()
        ckpt = str(root / "rl-ckpt")
        recipe = trainer._config(
            train=trainer._train(steps=3, ckpt_interval=1, dump_folder=str(root / "outputs"), ckpt_subdir=ckpt),
            environment=facade._environment(f"{facade.__name__}:_RecordingDataset.Config"),
            rubric=FunctionRubricConfig(fn=f"{__name__}:_fixed_gap_reward"),
            schedule=SyncConfig(max_consecutive_empty_steps=1),
        )
        mirror = None
        if version:
            mirror, sidecar = snapshots[serial]
            trainer._write_sidecar(ckpt, version, sidecar)
        job = trainer._initialize(trainer._make_service(
            monkeypatch, root, config=recipe, num_completed_steps=version, restored_resume=deepcopy(mirror)
        ))
        runtime = _LocalRuntime(job, monkeypatch, interrupt=False)
        if version:
            assert runtime.initial_state == {**sidecar, "consecutive_empty": serial - mirror["step_serial"]}
            assert "consecutive_empty" not in job.service._resume_state.value
        else:
            step = runtime.run_step

            def record(samples, **kwargs):
                result = step(samples, **kwargs)
                v = result.committed_version
                if v and not result.optimizer_updated:
                    side = trainer._read_sidecar(ckpt, v)
                    physical = job.engine.saved_resume_values[-1]
                    assert "consecutive_empty" not in side and "consecutive_empty" not in physical
                    snapshots[side["step_serial"]] = deepcopy(physical), side
                return result

            monkeypatch.setattr(runtime, "run_step", record)
        pulls = []
        monkeypatch.setattr(facade, "_RECORDED_PULLS", pulls)
        message = "already exceeded" if serial == 6 else "2 consecutive empty steps exceeded"
        with pytest.raises(RuntimeError, match=message):
            facade._run_trainer(recipe, runtime)
        assert job.engine.closed == 1
        if serial == 6:
            assert not pulls and not runtime.generator.seeds and not job.transfer.send_calls
            return
        assert pulls == [f"arith-0-{i}" for i in range(12)]
        assert job.transfer.send_calls == 2 - version
        final = trainer._read_sidecar(ckpt, 2)
        assert (final["step_serial"], final["data_cursor"]) == (6, 12)
        assert final["totals"] == {"accepted": 8, "excluded": 16, "pending": 0}
        assert "consecutive_empty" not in final
        return runtime.generator.seeds

    seeds = run("continuous")
    assert {s: p["step_serial"] for s, (p, _) in snapshots.items()} == {3: 2, 5: 4, 6: 4}
    for version, serial in ((1, 3), (2, 5)):
        expected = {k: v for k, v in seeds.items() if int(k.split("-")[0][1:]) > serial}
        assert run(f"restored-{version}", version, serial) == expected
    run("exhausted", 2, 6)
