"""Compare direct and admitted RLTrainer schedules using the same CPU actions and committed cursor.

Sync uses the real controller, task bridge, packer and checkpoint service.
The engine, transfer and worker placement are recording fixtures. Async and
screened image tests supply transaction receipts to the native driver.
"""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.rl import test_async_group_driver as grouped
from tests.rl import test_candidate_resume as replay
from tests.rl import test_mini_image_budget as screened
from tests.rl import test_rl_trainer as facade
from tests.rl import test_trainer_service as trainer
from tests.rl.test_mini_image_budget import source as source
from tests.test_preflight_monitoring import _worker_files
from titaninfra.config import ClusterConfig, FunctionRubricConfig, SyncConfig, preflight
from titaninfra.config._execution import resolve_execution
from titaninfra.monitoring.experiment import performance_hparams
from titaninfra.planning.inputs import RLInputPlan
from titaninfra.rl import RLTrainer
from titaninfra.rl.scheduling.async_controller import AsyncStepResult
from titaninfra.rl.scheduling.controller import RunState
from titaninfra.rl.services.trainer import _default_batcher_factory


def _admit(monkeypatch, root, config):
    count = config.resources.allocated_gpu_count
    report = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=count))
    candidate = report.require_valid()
    path = root / "plan.json"
    path.write_text(report.to_json())
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", str(count))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(count))))
    return candidate.inputs


def _launch(monkeypatch, root, config, runtime, *, admitted):
    before = config.model_dump_json()
    monkeypatch.delenv("TITANINFRA_PLAN", raising=False)
    approved = _admit(monkeypatch, root, config) if admitted else None
    bindings = []

    class LocalDriver(RLTrainer):
        def _build_runtime(self, output):
            worker = super()._build_runtime(output)
            assert isinstance(self._inputs, RLInputPlan)
            bindings.append(self._inputs)
            if admitted:
                assert self._inputs is self._admitted.inputs
                assert self._inputs == approved
                worker.gpu_topology = _worker_files(self._admitted, output.identity, self._plan_devices)
                decision = resolve_execution(config.train, config.model, rl=config)
                bound = SimpleNamespace(training=decision, parallelism=config.model)
                worker.trainer_performance = performance_hparams(config.model, config.train, trainer_config=bound)
            else:
                assert self._admitted is None
            return worker

    driver = LocalDriver(config, hf_ckpt_path=facade._HF_CKPT_PATH, runtime_factory=facade._FakeRuntimeFactory(runtime))
    result = driver.run()
    (inputs,) = bindings
    assert driver._admitted is None and config.model_dump_json() == before
    return inputs, json.loads(Path(result.manifest_path).read_text())


def _sync(monkeypatch, root, cap, *, admitted, resume=None):
    root.mkdir()
    ckpt = str(root / "rl-ckpt")
    rubric = "_short_refill_reward" if cap else "_fixed_gap_reward"
    config = trainer._config(
        train=trainer._train(steps=2, dump_folder=str(root / "outputs"), ckpt_subdir=ckpt),
        algorithm=trainer._algorithm(max_candidate_groups=cap),
        environment=facade._environment(f"{facade.__name__}:_RecordingDataset.Config"),
        rubric=FunctionRubricConfig(fn=f"{replay.__name__}:{rubric}"),
        schedule=SyncConfig(max_consecutive_empty_steps=1),
    )
    restore = {}
    if resume:
        mirror, sidecar = resume
        trainer._write_sidecar(ckpt, 1, sidecar)
        restore = dict(num_completed_steps=1, restored_resume=deepcopy(mirror))
    job = trainer._make_service(monkeypatch, root, config=config, real_bridge=True, **restore)
    job.service._batcher_factory = lambda **kw: _default_batcher_factory(**{**kw, "pad_id": 0})
    runtime = replay._LocalRuntime(trainer._initialize(job), monkeypatch, interrupt=False)
    pulls = []
    monkeypatch.setattr(facade, "_RECORDED_PULLS", pulls)
    inputs, manifest = _launch(monkeypatch, root, config, runtime, admitted=admitted)
    assert inputs.update_target == ("bounded_refill" if cap else "fixed_draw")
    assert inputs.draw_limit is None and inputs.max_candidate_groups == (cap or 2)
    assert (inputs.prompt_groups, inputs.group_size, inputs.rollout_slots) == (2, 2, 4)
    rows = manifest["step_results"]
    # The fixed CPU generator returns one action token per sibling.
    counts = [call[2].item() for call in job.engine.calls if call[0] == "forward_backward"]
    assert counts == [row["accepted"] for row in rows if row["optimizer_updated"]]
    assert counts == [row["training_metrics"]["batch/num_loss_tokens"] for row in rows if row["optimizer_updated"]]
    assert job.transfer.send_calls == len(counts) == (1 if resume else 2)
    assert manifest["final_policy_version"] == 2
    final = trainer._read_sidecar(ckpt, 2)
    assert pulls == [f"arith-0-{i}" for i in range(final["data_cursor"])]
    return runtime, rows, final


@pytest.mark.parametrize("cap", [None, 4])
@pytest.mark.parametrize("admitted", [False, True])
def test_first_draw_after_empty_matches_fixed_action_replay(monkeypatch, tmp_path, cap, admitted):
    live, rows, end = _sync(monkeypatch, tmp_path / "live", cap, admitted=admitted)
    if cap:
        assert [row["refill_groups"] for row in rows] == [1, 2, 2]
        assert [row["accepted"] for row in rows] == [4, 0, 2]
        assert rows[-1]["candidate_budget_exhausted"]
        cursor = 7
    else:
        assert all("refill_groups" not in row for row in rows)
        assert [row["accepted"] for row in rows] == [0, 4, 0, 4]
        cursor = 6
    previous, empty, last = rows[-3:]
    assert previous["published_version"] == empty["committed_version"] == 1
    assert not empty["optimizer_updated"] and "published_version" not in empty
    mirror = live.job.engine.saved_resume_values[0]
    sidecar = trainer._read_sidecar(live.job.ckpt_root, 1)
    assert sidecar["step_serial"] == mirror["step_serial"] + 1
    assert sidecar["data_cursor"] == cursor
    # Switch launch paths at the barrier. Only the uncommitted suffix is generated.
    replayed, resumed, after = _sync(
        monkeypatch, tmp_path / "restart", cap, admitted=not admitted, resume=(mirror, sidecar)
    )
    assert replayed.initial_state == {**sidecar, "consecutive_empty": 1}
    (first,) = resumed
    assert first["sample_ids"] == [f"arith-0-{i}" for i in range(cursor, 11 if cap else 8)]
    for field in ("index", "sample_ids", "rewards", "accepted", "excluded", "published_version"):
        assert first[field] == last[field]
    prefix = f"g{sidecar['step_serial'] + 1}-"
    assert len(replayed.generator.seeds) == 2 * len(first["sample_ids"])
    assert replayed.generator.seeds == {k: v for k, v in live.generator.seeds.items() if k.startswith(prefix)}
    for field in ("data_cursor", "step_serial", "totals", "policy_version"):
        assert after[field] == end[field]


@pytest.mark.parametrize("admitted", [False, True])
def test_eligible_groups_skip_committed_positions_and_preserve_admission_order(monkeypatch, tmp_path, admitted):
    config = grouped._config(tmp_path)
    state = {
        "policy_version": 1,
        "step_serial": 1,
        "data_cursor": 2,
        "async_group_state": {"consumed_positions": {"3": "arith-0-3"}, "pending_groups": [{"position": 2}]},
    }
    commit = AsyncStepResult(RunState.COMMITTED, 2, 4, 0, 0, True, source_positions=(4, 2), checkpoint_saved=True)
    runtime = grouped.GroupRuntime([(2, True, False, (4, 2), commit)], initial_state=state)
    inputs, report = _launch(monkeypatch, tmp_path, config, runtime, admitted=admitted)
    assert inputs.update_target == "eligible_groups" and inputs.prompt_groups == 2
    assert runtime.submissions == [(2, "arith-0-2"), (4, "arith-0-4")]
    (row,) = report["step_results"]
    assert row["source_positions"] == [4, 2]
    assert row["sample_ids"] == ["arith-0-4", "arith-0-2"]
    assert row["index"] == 1 and "refill_groups" not in row


@pytest.mark.usefixtures("source")
@pytest.mark.parametrize("admitted", [False, True])
def test_screened_final_empty_counts_as_a_draw_only(monkeypatch, tmp_path, admitted):
    config = screened._recipe(tmp_path, 4)
    runtime = screened._Runtime([True, False], screened._initial(2, 1, empty=1))
    inputs, report = _launch(monkeypatch, tmp_path, config, runtime, admitted=admitted)
    assert inputs.update_target == "fixed_draw"
    assert inputs.draw_limit == report["target_draws"] == report["final_step_serial"] == 4
    ids = screened._ids(4)
    assert runtime.calls == [(ids[8:12], False), (ids[12:16], True)]
    assert report["effective_updates"] == 1 and report["final_policy_version"] == 2
    assert report["last_durable_checkpoint"] == 2 and report["final_data_cursor"] == 16


def test_stale_refill_override_stops_before_the_runtime(monkeypatch, tmp_path):
    config = facade._make_config(tmp_path)
    _admit(monkeypatch, tmp_path, config)
    changed = config.model_copy(update={"algorithm": {"max_candidate_groups": 3}})
    with pytest.raises(ValueError, match="plan is stale"):
        RLTrainer(changed, runtime_factory=lambda *_: pytest.fail("stale policy reached the runtime")).run()
