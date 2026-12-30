"""CPU-only Grain graph contracts. DCP restores delivery, not a captured device graph."""

import json
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F

from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_accelerator_graph import _engine, _pair
from tests.test_grain_cumulative_cpt import _record
from tests.test_grain_finite_text_tail import _source
from tests.test_grain_prepared_text import _ROOM, _WIDTH
from tests.test_grain_prepared_text import _config as _text
from tests.test_grain_resume import setup
from tests.test_grain_sentence_budget import _config
from tests.test_grain_unified_mix import build
from tests.test_grain_unified_mix_monitoring import _Engine
from tests.test_preflight_recovery import _seal
from titaninfra.checkpointing import grain as ck
from titaninfra.checkpointing.grain import _history, _plan_hash, logical, update_digest
from titaninfra.config._execution import GrainGraph, bind_grain_graph, grain_graph_schedule, resolve_execution
from titaninfra.data import grain_workers
from titaninfra.engine import grain
from titaninfra.planning.recovery import RecoveryPlan, plan_recovery


def _draw(loader, graph):
    update = loader.prepare_step()
    it = iter(loader)
    groups = [[next(it)] for _ in range(update.gas)]
    graph.validate_update(update, groups, stream_loss=True)
    rows = [
        (b.input, b.labels, b.positions, b.padding_mask, b.model_kwargs["loss_kwargs"]["stream_ids"]) for (b,) in groups
    ]
    return update, rows


@pytest.mark.parametrize("finite", [False, True], ids=["sentence", "quota_tail"])
def test_per_group_restart_preserves_each_draw_and_rechecks_its_group_count(tmp_path, finite):
    model, _ = _pair()
    if finite:
        cfg = replace(_source(tmp_path, [chr(65 + i) * 129 for i in range(5)], choose=5), global_batch_size=4)
        width, local = 128, 2
    else:
        cfg = _config(tmp_path, 1)
        width, local = 8, 1
    train = recipe(
        seq_len=width,
        local_batch_size=local,
        global_batch_size=cfg.global_batch_size,
        grain_budget_policy="cumulative",
        grain_end_policy=cfg.mode,
        shuffle=False,
        accelerator_graph="auto",
        logging={"metrics": {"stream_loss": True}},
        **({} if finite else {"steps": cfg.steps}),
    )
    execution = resolve_execution(train, model, streams=cfg.streams, graphs_supported=True)
    assert execution.mode == "per_group"
    log = tmp_path / "steps.jsonl"
    path = tmp_path / "loader"
    with build(cfg, width, local) as reader:
        schedule = grain_graph_schedule(train, model, dp=1, target=reader.target, execution=execution)
        graph = GrainGraph(**schedule["accelerator_graph"])
        assert graph.groups is None
        first, _ = _draw(reader, graph)
        refs = reader.planner.refs
        reader.commit(first.step)
        _record(log, reader, first, refs)
        saved = reader.state_dict()
        dcp.save({"dataloader": reader}, checkpoint_id=path, no_dist=True)
        second, expected = _draw(reader, graph)
        next_step = asdict(reader.pending)
        refs = reader.planner.refs
        reader.commit(second.step)
        _record(log, reader, second, refs)
        final = reader.state_dict()
        if finite:
            assert (first.gas, second.gas, second.dummy_slots) == (2, 1, width)
            assert reader.prepare_step() is None

    header = dict(step=1, dp=1, plan=_plan_hash(saved), next=update_digest(second), schedule=schedule)
    checkpoint = {"dataloader": saved, "info": header}
    restored = plan_recovery(model, train, dp=1, checkpoint=checkpoint, next_step=next_step)
    assert restored.graph_mode == "per_group" and restored.next_step_digest == second.plan_digest
    assert len(restored.row_indices[0]) == second.gas
    assert RecoveryPlan.from_report(asdict(restored)) == restored
    with pytest.raises(ValueError, match="graph_mode"):
        RecoveryPlan.from_report(asdict(restored) | {"graph_mode": "auto"})
    with build(replace(cfg, window=1), width, local) as reader:
        dcp.load({"dataloader": reader}, checkpoint_id=path, no_dist=True)
        assert reader.state_dict() == saved
        current, rows = _draw(reader, graph)
        assert current == second
        torch.testing.assert_close(rows, expected, rtol=0, atol=0)
        reader.commit(current.step)
        assert reader.state_dict() == final

    data = json.loads(final["data_plan"])
    history = dict(run="cpt", step=2, end=data["steps"], dp=1, boundaries={}, ancestors=[], schedule=schedule)
    lines = log.read_text().splitlines()
    _history(data, history, lines, 0, finite, 0)
    weighted = _seal(deepcopy(data) | {"weighted": True})
    with pytest.raises(ValueError, match="unweighted"):
        _history(weighted, history, lines, 0, finite, 0)
    # Extra dummy work preserves both the logical digest and slot balance.
    # It must still be rejected for either the prefix or the tail.
    for i in (0, 1):
        event = json.loads(lines[i])
        event["gas"] += 1
        event["dummy_slots"] += local * width
        event["physical_slots"] += local * width
        assert logical(event) == event["logical"]
        with pytest.raises(ValueError, match="group count"):
            _history(data, history, lines[:i] + [json.dumps(event)] + lines[i + 1 :], 0, finite, 0)

    changed = deepcopy(checkpoint)
    changed["info"]["schedule"]["accelerator_graph"]["groups"] = 2
    with pytest.raises(ValueError, match="schedule.accelerator_graph"):
        plan_recovery(model, train, dp=1, checkpoint=changed, next_step=next_step)
    with pytest.raises(ValueError, match="inconsistent Grain FULL"):
        _history(data, history | {"schedule": changed["info"]["schedule"]}, lines, 0, finite, 0)


def _text_attempt(stack, root, cfg, model, train, monkeypatch, *, attempt, preload):
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: _ROOM if preload else 0)
    choice = ck.select(train, setup(root))
    saved = choice.info["schedule"] if choice.info else None
    if saved:
        options = grain.resume_options(choice.data, train)
        cfg = replace(cfg, saved_target=options["saved_target"], saved_mix_unit=options["saved_mix_unit"])
    loader = stack.enter_context(build(cfg, _WIDTH))
    decision = resolve_execution(train, model, streams=cfg.streams, graphs_supported=True, saved_schedule=saved)
    assert decision.mode == "per_group" and not decision.pending
    # Check the native wrapper flags without invoking device capture.
    with monkeypatch.context() as patch:
        wrapper = _engine(patch, model, train.model_copy(update={"accelerator_graph": decision.mode}))
    config = wrapper.config
    grain.bind_schedule(config, train, loader)
    graph = bind_grain_graph(wrapper, train, model, loader, execution=decision)
    assert graph.groups is None
    # The real Qwen3 digit and period IDs fit in this CPU table without remapping.
    table = torch.nn.Embedding(32, 32)
    optim = config.optim.build(
        model_parts=[table], parallelism_context=NS(pp_enabled=False, get_optional_mesh=lambda _: None),
        training_steps=loader.main_steps, pp_has_last_stage=True,
    )
    engine = _Engine(
        model_parts=[table], num_completed_steps=0, device=table.weight.device, optim=optim, grain_graph=graph,
    )
    manager = engine.checkpointer = replace(config.checkpointer, folder=str(root / "checkpoints")).build(
        model_parts=[table], optimizers=optim.optimizers, lr_schedulers=optim.lr_schedulers,
        ema=None, sd_adapter=None, extra_states={"train_state": engine, "dataloader": loader},
    )
    stack.callback(manager.close)
    trainer = NS(
        engine=engine, config=config, dataloader=loader, metrics_processor=NS(scalars_enabled=False),
        output=NS(identity=NS(run_id="variable", attempt=attempt)),
        events=stack.enter_context((root / f"events-{attempt}").open("x")),
        grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
    )
    tx = trainer.transaction = ck.Transaction(trainer, choice, train, model_config=model, execution=decision)
    tx.validate(tx.load(manager.load))
    assert tx.schedule["accelerator_graph"] == asdict(graph)
    return trainer


def _advance_text(trainer):
    engine, loader = trainer.engine, trainer.dataloader
    (table,) = engine.model_parts
    (adam,) = engine.optim.optimizers.optimizers
    update = loader.prepare_step()
    rows = []

    def forward_backward(*, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        assert int(global_loss_token_counts) == int(global_routing_token_counts) == 256
        engine.optim.optimizers.zero_grad()
        engine.loss = torch.zeros(())
        for (batch,) in microbatch_groups:
            rows.append(tuple(t.tolist() for t in (batch.input, batch.labels, batch.positions, batch.padding_mask)))
            loss = F.cross_entropy(table(batch.input), batch.labels, reduction="sum") / global_loss_token_counts
            loss.backward()
            engine.loss.add_(loss.detach())
        return NS(loss=engine.loss, num_flops=1)

    engine.forward_backward = forward_backward
    initial = table.weight.detach().clone()
    grain.update(trainer, grain.dense_step, iter(loader))
    assert len(rows) == update.gas and not torch.equal(initial, table.weight)
    state = adam.state[table.weight]
    assert int(state["step"]) == engine.num_completed_steps == loader.index == update.step + 1
    assert table.weight.grad.norm() > 0
    observed = (engine.loss, table.weight.grad, table.weight.detach(), state)
    return update, rows, loader.state_dict(), ck.phase(trainer), deepcopy(observed)


@pytest.mark.parametrize("preload", [False, True], ids=["stream_to_preload", "preload_to_stream"])
def test_qwen3_variable_graph_full_restart_switches_delivery(tmp_path, monkeypatch, mtp_mesh, preload):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = _text(tmp_path, "cumulative")
    model, _ = _pair()
    train = recipe(
        steps=cfg.steps, seq_len=_WIDTH, global_batch_size=cfg.global_batch_size, shuffle=False,
        grain_budget_policy=cfg.budget_policy, grain_end_policy=cfg.mode, accelerator_graph="auto",
        optimizer={"implementation": "for-loop"}, ckpt_interval=5, keep_latest_k=0,
    )
    with torch.random.fork_rng(devices=[]), ExitStack() as stack:
        torch.random.default_generator.manual_seed(77)
        live = _text_attempt(stack, tmp_path, cfg, model, train, monkeypatch, attempt=1, preload=preload)
        prefix = [_advance_text(live)[0].gas for _ in range(5)]
        assert prefix == [2, 3, 2, 3, 2]
        stats = live.dataloader.worker_stats["cache"]["math"]
        assert bool(stats["row_hits"]) == preload
        assert stats["materialization"] == ("preload" if preload else "streaming")
        assert live.transaction.save(5)
        cursor = live.dataloader.state_dict()
        expected = [_advance_text(live) for _ in range(5)]
        assert [item[0].gas for item in expected] == [3, 2, 3, 2, 3]

    with torch.random.fork_rng(devices=[]), ExitStack() as stack:
        torch.random.default_generator.manual_seed(99)
        cold = _text_attempt(stack, tmp_path, cfg, model, train, monkeypatch, attempt=2, preload=not preload)
        assert cold.dataloader.state_dict() == cursor and cold.engine.num_completed_steps == 5
        selection = cold.transaction.selection
        assert ck.peek(cold) == selection.info["next"] == update_digest(expected[0][0])
        checkpoint = {"data": selection.data, "info": selection.info}
        restored = plan_recovery(
            model, train, dp=1, checkpoint=checkpoint, next_step=asdict(cold.dataloader.pending),
        )
        assert restored.graph_mode == "per_group" and restored.next_step_digest == expected[0][0].plan_digest
        with pytest.raises(ValueError, match="schedule.accelerator_graph"):
            plan_recovery(model, train.model_copy(update={"accelerator_graph": "off"}), dp=1, checkpoint=checkpoint)
        # The same cumulative cursor under an old eager seal must not acquire replay.
        legacy = dict(selection.info["schedule"])
        del legacy["accelerator_graph"]
        eager = {"data": selection.data, "info": selection.info | {"schedule": legacy}}
        assert plan_recovery(model, train, dp=1, checkpoint=eager).graph_mode == "off"
        with pytest.raises(ValueError, match="schedule.accelerator_graph"):
            replay = train.model_copy(update={"accelerator_graph": "per_group"})
            plan_recovery(model, replay, dp=1, checkpoint=eager)
        for reference in expected:
            actual = _advance_text(cold)
            assert actual[:-1] == reference[:-1]
            torch.testing.assert_close(actual[-1], reference[-1], rtol=0, atol=0)
        stats = cold.dataloader.worker_stats["cache"]["math"]
        assert bool(stats["row_hits"]) != preload
        assert stats["materialization"] == ("streaming" if preload else "preload")
