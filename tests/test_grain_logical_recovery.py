"""Restore logical record batches independently of physical delivery and speculative reads."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_async_prefetch import _pipeline
from tests.test_grain_record_loader import _SIZE, _reader
from tests.test_grain_record_recovery import _ordered, _recover, _verify
from tests.test_preflight_recovery import _digest, _seal
from titaninfra.checkpointing.grain import peek, update_digest
from titaninfra.planning.admission import verify_grain_step


def _effective(step):
    tokens = []
    weights = []
    for batch in step.full:
        valid = ~batch.padding_mask
        tokens.append(torch.stack((batch.input, batch.labels, batch.positions))[:, valid])
        weights.append(batch.model_kwargs["loss_kwargs"]["loss_weights"][valid])
    return torch.cat(tokens, dim=1), torch.cat(weights)


def test_uncommitted_record_prefetch_and_resized_cold_admission(tmp_path):
    # Six admitted records. Update two crosses a repeat between waves.
    cfg = _ordered(tmp_path, repeat=4)
    path = Path(cfg.streams[0].local)
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:7]))
    checkpoint = tmp_path / "committed"
    with _reader(cfg, local=4) as loader, _pipeline(loader) as pipe:
        pipe.commit(pipe.acquire())
        committed = pipe.state_dict()
        active = pipe.acquire()
        queued, _, private = pipe._future.result(timeout=30)
        assert [ref.spans[0].occurrence.epoch for ref in active.refs] == [0, 0, 1, 1]
        assert json.loads(private)["planner"]["cursor"]["step"] == 3
        assert pipe.index == 1 and pipe.state_dict() == committed
        dcp.save({"dataloader": pipe}, checkpoint_id=checkpoint, no_dist=True)

    # Placement can change. Neither pending update is a committed draw.
    resize = _recover(committed, active.plan, dp=2, local=1)
    assert resize.row_indices == (((0,), (2,)), ((1,), (3,)))
    assert resize.next_step_digest == active.plan.digest
    with _reader(cfg, local=2) as loader, _pipeline(loader) as cold:
        dcp.load({"dataloader": cold}, checkpoint_id=checkpoint, no_dist=True)
        assert cold.state_dict() == committed
        for expected in (active, queued):
            saved = cold.state_dict()
            recovery = _recover(saved, expected.plan, dp=1, local=2)
            assert recovery.row_indices == (((0, 1), (2, 3)),)
            candidate = SimpleNamespace(
                recovery=recovery, mesh=SimpleNamespace(dp=1),
                inputs=SimpleNamespace(tokens_per_microbatch_per_dp_rank=2 * _SIZE),
            )
            actual = cold.acquire()
            trainer = SimpleNamespace(
                dataloader=cold, config=SimpleNamespace(training=SimpleNamespace(steps=cold.main_steps)),
            )
            assert peek(trainer) == update_digest(expected.update)
            verify_grain_step(candidate, SimpleNamespace(info={"step": cold.index}), cold)
            assert actual.plan == expected.plan and actual.refs == expected.refs
            assert actual.update == replace(expected.update, gas=2)
            assert cold.state_dict() == saved
            assert all(torch.equal(x, y) for x, y in zip(_effective(actual), _effective(expected), strict=True))
            cold.commit(actual)
        assert cold.state_dict()["data_plan"] == private


def test_record_recovery_rejects_conflicting_prior_ledger_and_token_sampler(tmp_path):
    cfg = _ordered(tmp_path, repeat=2)
    with _reader(cfg) as loader, _pipeline(loader, enabled=False) as pipe:
        for _ in range(2):
            pipe.commit(pipe.acquire())
        state = json.loads(pipe.state_dict()["data_plan"])
        following = pipe.acquire().plan
    assert _recover(state, following, dp=1, local=4).cursor == (2, 0, 8, 7)
    for path, value in (
        (("trained", "chat", 2), 2),  # Two physical rows cannot replace four records.
        (("trained", "chat", 0), 4 * _SIZE),  # Allocated slots are not effective tokens.
        (("trained", "chat", 1), state["planner"]["trained"]["chat"][1] - 3),  # Below one label per record.
        (("started", "chat"), 2),
        (("state", "positions", "chat", 0), 2),
    ):
        changed = deepcopy(state)
        anchor = changed["planner"]["anchor"]
        entry = anchor["previous"]
        for key in path[:-1]:
            entry = entry[key]
        entry[path[-1]] = value
        anchor["binding"] = _digest((anchor["previous"], anchor["step_digest"]))
        with pytest.raises(ValueError, match="record|logical budget"):
            _recover(_seal(changed), following, dp=1, local=4)

    for marker, value in (("preload_v2", True), ("packed_trace", "1" * 64), ("continuous_interleaved", ["chat"])):
        changed = deepcopy(state)
        changed[marker] = value
        if marker == "preload_v2":
            changed["planner"][marker] = True
        with pytest.raises(ValueError, match="record_batch_size"):
            _recover({"data": _seal(changed), "info": {"dp": 1}}, following, dp=1, local=4)


def test_record_resize_rejects_invalid_isolation_and_changed_pairs(tmp_path):
    from tests.test_grain_loader_cumulative import consume
    from titaninfra.planning.inputs import place_grain_rows

    cfg = _ordered(tmp_path, repeat=1.5)
    with _reader(cfg, local=2) as old:
        old.commit(consume(old).step)
        saved = old.state_dict()
        original = consume(old)
        plan = old.pending
        legacy = _recover(saved, plan, dp=1, local=2)
        assert legacy.row_indices == old.record_placement == (((0, 1), (2, 3)),)
        with pytest.raises(ValueError, match="divisible"):
            _recover(saved, plan, dp=3, local=2)
        with _reader(cfg, local=2) as cold:
            cold.load_state_dict(saved)
            with pytest.raises(ValueError, match="isolation"):
                cold.prepare_step(record_isolation="varlen")
            assert cold.pending is None and cold.state_dict() == saved
            assert cold.prepare_step(record_isolation="flex") == original
            assert cold.pending == plan and cold.record_placement != legacy.row_indices
            # Neither the logical step nor the rank denominator detects a
            # stale physical order on DP1. Verify the placement before draw.
            selection = SimpleNamespace(info={"step": cold.index})
            candidate = SimpleNamespace(
                recovery=legacy, mesh=SimpleNamespace(dp=1),
                inputs=SimpleNamespace(tokens_per_microbatch_per_dp_rank=2 * _SIZE),
            )
            with pytest.raises(ValueError, match="placement"):
                verify_grain_step(candidate, selection, cold)
            grid = place_grain_rows(plan, dp=1, local_batch_size=2, record_batch_size=4, balance_records=True)
            candidate.recovery = replace(legacy, row_indices=grid)
            verify_grain_step(candidate, selection, cold)
            with patch.object(cold, "record_placement", None), pytest.raises(ValueError, match="placement"):
                verify_grain_step(candidate, selection, cold)
            assert cold.drawn == 0 and cold.state_dict() == saved
            assert consume(cold) == original
            indices = [i for wave in cold.record_placement[0] for i in wave]
            assert sorted(indices) == [0, 1, 2, 3]
            for field in ("input", "labels", "positions", "padding_mask"):
                source = torch.cat([getattr(b, field) for b in old.batches]).view(4, _SIZE)
                actual = torch.cat([getattr(b, field) for b in cold.batches]).view(4, _SIZE)
                assert torch.equal(actual, source[indices])
            # Reassigning the same records can preserve every token count.
            # It cannot change the placement after workers seal the batches.
            cold.record_placement = legacy.row_indices
            with pytest.raises(ValueError, match="invalid commit"):
                cold.commit(original.step)
            assert cold.state_dict() == saved


def _proportional_text(root, *, length=11, **options):
    from tests.test_grain_loader import Text, config
    from tests.test_grain_plan import stream

    sources = [
        stream(root, [chr(65 + i) * length for i in range(n)], sid, proportion=share, pack_strategy="hard_truncate").config
        for sid, n, share in (("z", 1, 0.5), ("b", 3, 0.25), ("a", 9, 0.25))
    ]
    defaults = dict(mode="infinite", steps=5, global_batch_size=4, shuffle=True, seed=15, lookahead=2)
    return config(
        sources[0], streams=sources, processors=[Text] * 3, asset_files=[(__file__,)] * 3, **(defaults | options)
    )


def _mix_peers(rank, root, cfg, saved, expected, committed):
    from titaninfra.planning.inputs import place_grain_rows

    dist.init_process_group(
        "gloo", init_method=(root / "mix-resize").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        with _reader(cfg, size=8, dp=2, rank=rank, local=2) as cold:
            dcp.load({"dataloader": cold}, checkpoint_id=root / "mixed")
            assert cold.state_dict() == saved
            for step, hashes in expected:
                actual = cold.prepare_step()
                assert cold.pending == step and actual.plan_digest == step.digest and actual.gas == 1
                batch = next(iter(cold))
                counts = torch.stack(((~batch.padding_mask).sum(), batch.labels.ne(-100).sum()))
                assert counts.tolist() == [actual.rank_inputs[rank], actual.rank_losses[rank]]
                dist.all_reduce(counts)
                assert counts.tolist() == [step.global_input_tokens, step.global_loss_tokens]
                assert counts.tolist() == [actual.global_input_tokens, actual.global_loss_tokens]
                indices = place_grain_rows(step, dp=2, local_batch_size=2)[rank][0]
                assert actual.row_hashes == hashes
                assert actual.rank_inputs[rank] == sum(step.rows[i].input_tokens for i in indices)
                cold.commit(actual.step)
            assert cold.state_dict()["data_plan"] == committed
    finally:
        dist.destroy_process_group()


def test_stream_epochs_resize_and_discard_uncommitted_lookahead(tmp_path):
    from dataclasses import asdict

    from tests.test_preflight_recovery import _plan

    cfg = _proportional_text(tmp_path)
    path = tmp_path / "mixed"
    with _reader(cfg, size=8) as live, _pipeline(live) as pipe:
        pipe.commit(pipe.acquire())
        saved = pipe.state_dict()
        active = pipe.acquire()
        queued, _, private = pipe._future.result(timeout=30)
        assert pipe.state_dict() == saved
        cursor = json.loads(saved["data_plan"])["planner"]
        assert cursor["state"]["positions"]["z"] == [1, 7]
        assert cursor["state"]["consumed"] == {"z": 16, "b": 8, "a": 8}
        dcp.save({"dataloader": pipe}, checkpoint_id=path, no_dist=True)

    # Rejected optimizer update and its speculative successor both replay.
    # Only a microbatch split or DP placement may change here.
    for dp in (1, 2, 4):
        projected = _plan(
            saved, dp=dp, local_batch_size=1, global_batch_size=4, grain_end_policy="infinite",
            steps=cfg.steps, next_step=asdict(active.plan),
        )
        assert projected.cursor == (1, 0, 4, 3)
        assert projected.next_step_digest == active.plan.digest
    with _reader(cfg, local=2, size=8) as loader, _pipeline(loader) as cold:
        dcp.load({"dataloader": cold}, checkpoint_id=path, no_dist=True)
        assert cold.state_dict() == saved
        for expected in (active, queued):
            actual = cold.acquire()
            assert actual.plan == expected.plan and actual.refs == expected.refs
            assert actual.update == replace(expected.update, gas=2)
            cold.commit(actual)
        assert cold.state_dict()["data_plan"] == private
    draws = [(step.plan, step.update.row_hashes) for step in (active, queued)]
    torch.multiprocessing.spawn(_mix_peers, args=(tmp_path, cfg, saved, draws, private), nprocs=2)


def test_legacy_mix_survives_second_native_restore(tmp_path):
    from tests.conftest import make_test_train_config
    from tests.test_grain_loader_cumulative import consume
    from titaninfra.engine.grain import resume_options

    # A global epoch used to emit a short final row at local EOF. Give
    # each old source a whole shifted row per record so every exact step fits.
    old = _proportional_text(tmp_path, length=9, saved_rollover="legacy")
    train = make_test_train_config(
        steps=old.steps, seq_len=8, grain_end_policy="infinite", scheduler={"warmup_steps": 0}
    )
    with _reader(old, size=8) as control:
        control.commit(consume(control).step)
        for _ in range(2):
            saved = control.state_dict()
            data = json.loads(saved["data_plan"])
            assert data["mode"] == "infinite" and "rollover" not in data["planner"]
            options = resume_options(data, train)
            assert options["saved_rollover"] == "legacy"
            cfg = replace(
                old, saved_rollover=options["saved_rollover"],
                saved_mix_unit=options["saved_mix_unit"],
            )
            with _reader(cfg, size=8) as cold:
                assert cold.planner.key == control.planner.key
                cold.load_state_dict(saved)
                expected = consume(control)
                assert consume(cold) == expected
                cold.commit(expected.step)
                control.commit(expected.step)
                assert cold.state_dict() == control.state_dict()


def test_resealed_rollover_damage_is_rejected_before_read_ahead(tmp_path):
    from tests.test_grain_loader_cumulative import consume
    from tests.test_preflight_recovery import _plan
    from titaninfra.planning.recovery import check_grain_graph_data

    cfg = _proportional_text(tmp_path)
    with _reader(cfg, size=8) as live:
        live.commit(consume(live).step)
        current = json.loads(live.state_dict()["data_plan"])
    check_grain_graph_data(current)
    legacy = deepcopy(current)
    del legacy["planner"]["rollover"]
    with pytest.raises(ValueError, match="accelerator_graph"):
        check_grain_graph_data(legacy)
    for mutate in ("unknown", "counts", "partial"):
        broken = deepcopy(current)
        planner = broken["planner"]
        if mutate == "unknown":
            planner["rollover"] = "stream-v2"
        elif mutate == "counts":
            planner["state"]["consumed"]["z"] -= 1
        else:
            planner["state"]["positions"]["z"][1] = 99
        broken = _seal(broken)
        with pytest.raises(ValueError, match="rollover"):
            _plan(broken, grain_end_policy=broken["mode"], steps=cfg.steps)
        with _reader(cfg, size=8) as cold, pytest.raises(ValueError, match="rollover"):
            cold.load_state_dict({"data_plan": json.dumps(broken, sort_keys=True, separators=(",", ":")).encode()})


@pytest.mark.parametrize("field", ["mode", "grain_end_policy"])
def test_retired_cursor_rejected_even_with_infinite_override(tmp_path, field):
    from tests.conftest import make_test_train_config
    from tests.test_grain_loader_cumulative import consume
    from tests.test_preflight_recovery import _plan
    from titaninfra.checkpointing.grain import _plans
    from titaninfra.engine.grain import resume_options

    cfg = _proportional_text(tmp_path)
    train = make_test_train_config(
        steps=cfg.steps, seq_len=8, grain_end_policy="infinite", scheduler={"warmup_steps": 0}
    )
    with _reader(cfg, size=8) as reader:
        reader.commit(consume(reader).step)
        saved = reader.state_dict()
        data = json.loads(saved["data_plan"])
        data[field] = "cycle"
        retired = _seal(data)
        raw = json.dumps(retired, sort_keys=True, separators=(",", ":")).encode()
        with pytest.raises(ValueError, match="cycle"):
            _plan({"data_plan": raw}, grain_end_policy="infinite", steps=cfg.steps)
        with pytest.raises(ValueError, match="cycle"):
            resume_options(retired, train)
        with pytest.raises(ValueError, match="cycle"):
            _plans({"data_plan": raw})
        with pytest.raises(ValueError, match="cycle"):
            reader.load_state_dict({"data_plan": raw})
        assert reader.state_dict() == saved
    with pytest.raises(ValueError, match="cycle"):
        _reader(replace(cfg, mode="cycle"), size=8)


def test_balanced_mini_image_journal_after_legacy_prefix(tmp_path):
    from tests.test_grain_loader_cumulative import consume
    from tests.test_grain_record_recovery import _commit
    from tests.test_grain_record_workers import WIDTH, _config, _png
    from titaninfra.checkpointing.grain import _history
    from titaninfra.engine.grain import _commit_update

    cfg = _config(tmp_path / "images.parquet", "choose", _png)
    stream = cfg.streams[0].model_copy(update={"choose": None, "repeat": 2})
    cfg = replace(cfg, streams=[stream], global_batch_size=4, num_workers=0)
    path = tmp_path / "journal"
    with path.open("x") as log, _reader(cfg, local=2, size=WIDTH) as original:
        _commit(original, log)
        saved = original.state_dict()
    parent = _digest(saved["data_plan"].decode())
    with path.open("a") as log, _reader(cfg, local=2, size=WIDTH) as restored:
        restored.bind_record_isolation("flex")
        restored.load_state_dict(saved)
        trainer = SimpleNamespace(
            transaction=SimpleNamespace(
                run="records", selection=SimpleNamespace(info={"step": 1}, receipt=parent), seen={},
            ),
            output=SimpleNamespace(identity=SimpleNamespace(attempt=2)), dataloader=restored, events=log,
        )
        update = consume(restored)
        _commit_update(trainer, restored, update, {"lr": 1e-4})
        data = json.loads(restored.state_dict()["data_plan"])
    info = dict(
        run="records", step=2, end=2, auto=True, calibration=0, dp=1,
        boundaries={parent: 1}, ancestors=[parent], schedule={}, record_layout="pairs-v1",
    )
    events = path.read_text().splitlines()
    _history(data, info, events, 0, True, 0)
    assert "record_placement" not in json.loads(events[0])
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _history(data, info | {"record_layout": "pairs-v2"}, events, 0, True, 0)
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _verify(json.loads(saved["data_plan"]), [json.loads(events[0])], balanced=True)
    current = json.loads(events[1])
    costs = current["record_costs"]
    assert len({tuple(c) for c in costs}) == 1 and costs[0][1] > 0
    # With equal lengths the visual cost breaks ties. Totals and logical
    # identities alone cannot distinguish this from the sealed mapping.
    costs[-1][1] += 1
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _history(data, info, [events[0], json.dumps(current)], 0, True, 0)


def _record_model():
    from tests.conftest import make_test_model_config
    from tests.grain_train_support import recipe
    from tests.training_controls import build_ordinary_config
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.planning.inputs import resolve_grain_isolation

    train = recipe(
        seq_len=_SIZE, local_batch_size=2, global_batch_size=4, shuffle=False,
        grain_budget_policy="cumulative", scheduler={"warmup_steps": 0},
        optimizer={"implementation": "for-loop", "layer_lr_overrides": {"attention_norm": 0.5}},
    )
    model = make_test_model_config(name="qwen3/debugmodel", attn_backend="flex", attn_mask_type="block_causal")
    assert validate_grain_decoder(model, train) == "dense"
    settings = build_ordinary_config(model, train)
    spec = replace(settings.model, layers=settings.model.layers[:1])
    isolation, reason = resolve_grain_isolation(model, train, spec=spec)
    assert isolation == "flex", reason
    return spec, settings.optim, isolation, train


def _resized_peers(rank, root, cfg, expected):
    """Restore the loader and live LR groups only. No distributed optimizer step."""
    from titaninfra.data.grain_loader import _batch_id
    from titaninfra.engine.grain import _commit_update
    from titaninfra.planning.inputs import place_grain_rows

    def commit(loader, update, rates):
        with (root / f"rank-{rank}.jsonl").open("a") as log:
            trainer = SimpleNamespace(
                transaction=SimpleNamespace(run="records", selection=SimpleNamespace(info=None), seen={}),
                output=SimpleNamespace(identity=SimpleNamespace(attempt=1)), dataloader=loader, events=log,
            )
            _commit_update(trainer, loader, update, rates)

    dist.init_process_group(
        "gloo", init_method=(root / "resize").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        spec, optim, isolation, _ = _record_model()
        target = spec.build()
        # Replay the entire journal on DP2. Its committed logical cursor at
        # each boundary must also be the one restored from the DP1 checkpoint.
        with _reader(cfg, dp=2, rank=rank, local=2) as loader:
            first = loader.prepare_step(record_isolation=isolation)
            next(iter(loader))
            commit(loader, first, json.loads((root / "full.jsonl").read_text().splitlines()[0])["lr"])
            previous = loader.state_dict()
        for step, (plan, update, pairs, rates, committed) in enumerate(expected, start=1):
            with _reader(cfg, dp=2, rank=rank, local=2) as loader:
                bound = optim.build(
                    model_parts=[target], parallelism_context=None, training_steps=loader.main_steps,
                    pp_has_last_stage=True,
                )
                state = {"dataloader": loader, "lr_schedulers": bound.lr_schedulers}
                dcp.load(state, checkpoint_id=root / f"step-{step}")
                assert loader.index == step and bound.lr_schedulers.get_metrics() == rates
                before = loader.state_dict()
                assert before == previous
                with pytest.raises(ValueError, match="DP disagreement"):
                    loader.prepare_step(record_isolation=isolation if rank else None)
                assert loader.pending is None and loader.state_dict() == before
                loader.bind_record_isolation(isolation)
                worker = SimpleNamespace(
                    dataloader=loader, config=SimpleNamespace(training=SimpleNamespace(steps=loader.main_steps)),
                )
                assert peek(worker) == update_digest(update)
                actual = loader.prepare_step()
                assert loader.pending == plan and update_digest(actual) == update_digest(update)
                assert actual.global_loss_tokens == update.global_loss_tokens == sum(actual.rank_losses)
                assert actual.gas == 1 and update.gas == 2
                grid = place_grain_rows(plan, dp=2, local_batch_size=2, record_batch_size=4, balance_records=True)
                assert loader.record_placement == grid
                (slots,) = grid[rank]
                batch = next(iter(loader))
                assert _batch_id(batch) == pairs[slots]
                assert int(batch.loss_token_counts) == actual.rank_losses[rank]
                assert int(batch.routing_token_counts) == actual.rank_inputs[rank]
                assert loader.state_dict() == before
                commit(loader, actual, rates)
                assert loader.state_dict() == committed
                previous = committed
    finally:
        dist.destroy_process_group()


def _record_inputs(tmp_path, spec):
    from tests.data.test_split_decode import _vision_tokenizer
    from titaninfra.engine import grain

    # Keep the test vocabulary small, with the real message encoder and
    # Qwen3 debug decoder. Short, long and repeated short pairs use GAS=2.
    vocab = tmp_path / "vocab"
    tokenizer = _vision_tokenizer()
    tokenizer.add_tokens(["x", "yes"])
    tokenizer.save_pretrained(vocab)
    return replace(
        _ordered(tmp_path, repeat=1.5), processors=[grain.Processor(str(vocab), True)],
        asset_files=[(str(vocab / "tokenizer.json"),)], label_vocab_size=spec.vocab_size,
    )


def _record_engine(loader, spec, optim, isolation, mtp_mesh):
    from tests.test_mtp_training_stages import _engine
    from titaninfra.data.loss import WeightedCELoss

    loader.bind_record_isolation(isolation)
    target = spec.build()
    target.init_states(buffer_device=torch.device("cpu"))
    engine = _engine(target, "sft", mtp_mesh, optim_config=optim)
    assert loader.main_steps == engine.config.training.steps == 3
    engine.config.training.num_tokens_per_microbatch_per_dp_rank = 2 * _SIZE
    engine.loss_fn = WeightedCELoss(engine.loss_fn)
    return engine


def test_balanced_records_transaction_roundtrip(tmp_path, mtp_mesh, cpu_flex_reference):
    from contextlib import ExitStack
    from dataclasses import asdict

    from tests.conftest import make_test_model_config
    from tests.test_grain_resume import setup
    from titaninfra.checkpointing import grain as ck
    from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
    from titaninfra.engine import grain
    from titaninfra.planning.recovery import plan_recovery

    spec, optim, isolation, train = _record_model()
    cfg = _record_inputs(tmp_path, spec)
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"), ExitStack() as stack:
        loader = stack.enter_context(_reader(cfg, local=2))
        engine = _record_engine(loader, spec, optim, isolation, mtp_mesh)
        manager = engine.checkpointer = TitanInfraCheckpointManager.Config(
            folder=str(tmp_path / "checkpoints"), interval=1, keep_latest_k=0,
            last_save_model_only=False, last_save_in_hf=False,
        ).build(
            model_parts=engine.model_parts, optimizers=engine.optim.optimizers, lr_schedulers=engine.optim.lr_schedulers,
            ema=None, sd_adapter=None, extra_states={"train_state": engine, "dataloader": loader},
        )
        stack.callback(manager.close)
        trainer = SimpleNamespace(
            engine=engine, config=engine.config, dataloader=loader, metrics_processor=SimpleNamespace(scalars_enabled=False),
            output=SimpleNamespace(identity=SimpleNamespace(run_id="records", attempt=1)),
            events=stack.enter_context((tmp_path / "events").open("x")),
            grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
        )
        tx = trainer.transaction = ck.Transaction(trainer, ck.select(train, setup(tmp_path)), train)
        tx.validate(tx.load(manager.load))
        for _ in range(2):
            grain.update(trainer, grain.dense_step, iter(loader))
        assert tx.save(2)
        path = tx.root / "step-2"
        data, info = ck.header(path)
        assert info["record_layout"] == "pairs-v1" and info["next"] == peek(trainer)
        assert data == json.loads(loader.state_dict()["data_plan"]) and "record_layout" not in data
        journal = (path / "steps.jsonl").read_bytes()
        assert journal == Path(trainer.events.name).read_bytes()
        assert json.loads(journal.splitlines()[1])["record_placement"] != [[[0, 1], [2, 3]]]
        model = make_test_model_config(name="qwen3/debugmodel", attn_mask_type="block_causal")
        recovery = plan_recovery(
            model, train, dp=1, checkpoint={"data": data, "info": info}, next_step=asdict(loader.pending),
        )
        with _reader(cfg, local=2) as cold:
            grain._bind_saved_record_pairs(cold, info, model, train, spec)
            dcp.load({"dataloader": cold}, checkpoint_id=path, no_dist=True)
            assert cold.state_dict() == loader.state_dict()
            assert peek(SimpleNamespace(dataloader=cold, config=trainer.config)) == info["next"]
            assert cold.record_placement == recovery.row_indices == loader.record_placement
            assert cold.seals == loader.seals and cold.drawn == 0


def test_cold_update_after_compaction_and_fallback(tmp_path, mtp_mesh, cpu_flex_reference):
    """Exercise the candidate at the model boundary without changing production dispatch."""
    from tests.test_mtp_training_stages import _compare_update, _state
    from titaninfra.data.grain_layout import compact_record_groups
    from titaninfra.data.grain_loader import _batch_id
    from titaninfra.engine import grain
    from titaninfra.planning.inputs import place_grain_rows

    spec, optim, isolation, _ = _record_model()
    cfg = _record_inputs(tmp_path, spec)

    def build(loader, log):
        engine = _record_engine(loader, spec, optim, isolation, mtp_mesh)
        engine.checkpointer = SimpleNamespace(load_only=True)
        return SimpleNamespace(
            engine=engine, dataloader=loader, metrics_processor=SimpleNamespace(scalars_enabled=False),
            output=SimpleNamespace(identity=SimpleNamespace(attempt=1)), events=log,
            transaction=SimpleNamespace(run="records", selection=SimpleNamespace(info=None), seen={}),
        )

    def advance(trainer):
        loader, engine = trainer.dataloader, trainer.engine
        execute = engine.forward_backward
        hashes = []
        norm = engine.model_parts[0].layers["0"].attention_norm.weight
        before = norm.detach().clone()
        rates = engine.optim.lr_schedulers.get_metrics()
        assert len(rates) == 2 and min(rates.values()) * 2 == max(rates.values()) > 0
        saved = loader.state_dict()
        update = loader.prepare_step()
        plan = loader.pending
        grid = place_grain_rows(plan, dp=1, local_batch_size=2, record_batch_size=4, balance_records=True)
        assert loader.record_placement == grid and loader.state_dict() == saved
        pairs = {slots: _batch_id(b) for slots, b in zip(grid[0], loader.batches, strict=True)}

        def observe(*, microbatch_groups, **kwargs):
            groups = compact_record_groups(microbatch_groups, loader=loader, update=loader.info, isolation=isolation)
            width = 2 * _SIZE if loader.index == 1 else _SIZE
            assert [b.input.numel() for (b,) in groups] == [width, width]
            hashes.extend(_batch_id(b) for (b,) in groups)
            return execute(microbatch_groups=groups, **kwargs)

        with patch.object(engine, "forward_backward", observe):
            grain.update(trainer, grain.dense_step, iter(loader))
        assert engine.num_completed_steps == loader.index
        assert not torch.equal(before, norm)
        assert all(s.last_epoch == loader.index for s in engine.optim.lr_schedulers.schedulers)
        assert hashes and rates != engine.optim.lr_schedulers.get_metrics()
        event = json.loads(Path(trainer.events.name).read_text().splitlines()[-1])
        assert event["lr"] == rates and len(event["record_losses"]) == event["global_trajectories"] == 4
        return (hashes, event["logical"], float(engine.loss)), (plan, update, pairs, rates, loader.state_dict())

    with (
        torch.random.fork_rng(devices=[]),
        torch.compiler.set_stance("force_eager"),
        _reader(cfg, local=2) as loader,
        (tmp_path / "full.jsonl").open("x") as log,
    ):
        torch.random.default_generator.manual_seed(31)
        full = build(loader, log)
        live = _state(full.engine) | {"dataloader": loader}
        advance(full)
        resized = []
        for step in (1, 2):
            checkpoint = tmp_path / f"step-{step}"
            dcp.save(live, checkpoint_id=checkpoint, no_dist=True)
            expected = advance(full)
            resized.append(expected[1])
            with _reader(cfg, local=2) as cold, (tmp_path / f"resume-{step}.jsonl").open("x") as events:
                resumed = build(cold, events)
                state = _state(resumed.engine) | {"dataloader": cold}
                dcp.load(state, checkpoint_id=checkpoint, no_dist=True)
                assert cold.index == resumed.engine.num_completed_steps == step
                assert advance(resumed) == expected
                _compare_update(live, state)
    assert any(set(pairs) != {(0, 1), (2, 3)} for _, _, pairs, _, _ in resized)
    torch.multiprocessing.spawn(_resized_peers, args=(tmp_path, cfg, resized), nprocs=2)
    final = json.loads(resized[-1][-1]["data_plan"])
    events = [json.loads(line) for line in (tmp_path / "rank-0.jsonl").read_text().splitlines()]
    _verify(final, events, dp=2, balanced=True)
    single = [json.loads(line) for line in (tmp_path / "full.jsonl").read_text().splitlines()]
    _verify(final, single, balanced=True)
    with pytest.raises(ValueError, match="inconsistent Grain"):
        _verify(final, single)
    assert [e["logical"] for e in events] == [e["logical"] for e in single]
    assert [wave for rank in events[1]["record_placement"] for wave in rank] == single[1]["record_placement"][0]
    # DP1 totals cannot detect changed pairs or the loss of their work metadata.
    event = single[1]
    costs = event["record_costs"]
    assert costs == [[r.segment_squares, r.visual_patches] for r in resized[0][0].rows]
    assert event["record_placement"] != [[[0, 1], [2, 3]]]
    for changed in (
        {k: v for k, v in event.items() if k != "record_costs"},
        {k: v for k, v in event.items() if k != "record_placement"},
        {k: v for k, v in event.items() if k not in ("record_placement", "record_costs")},
        event | {"record_placement": [[[0, 1], [2, 3]]]},
        event | {"record_placement": [[list(reversed(pair)) for pair in event["record_placement"][0]]]},
        event | {"record_placement": [[[float(i) for i in pair] for pair in event["record_placement"][0]]]},
        event | {"record_costs": costs[1:]},
        event | {"record_costs": [[costs[0][0] + 1, 0], *costs[1:]]},
        event | {"record_costs": [[costs[0][0], 1], *costs[1:]]},
    ):
        with pytest.raises(ValueError, match="inconsistent Grain"):
            _verify(final, [single[0], changed, single[2]], balanced=True)


def test_mixed_group_journal_tracks_independent_source_passes(tmp_path):
    from tests.test_grain_record_recovery import _commit
    from tests.test_stream_loss_weighted import _ROOT, _example
    from titaninfra.checkpointing.grain import _history
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine.grain import Processor

    tokenizer = Processor(str(_ROOT), True)()
    streams = []
    for name, n in (("short", 1), ("long", 9)):
        cfg, (tokens, _, _) = _example(tmp_path, tokenizer, name=name, answer="yes", scale=1.0)
        path = Path(cfg.local)
        row = json.loads(path.read_text())
        path.write_text("".join(json.dumps(dict(row, id=i)) + "\n" for i in range(n)))
        streams.append(cfg.model_copy(update={"pack_strategy": type(cfg.pack_strategy).FULL_SAMPLE}))

    width = len(tokens)
    cfg = GrainLoader.Config(
        streams=streams, processors=[Processor(str(_ROOT), True)] * 2,
        asset_files=[(str(_ROOT / "tokenizer.json"),)] * 2, label_vocab_size=151936,
        steps=3, global_batch_size=2, shuffle=False, weighted=True, mode="infinite", budget_policy="cumulative",
    )
    path = tmp_path / "journal"
    with _reader(cfg, local=2, size=width) as loader, path.open("x") as log:
        for _ in range(cfg.steps):
            _commit(loader, log)
        data = json.loads(loader.state_dict()["data_plan"])
    events = path.read_text().splitlines()
    assert data["planner"]["group_layout"] == [1, 2, 1]
    assert data["planner"]["state"]["positions"] == {"short": [3, 0], "long": [3, 0]}
    info = dict(
        run="records", step=3, end=3, auto=False, calibration=0, dp=1, boundaries={}, ancestors=[], schedule={},
    )
    _history(data, info, events, 0, False, 0)
