"""CPU checks of Grain rows, cursor replay and graph eligibility before any CUDA capture."""

import json
from contextlib import closing
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from tests.test_preflight_recovery import _seal
from tests.training_controls import build_ordinary_config
from titaninfra.checkpointing.grain import _plan_hash, update_digest
from titaninfra.config import MTPConfig, ResolutionPolicy
from titaninfra.config._execution import (
    bind_grain_graph,
    grain_graph_schedule,
    resolve_execution,
    validate_grain_graph_streams,
)
from titaninfra.config._grain_schedule import execution_settings, schedule_recipe
from titaninfra.config.train import resolve_lr_schedule
from titaninfra.data.elastic_plan import place_rows
from titaninfra.planning.recovery import plan_recovery


def _pair(mode="all_groups", *, defer=False, policy="infinite"):
    model = make_test_model_config(
        name="qwen3/0.6B", attn_mask_type="block_causal", fsdp_defer_gradient_reduction=defer,
    )
    train = recipe(
        steps=4, grain_end_policy=policy, seq_len=128, local_batch_size=2, global_batch_size=3,
        accelerator_graph=mode,
    )
    return model, train


def _engine(monkeypatch, model, train):
    """Construct the pinned native wrapper but do not execute or simulate a device graph."""
    from torchtitan import training_engine
    from torchtitan.distributed import accelerator_graph

    monkeypatch.setattr(accelerator_graph, "_unsupported_reason", lambda: None)
    engine = training_engine.TrainingEngine.__new__(training_engine.TrainingEngine)
    engine.config = build_ordinary_config(model, train)
    engine.model_parts = [torch.nn.Linear(2, 2)]
    engine.parallelism_context = SimpleNamespace(pp_enabled=False)
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._initialize_forward_backward()
    assert engine.config.training.num_tokens_per_train_step == -1
    assert not engine.config.optim.enable_accelerator_graph
    return engine


def _loader(tmp_path, policy="infinite", *, split_row=False):
    if policy == "strict":
        # One shifted label per position. Split the last row of the second
        # step to change occupancy while keeping both its token count and GAS.
        texts = [chr(65 + i) * 129 for i in range(12)]
        if split_row:
            texts[5:6] = ["F" * 65, "Z" * 65]
        source = stream(tmp_path, texts, pack_strategy="no_pack", proportion=1.0)
        return config(source.config, global_batch_size=3, mode=policy, lookahead=16)
    # Alternate the document boundary at constant total length. Three rows
    # occupy two groups of two with a full dummy row in the second group.
    texts = [text for cut in range(34, 46) for text in ("A" * cut, "B" * (129 - cut))]
    source = stream(tmp_path, texts, pack_strategy="hard_truncate")
    return config(source.config, global_batch_size=3, mode=policy, lookahead=16)


def _open(cfg):
    return closing(cfg.build(
        dp_world_size=1, dp_rank=0, tokenizer=None, vision_processor=None,
        max_context_length=128, num_tokens_per_microbatch=256,
    ))


def _draw(loader, graph):
    update = loader.prepare_step()
    it = iter(loader)
    groups = [[next(it)] for _ in range(update.gas)]
    graph.validate_update(update, groups)
    assert len(groups) == update.gas == 2
    assert update.global_input_tokens == update.global_loss_tokens == 384
    assert update.dummy_slots == 128 and update.in_row_padding == 0
    tail = groups[-1][0]
    assert tail.labels[128:].eq(-100).all() and tail.padding_mask[128:].all()
    assert tail.positions[128:].eq(-1).all() and int(tail.loss_token_counts) == 128
    return update, groups


def test_text_worker_prefetch_keeps_graph_batches_at_the_committed_cursor(tmp_path, monkeypatch):
    from titaninfra.data.grain_prefetch import GrainStepPipeline
    from titaninfra.engine.grain import _step_lookahead

    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 128 << 30)
    model, train = _pair()
    engine = _engine(monkeypatch, model, train)
    cfg = _loader(tmp_path)
    with _open(replace(cfg, num_workers=1)) as loader:
        assert _step_lookahead(loader, detached=False, alignment=None)
        graph = bind_grain_graph(engine, train, model, loader)
        with GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=None) as pipeline:
            start = pipeline.state_dict()
            first, _ = _draw(pipeline, graph)
            assert pipeline.state_dict() == start
            pipeline.commit(first.step)
            saved = pipeline.state_dict()
            expected, groups = _draw(pipeline, graph)
            assert pipeline.state_dict() == saved and pipeline.peak_entries == 1

    # Changing the worker budget at restart must not skip a speculative draw.
    with _open(cfg) as restored:
        assert not _step_lookahead(restored, detached=False, alignment=None)
        restored.load_state_dict(saved)
        assert bind_grain_graph(engine, train, model, restored) == graph
        actual, replay = _draw(restored, graph)
        assert actual == expected
        for (a,), (b,) in zip(groups, replay, strict=True):
            for key, value in a.as_input_dict().items():
                assert torch.equal(value, b.as_input_dict()[key])
        restored.commit(actual.step)


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
@pytest.mark.parametrize("probe", ["weight_norm", "sv_entropy"])
def test_post_update_probe_preserves_graph_schedule(monkeypatch, tmp_path, mode, probe):
    model, train = _pair(mode)
    observed = recipe(
        steps=4, grain_end_policy="infinite", seq_len=128, local_batch_size=2, global_batch_size=3,
        accelerator_graph=mode, logging={"diagnostics": {probe: {"enabled": True, "interval": 2}}},
    )
    engine = _engine(monkeypatch, model, observed)
    with _open(_loader(tmp_path)) as loader:
        graph = bind_grain_graph(engine, observed, model, loader)
        expected = grain_graph_schedule(train, model, dp=1, target=loader.target)
        assert expected == {"accelerator_graph": asdict(graph)}
        _draw(loader, graph)
    assert resolve_execution(observed.model_copy(update={"accelerator_graph": "auto"}), model).mode == "off"


@pytest.mark.parametrize("policy", ["infinite", "strict"])
@pytest.mark.parametrize(("mode", "defer"), [("all_groups", False), ("all_groups", True), ("per_group", False)])
def test_graph_groups_and_dummy_rows_survive_cursor_restore(tmp_path, monkeypatch, mode, defer, policy):
    model, train = _pair(mode, defer=defer, policy=policy)
    engine = _engine(monkeypatch, model, train)
    cfg = _loader(tmp_path, policy)
    with _open(cfg) as loader:
        graph = bind_grain_graph(engine, train, model, loader)
        assert graph.mode == mode and graph.fsdp_defer_gradient_reduction is defer
        assert grain_graph_schedule(train, model, dp=1, target=loader.target) == {"accelerator_graph": asdict(graph)}
        first, groups = _draw(loader, graph)
        loader.commit(first.step)
        saved = loader.state_dict()
        expected, next_groups = _draw(loader, graph)
        if policy == "infinite":
            assert not torch.equal(groups[0][0].positions, next_groups[0][0].positions)
        else:
            assert not torch.equal(groups[0][0].input, next_groups[0][0].input)
    with _open(cfg) as restored:
        restored.load_state_dict(saved)
        assert bind_grain_graph(engine, train, model, restored) == graph
        actual, replay = _draw(restored, graph)
        assert actual == expected
        for (a,), (b,) in zip(next_groups, replay, strict=True):
            for key, value in a.as_input_dict().items():
                assert torch.equal(value, b.as_input_dict()[key])
        restored.commit(actual.step)


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_graph_binds_only_the_requested_stream_ids(tmp_path, monkeypatch, mode):
    model, train = _pair(mode)
    train = train.model_copy(update={"logging": {"metrics": {"stream_loss": True}}})
    engine = _engine(monkeypatch, model, train)
    cfg = _loader(tmp_path)
    with _open(cfg) as unmonitored:
        with pytest.raises(ValueError, match="loader differs"):
            bind_grain_graph(engine, train, model, unmonitored)
    with _open(replace(cfg, stream_loss_ids=("a",))) as loader:
        graph = bind_grain_graph(engine, train, model, loader)
        cursor = loader.state_dict()
        update = loader.prepare_step()
        it = iter(loader)
        inputs = [[next(it)] for _ in range(update.gas)]
        graph.validate_update(update, inputs, stream_loss=True)
        tail = inputs[-1][0]
        ids = tail.model_kwargs["loss_kwargs"]["stream_ids"]
        assert ids[:128].eq(0).all() and ids[128:].eq(-1).all()
        with pytest.raises(ValueError, match="fixed text"):
            graph.validate_update(update, inputs)
        for extra in (
            {}, {"loss_kwargs": {"stream_ids": ids.long()}}, {"loss_kwargs": {"stream_ids": ids[:-1]}},
            {"loss_kwargs": {"stream_ids": ids, "loss_weights": ids.float()}},
            {**tail.model_kwargs, "pixel_values": torch.zeros(1)},
        ):
            changed = [inputs[0], [replace(tail, model_kwargs=extra)]]
            with pytest.raises(ValueError, match="stream_ids"):
                graph.validate_update(update, changed, stream_loss=True)
        assert loader.state_dict() == cursor


def test_graph_rejects_drift_before_forward_without_committing(tmp_path, monkeypatch):
    model, train = _pair()
    engine = _engine(monkeypatch, model, train)
    with _open(_loader(tmp_path)) as loader:
        graph = bind_grain_graph(engine, train, model, loader)
        cursor = loader.state_dict()
        update, groups = _draw(loader, graph)
        for change in (
            {"gas": 3}, {"global_input_tokens": 383}, {"global_loss_tokens": 385},
            {"dummy_slots": 0}, {"in_row_padding": 128}, {"physical_slots": 384},
        ):
            with pytest.raises(ValueError, match="whole-row"):
                graph.validate_update(replace(update, **change), groups)
        with pytest.raises(ValueError, match="group count"):
            graph.validate_update(update, groups[:1])
        with pytest.raises(ValueError, match="one microbatch"):
            graph.validate_update(update, [groups[0] * 2, groups[1]])
        sample = groups[0][0]
        for change in (
            {"positions": sample.positions[:-1]}, {"labels": sample.labels.int()},
            {"model_kwargs": {"pixel_values": torch.zeros(1)}},
        ):
            with pytest.raises(ValueError, match="fixed text"):
                graph.validate_update(update, [[replace(sample, **change)], groups[1]])
        assert loader.state_dict() == cursor
        engine._forward_backward_accelerator_graph_enabled = False
        with pytest.raises(ValueError, match="TrainingEngine"):
            bind_grain_graph(engine, train, model, loader)


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_graph_rejects_unbound_streams_and_weighted_cursors(tmp_path, mode):
    _, train = _pair(mode)
    streams = _loader(tmp_path).streams
    validate_grain_graph_streams(train, streams, profile="dense")
    for profile, weighted in (("dp2", False), ("dense", True)):
        with pytest.raises(ValueError, match="unweighted"):
            validate_grain_graph_streams(train, streams, profile=profile, weighted=weighted)
    for change in ({"pack_strategy": "no_pack"}, {"choose": 3}, {"repeat": 1}):
        with pytest.raises(ValueError, match="hard_truncate"):
            validate_grain_graph_streams(train, [streams[0].model_copy(update=change)], profile="dense")


def test_strict_graph_requires_one_unweighted_no_pack_source_and_explicit_budget(tmp_path):
    model, train = _pair(policy="strict")
    (source,) = _loader(tmp_path, "strict").streams
    assert source.proportion == 1.0
    validate_grain_graph_streams(train, [source], profile="dense")
    plain = source.model_copy(update={"proportion": None})
    validate_grain_graph_streams(train, [plain], profile="dense")
    with pytest.raises(ValueError, match="no_pack"):
        validate_grain_graph_streams(train, [source, source], profile="dense")
    for change in (
        {"pack_strategy": "hard_truncate"}, {"data_type": "messages"}, {"choose": 12}, {"repeat": 1.0},
        {"pack_strategy": "full_sample", "resolution_policy": ResolutionPolicy()},
    ):
        invalid = plain.model_copy(update=change)
        with pytest.raises(ValueError, match="no_pack"):
            validate_grain_graph_streams(train, [invalid], profile="dense")
    with pytest.raises(ValueError, match="no_pack|unweighted"):
        validate_grain_graph_streams(train, [source], profile="dense", weighted=True)
    for edit in ({"global_batch_size": -1}, {"grain_budget_policy": "cumulative"}, {"mtp": MTPConfig()}):
        with pytest.raises(ValueError, match="no_pack|exact|mtp"):
            grain_graph_schedule(train.model_copy(update=edit), model, dp=1, target=384)
    with pytest.raises(ValueError, match="steps|no_pack"):
        automatic = recipe(seq_len=128, local_batch_size=2, global_batch_size=3, accelerator_graph="all_groups")
        grain_graph_schedule(automatic, model, dp=1, target=384)


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_strict_graph_rejects_short_rows_with_unchanged_tokens_and_gas(tmp_path, monkeypatch, mode):
    model, train = _pair(mode, policy="strict")
    engine = _engine(monkeypatch, model, train)
    with _open(_loader(tmp_path, "strict", split_row=True)) as loader:
        graph = bind_grain_graph(engine, train, model, loader)
        first, _ = _draw(loader, graph)
        loader.commit(first.step)
        saved = loader.state_dict()
        update = loader.prepare_step()
        assert [row.input_tokens for row in loader.pending.rows] == [128, 128, 64, 64]
        assert update.gas == graph.groups == 2
        assert update.global_input_tokens == update.global_loss_tokens == graph.target == 384
        assert update.in_row_padding == 128 and update.dummy_slots == 0
        it = iter(loader)
        groups = [[next(it)] for _ in range(update.gas)]
        with pytest.raises(ValueError, match="whole-row|fully supervised|no_pack"):
            graph.validate_update(update, groups)
        info = dict(
            step=loader.index, dp=1, plan=_plan_hash(saved), next=update_digest(update),
            schedule=grain_graph_schedule(train, model, dp=1, target=loader.target),
        )
        with pytest.raises(ValueError, match="whole-row|fully supervised|no_pack"):
            plan_recovery(
                model, train, dp=1, checkpoint={"dataloader": saved, "info": info}, next_step=asdict(loader.pending)
            )
        assert loader.state_dict() == saved


@pytest.mark.parametrize("policy", ["infinite", "strict"])
def test_full_history_rechecks_captured_group_count(tmp_path, monkeypatch, policy):
    from tests.test_grain_cumulative_cpt import _record
    from tests.test_grain_repeating_history import _verify

    model, train = _pair(policy=policy)
    engine = _engine(monkeypatch, model, train)
    path = tmp_path / "steps.jsonl"
    with _open(_loader(tmp_path, policy)) as loader:
        graph = bind_grain_graph(engine, train, model, loader)
        update, _ = _draw(loader, graph)
        refs = loader.planner.refs
        loader.commit(update.step)
        _record(path, loader, update, refs)
        data = json.loads(loader.state_dict()["data_plan"])
        schedule = grain_graph_schedule(train, model, dp=1, target=loader.target)
    event = json.loads(path.read_text())
    _verify(data, [event], schedule=schedule)
    # A logical row digest alone cannot detect changed physical delivery.
    event["gas"] += 1
    with pytest.raises(ValueError, match="whole-row"):
        _verify(data, [event], schedule=schedule)


def test_graph_schedule_pins_saved_target_and_preserves_historical_eager_identity():
    model, train = _pair()
    for mode in ("auto", "off"):
        eager = train.model_copy(update={"accelerator_graph": mode})
        assert grain_graph_schedule(eager, None, dp=2, target=384) == {}
        assert bind_grain_graph(None, eager, None, None) is None
    train = train.model_copy(update={"global_batch_size": -1})
    layout = grain_graph_schedule(train, model, dp=2, target=640)
    assert layout["accelerator_graph"]["groups"] == 2
    assert grain_graph_schedule(train, model, dp=1, target=640) != layout
    assert grain_graph_schedule(train, model, dp=2, target=768) != layout
    deferred = model.model_copy(update={"fsdp_defer_gradient_reduction": True})
    assert grain_graph_schedule(train, deferred, dp=2, target=640) != layout
    per_group = train.model_copy(update={"accelerator_graph": "per_group"})
    assert grain_graph_schedule(per_group, model, dp=2, target=640) != layout
    with pytest.raises(ValueError, match="whole-row"):
        grain_graph_schedule(train, model, dp=2, target=639)


@pytest.mark.parametrize("policy", ["infinite", "strict"])
@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_plan_recovery_verifies_graph_identity_against_committed_rows(tmp_path, mode, policy):
    model, train = _pair(mode, policy=policy)
    with _open(_loader(tmp_path, policy)) as loader:
        first = loader.prepare_step()
        it = iter(loader)
        for _ in range(first.gas):
            next(it)
        loader.commit(first.step)
        saved = loader.state_dict()
        schedule = dict(
            end=train.steps,
            calibration=0,
            scheduler=resolve_lr_schedule(train, main_steps=train.steps),
            recipe=schedule_recipe(train),
            **execution_settings(train, mix_unit=loader.mix_unit),
        )
        captured = grain_graph_schedule(train, model, dp=loader.dp_size, target=loader.target)
        following = loader.prepare_step()
        next_step = asdict(loader.pending)
        placement = place_rows(loader.pending, dp=loader.dp_size, local_batch_size=loader.m)
        info = dict(
            step=loader.index, dp=loader.dp_size, plan=_plan_hash(saved), next=update_digest(following),
            schedule=schedule | captured,
        )
        assert loader.state_dict() == saved

    def recover(request=train, *, owner=model, dp=1, header=info):
        return plan_recovery(owner, request, dp=dp, checkpoint={"dataloader": saved, "info": header}, next_step=next_step)

    verified = recover()
    assert verified.step == 1 and verified.saved_target == 384
    assert verified.next_step_digest == following.plan_digest
    assert verified.next_hash == update_digest(following) and verified.row_indices == placement
    assert any("full DCP" in check for check in verified.pending)

    if policy == "strict":
        # Recompute both checksums so a checksum error cannot mask a change
        # to the already committed layout. Each variant still has 384 inputs.
        for change, reason in (
            ("weighted", "unweighted"), ("media", "unweighted"), ("mask", "fully supervised"),
            ("short", "planner.cursor conflicts with whole rows"),
        ):
            data = json.loads(saved["data_plan"])
            if change == "weighted":
                data["weighted"] = True
            elif change == "media":
                data["visual"][0] = {"image": 1}
            elif change == "mask":
                data["planner"]["trained"]["a"][1] -= 1
            else:
                data["planner"]["cursor"].update(offset=4, last_row_id=3)
            with pytest.raises(ValueError, match=reason):
                plan_recovery(model, train, dp=1, checkpoint=_seal(data))

    conflict = r"schedule\.accelerator_graph"
    other = "per_group" if mode == "all_groups" else "all_groups"
    for edit in ({"accelerator_graph": other}, {"local_batch_size": 1}):
        with pytest.raises(ValueError, match=conflict):
            recover(train.model_copy(update=edit))
    with pytest.raises(ValueError, match=conflict):
        recover(dp=2)
    if mode == "all_groups":
        with pytest.raises(ValueError, match=conflict):
            recover(owner=model.model_copy(update={"fsdp_defer_gradient_reduction": True}))

    # Auto preserves the saved execution, including old headers without a
    # graph key. Explicit requests cannot change it across a FULL restart.
    legacy = info | {"schedule": schedule}
    with pytest.raises(ValueError, match=conflict):
        recover(header=legacy)
    for eager_mode in ("auto", "off"):
        eager = train.model_copy(update={"accelerator_graph": eager_mode})
        assert resolve_execution(eager, model).mode == "off"
        assert grain_graph_schedule(eager, model, dp=1, target=384) == {}
        restored = recover(eager, header=legacy)
        assert restored.graph_mode == "off" and restored.row_indices == placement
        if eager_mode == "auto":
            assert recover(eager) == verified
        else:
            with pytest.raises(ValueError, match=conflict):
                recover(eager)
