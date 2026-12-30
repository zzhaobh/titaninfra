"""Legacy draw identity must agree at CPU admission and at the native builder."""

import json
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_preflight_recovery import _digest, _plan, _seal, _selection
from titaninfra.engine.grain import resume_options
from titaninfra.planning.recovery import _source_dp


def test_alternate_text_schedule_binds_the_original_decoder_and_explicit_adapter():
    from titaninfra.config._grain_schedule import text_input_binding
    from titaninfra.planning.recovery import plan_recovery

    model = make_test_model_config(name="deepseek_v3/moonlight_16b_a3b")
    train = make_test_train_config(seq_len=8, tokenizer_path="/assets/qwen3")
    checkpoint = _selection()
    expected = {"decoder": model.name, "tokenizer": "qwen3"}
    assert text_input_binding(model, "qwen3") == expected
    assert text_input_binding(model, model.family) is None
    checkpoint["info"]["schedule"] = {"text_input": expected}
    plan_recovery(model, train, dp=4, checkpoint=checkpoint)
    for other in ("qwen3/8B", "deepseek_v3/debugmodel"):
        with pytest.raises(ValueError, match="text_input"):
            plan_recovery(make_test_model_config(name=other), train, dp=4, checkpoint=checkpoint)
    with pytest.raises(ValueError, match="tokenizer_path"):
        plan_recovery(model, make_test_train_config(seq_len=8), dp=4, checkpoint=checkpoint)


@pytest.mark.parametrize("unit", ["input_tokens", "loss_tokens"])
def test_mixed_packed_trace_requires_the_complete_saved_ledger(unit):
    checkpoint = _selection()
    data, info = checkpoint["data"], checkpoint["info"]
    info["dp"] = info["source_mesh"]["dp_shard"] = 1
    data.update(pad=0, weighted=False, streams=["a", "b"], mix_unit=unit, packed_trace=_digest("original"))
    ledger = {"a": [8, 8, 0], "b": [8, 8, 0]}
    data["planner"].update(mix_unit=unit, trained=ledger)
    info["plan"] = _digest(_seal(data))
    _plan(checkpoint, dp=1, local_batch_size=1)
    for bad in ({"a": [16, 16, 0]}, {**ledger, "b": [8, 7, 0]}, {"a": [9, 9, 0], "b": [7, 7, 0]}):
        data["planner"]["trained"] = bad
        info["plan"] = _digest(_seal(data))
        with pytest.raises(ValueError, match="packed_trace"):
            _plan(checkpoint, dp=1, local_batch_size=1)


def test_packed_trace_binds_the_same_physical_order_at_admission_and_on_the_worker():
    from types import SimpleNamespace as NS

    from titaninfra.data.elastic_plan import PackedRow, StepPlan
    from titaninfra.planning.admission import verify_grain_step

    checkpoint = _selection()
    data, info = checkpoint["data"], checkpoint["info"]
    info["dp"] = info["source_mesh"]["dp_shard"] = 1
    data.update(pad=0, weighted=False, streams=["text"])
    next_step = StepPlan(1, (
        PackedRow(2, "text", _digest(2), 8, 8, 0, segment_squares=32),
        PackedRow(3, "text", _digest(3), 8, 8, 0, segment_squares=64),
    ))
    info["plan"] = _digest(_seal(data))
    options = dict(dp=1, next_step=asdict(next_step), local_batch_size=1)
    ordinary = _plan(checkpoint, **options)
    assert ordinary.row_indices == (((1,), (0,)),)
    data["packed_trace"] = _digest("original")
    info["plan"] = _digest(_seal(data))
    saved = _plan(checkpoint, **options)
    assert saved.row_indices == (((0,), (1,)),)
    trainer = make_test_train_config(seq_len=8, local_batch_size=1)
    trace = resume_options(data, trainer)["packed_trace"]
    assert trace == data["packed_trace"]
    candidate = NS(recovery=saved, mesh=NS(dp=1), inputs=NS(tokens_per_microbatch_per_dp_rank=8))
    loader = NS(
        dp_size=1, m=1, size=8, index=1, pending=next_step, packed_trace=trace,
        info=NS(step=1, gas=2, plan_digest=next_step.digest, rank_inputs=(16,), rank_losses=(16,)),
    )
    verify_grain_step(candidate, NS(info=info), loader)
    loader.packed_trace = None
    with pytest.raises(ValueError, match="placement"):
        verify_grain_step(candidate, NS(info=info), loader)
    with pytest.raises(ValueError, match="packed_trace"):
        _plan(checkpoint, dp=2)
    data["packed_trace"] = False
    info["plan"] = _digest(_seal(data))
    with pytest.raises(ValueError, match="packed_trace"):
        _plan(checkpoint, **options)


def _replay_checkpoint():
    checkpoint = _selection()
    data, info = checkpoint["data"], checkpoint["info"]
    data.update(pad=0, weighted=False, streams=["a", "b"], preload_v2=True)
    data["planner"]["preload_v2"] = True
    info["dp"] = info["source_mesh"]["dp_shard"] = 1
    info["plan"] = _digest(_seal(data))
    return checkpoint


def test_old_row_order_is_inherited_only_on_its_original_topology():
    checkpoint = _replay_checkpoint()
    train = make_test_train_config(seq_len=8)
    assert _plan(checkpoint, dp=1).saved_target == 16
    options = resume_options(checkpoint["data"], train)
    assert options["preload_v2"] is True and options["saved_mix_unit"] == "row"
    assert train.mix_unit is None
    with pytest.raises(ValueError, match="preload_v2"):
        _plan(checkpoint, dp=2)
    with pytest.raises(ValueError, match="mix_unit"):
        resume_options(checkpoint["data"], train.model_copy(update={"mix_unit": "input_tokens"}))
    assert resume_options(None, train) == {}


def test_legacy_packed_row_draws_bind_whole_documents_and_order(tmp_path):
    from tests.test_grain_loader import Text, build, config
    from tests.test_grain_loader_cumulative import consume
    from tests.test_grain_plan import stream

    streams = [
        stream(tmp_path, [sid * 3] * 16, name=sid, pack_strategy="full_sample", proportion=weight).config
        for sid, weight in (("z", 0.75), ("a", 0.25))
    ]
    cfg = config(
        streams[0],
        streams=streams,
        processors=[Text, Text],
        asset_files=[(__file__,)] * 2,
        saved_mix_unit="row",
        preload_v2=True,
        packed_trace=_digest("verified"),
        seed=37,
        steps=3,
        global_batch_size=2,
    )
    with closing(build(cfg)) as loader:
        before = json.loads(loader.state_dict()["data_plan"])
        loader.commit(consume(loader).step)
        data = json.loads(loader.state_dict()["data_plan"])
        update = loader.prepare_step()
        following = asdict(loader.pending)

    def recover(saved, **changes):
        options = dict(
            dp=1,
            seq_len=5,
            steps=3,
            local_batch_size=1,
            global_batch_size=2,
            shuffle=False,
            scheduler={"warmup_steps": 0},
        )
        return _plan({"data": saved, "info": {"dp": 1}}, **(options | changes))

    assert recover(before).cursor == (0, 0, 0, -1)
    assert sum(data["planner"]["started"].values()) == 4
    plan = recover(data, next_step=following)
    assert plan.cursor == (1, 0, 2, 1) and plan.row_indices == (((0,), (1,)),)
    assert plan.next_step_digest == update.plan_digest
    for changes in (dict(local_batch_size=2), dict(shuffle=True), dict(dp=2)):
        with pytest.raises(ValueError, match="packed_trace|preload_v2"):
            recover(data, **changes)

    # A correct checksum does not prove that row draws, token accounting
    # and document positions describe the same physical update.
    for fault in ("trace", "sampler", "policy", "weight", "draw", "position", "source", "loss", "image", "excluded"):
        changed = deepcopy(data)
        planner = changed["planner"]
        state = planner["state"]
        sid = next(s for s, docs in planner["started"].items() if docs)
        if fault == "trace":
            del changed["packed_trace"]
        elif fault == "sampler":
            del changed["preload_v2"], planner["preload_v2"]
        elif fault == "policy":
            del planner["text_admission"]
        elif fault == "weight":
            state["weights"][sid] = 0
        elif fault == "draw":
            state["draw"] += 1
        elif fault == "position":
            state["positions"][sid][0] -= 1
        elif fault == "source":
            del planner["trained"][sid]
        elif fault == "loss":
            planner["trained"][sid][1] -= 1
        elif fault == "image":
            changed["visual"][0] = {"image": 1}
        else:
            changed["occurrences"][sid]["excluded"] += 1
        with pytest.raises(ValueError, match="packed_trace|preload_v2"):
            recover(_seal(changed))


@pytest.mark.parametrize("part", ["data", "planner"])
@pytest.mark.parametrize("value", [None, False, 1, "true"])
def test_resealing_a_partial_or_untyped_marker_cannot_enable_historical_draws(part, value):
    checkpoint = _replay_checkpoint()
    data = checkpoint["data"]
    section = data if part == "data" else data["planner"]
    if value is None:
        del section["preload_v2"]
    else:
        section["preload_v2"] = value
    checkpoint["info"]["plan"] = _digest(_seal(data))
    with pytest.raises(ValueError, match="preload_v2"):
        _plan(checkpoint, dp=1)
    with pytest.raises(ValueError, match="preload_v2"):
        resume_options(data, make_test_train_config(seq_len=8))


@pytest.mark.parametrize("saved,current", [(0.01, None), (None, 0.01), (0.01, 0.02), (True, 1.0)])
def test_changing_router_loss_is_not_an_exact_restart(saved, current):
    train = make_test_train_config()
    model = make_test_model_config(name="deepseek_v3/debugmodel", moe_aux_loss_coeff=current)
    schedule = {} if saved is None else {"moe_aux_loss_coeff": saved}
    with pytest.raises(ValueError, match="moe_aux_loss_coeff"):
        _source_dp({"schedule": schedule}, model, train, 1, [])
