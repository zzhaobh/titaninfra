"""Grain preflight and journal layout checks. These do not capture a device graph."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from titaninfra.config import StreamConfig
from titaninfra.config._execution import GrainGraph, grain_graph_schedule, resolve_execution, uses_grain_graph


def _model(**options):
    return make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal", **options)


def _sentence():
    return StreamConfig(local="books", pack_strategy="sentence_boundary", sentence_end_tokens=["."])


def _layout(**options):
    return replace(GrainGraph("per_group", None, 384, 1, 128, 2, False), **options)


def _counts(**updates):
    fields = dict(
        gas=2,
        physical_slots=512,
        row_hashes=("a", "b", "c"),
        rank_inputs=(211, 109),
        rank_losses=(159, 37),
        global_input_tokens=320,
        global_loss_tokens=196,
        global_trajectories=0,
        in_row_padding=64,
        dummy_slots=128,
    )
    return SimpleNamespace(**(fields | updates))


@pytest.mark.parametrize(
    ("end", "options", "stream", "expected"),
    [
        ("infinite", {"steps": 5}, StreamConfig(local="books"), "all_groups"),
        ("infinite", {"steps": 5, "grain_budget_policy": "cumulative"}, _sentence(), "per_group"),
        ("strict", {"grain_budget_policy": "cumulative"}, StreamConfig(local="books", choose=7), "per_group"),
    ],
)
def test_bound_auto_matches_explicit_layout(end, options, stream, expected):
    train = recipe(seq_len=128, global_batch_size=3, grain_end_policy=end, **options)
    model = _model()
    assert resolve_execution(train, model, streams=[stream]).pending
    assert resolve_execution(train, model, graphs_supported=True).pending
    decision = resolve_execution(train, model, streams=[stream], graphs_supported=True)
    assert decision.mode == expected and not decision.pending
    if end == "infinite" and expected == "all_groups":
        peer = StreamConfig(local="code")
        for sources in ([stream, peer], [stream.model_copy(update={"proportion": 1.0})]):
            assert resolve_execution(train, model, streams=sources, graphs_supported=True) == decision
    assert uses_grain_graph(train, decision)
    actual = grain_graph_schedule(train, model, dp=2, target=384, execution=decision)
    explicit = train.model_copy(update={"accelerator_graph": expected})
    assert actual == grain_graph_schedule(explicit, model, dp=2, target=384)
    if expected == "all_groups":
        assert actual["accelerator_graph"]["groups"] == 2
    else:
        assert actual["accelerator_graph"] == asdict(_layout())
    for edit in ({"weighted": True}, {"saved_schedule": {}}, {"graphs_supported": False}):
        facts = {"streams": [stream], "graphs_supported": True} | edit
        disabled = resolve_execution(train, model, **facts)
        assert disabled.mode == "off" and not disabled.pending
        assert grain_graph_schedule(train, model, dp=2, target=384, execution=disabled) == {}
    off = train.model_copy(update={"accelerator_graph": "off"})
    assert resolve_execution(off, model, streams=[stream], graphs_supported=True).mode == "off"


def test_auto_cannot_guess_full_rows_or_reinterpret_a_saved_graph():
    model = _model()
    train = recipe(steps=5, seq_len=128, global_batch_size=3)
    facts = dict(streams=[StreamConfig(local="books", pack_strategy="no_pack")], graphs_supported=True)
    assert resolve_execution(train, model, **facts).mode == "off"
    explicit = train.model_copy(update={"accelerator_graph": "per_group"})
    saved = grain_graph_schedule(explicit, model, dp=2, target=384)
    restored = resolve_execution(train, model, saved_schedule=saved)
    assert restored.mode == "per_group" and not restored.pending
    assert grain_graph_schedule(train, model, dp=2, target=384, execution=restored) == saved
    with pytest.raises(ValueError, match="device"):
        resolve_execution(train, model, saved_schedule=saved, graphs_supported=False)
    with pytest.raises(ValueError, match="schedule.accelerator_graph"):
        resolve_execution(explicit, model, saved_schedule={})
    with pytest.raises(ValueError, match="schedule.accelerator_graph"):
        resolve_execution(train, model, saved_schedule={"accelerator_graph": None})


def test_cumulative_does_not_change_reduction_policy_or_admit_messages():
    train = recipe(steps=5, grain_budget_policy="cumulative", grain_end_policy="infinite")
    explicit = train.model_copy(update={"accelerator_graph": "per_group"})
    with pytest.raises(ValueError, match="all_groups"):
        train.model_copy(update={"accelerator_graph": "all_groups"})
    for model, stream, conflict in (
        (_model(fsdp_defer_gradient_reduction=True), _sentence(), "fsdp_defer_gradient_reduction"),
        (_model(), StreamConfig(local="chat", data_type="messages"), "unweighted"),
        (_model(), StreamConfig(local="books", pack_strategy="no_pack"), "sentence_boundary"),
    ):
        automatic = resolve_execution(train, model, streams=[stream], graphs_supported=True)
        assert automatic.mode == "off" and conflict in automatic.reason
        with pytest.raises(ValueError, match=conflict):
            resolve_execution(explicit, model, streams=[stream], graphs_supported=True)


def test_cumulative_group_count_decreases_and_allows_an_empty_rank():
    layout = _layout()
    layout.validate_counts(_counts())
    short = _counts(
        gas=1,
        physical_slots=256,
        row_hashes=("tail",),
        rank_inputs=(7, 0),
        rank_losses=(2, 0),
        global_input_tokens=7,
        global_loss_tokens=2,
        in_row_padding=121,
    )
    layout.validate_counts(short)
    layout.validate_counts(_counts())
    for mode in ("all_groups", "per_group"):
        with pytest.raises(ValueError, match="whole-row"):
            _layout(mode=mode, groups=2).validate_counts(short)


@pytest.mark.parametrize(
    "edit",
    [
        {"mode": "all_groups"},
        {"mode": "auto"},
        {"groups": True},
        {"groups": 1},
        {"target": 383},
        {"local_batch_size": 0},
        {"dp": 2.0},
        {"seq_len": False},
        {"fsdp_defer_gradient_reduction": 0},
        {"fsdp_defer_gradient_reduction": True},
    ],
)
def test_invalid_saved_layout(edit):
    with pytest.raises(ValueError):
        _layout(**edit)


@pytest.mark.parametrize(
    "edit",
    [
        {"gas": 3, "physical_slots": 768, "dummy_slots": 384},
        {"gas": 2.0},
        {"global_input_tokens": 321},
        {"global_loss_tokens": 195},
        {"global_loss_tokens": 0, "rank_losses": (0, 0)},
        {"global_trajectories": 1},
        {"row_hashes": ("a", "b")},
        {"physical_slots": 511},
        {"dummy_slots": 127},
        {"in_row_padding": 63},
        {"rank_inputs": (257, 63)},
        {"rank_inputs": (160, 160)},  # Both ranks would require two of the three real rows.
        {"rank_inputs": (211, 109, 0)},
        {"rank_losses": (86, 110)},
    ],
)
def test_cumulative_rejects_corrupt_placement(edit):
    with pytest.raises(ValueError, match="group count"):
        _layout().validate_counts(_counts(**edit))
