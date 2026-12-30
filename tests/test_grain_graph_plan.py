"""Grain graph requests, CPU preflight and worker binding, without accelerator initialization."""

import json
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_preflight_rebind import _rewrite
from tests.test_preflight_recovery import _data
from titaninfra.config import ClusterConfig, StreamConfig, preflight
from titaninfra.config._execution import grain_graph_schedule, resolve_execution
from titaninfra.planning.admission import bind_grain_target, bind_launch
from titaninfra.planning.inputs import InputPlan, plan_inputs
from titaninfra.planning.resolution import RuntimeReceipt


@pytest.fixture
def launch(tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.delenv("TORCHELASTIC_RESTART_COUNT", raising=False)
    return path


def _layout(requested="auto", *, cumulative=False):
    model = make_test_model_config(
        name="qwen3/0.6B", attn_mask_type="block_causal", fsdp_defer_gradient_reduction=False,
    )
    train = recipe(
        accelerator_graph=requested, steps=3, seq_len=128, global_batch_size=2, shuffle=False,
        grain_end_policy="infinite", grain_budget_policy="cumulative" if cumulative else "exact",
    )
    packing = dict(pack_strategy="sentence_boundary", sentence_end_tokens=["."]) if cumulative else {}
    stream = StreamConfig(local="unopened.jsonl", stream_id="text", tokenizer_name="qwen3", **packing)
    return dict(model=model, train=train, streams=[stream])


@pytest.mark.parametrize(("cumulative", "requested", "selected"), [
    (False, "auto", "all_groups"),
    (True, "auto", "per_group"),
    (True, "per_group", "per_group"),
    (False, "off", "off"),
])
def test_graph_decision_binds_the_worker_without_changing_the_cpu_plan(launch, cumulative, requested, selected):
    layout = _layout(requested, cumulative=cumulative)
    plan = preflight(cluster=ClusterConfig(gpus_per_node=1), **layout)
    launch.write_text(plan.to_json())
    cpu = plan.require_valid()
    assert cpu.execution.pending == (requested == "auto")
    assert f"accelerator_graph={'pending' if requested == 'auto' else selected}" in plan.summary()
    assert bind_launch(world_size=1, **layout) == cpu
    bound = bind_launch(world_size=1, graphs_supported=True, **layout)
    assert bound.execution == resolve_execution(graphs_supported=True, **layout)
    assert not bound.execution.pending and bound.execution.mode == selected
    assert bound.inputs == cpu.inputs
    for hits, delivery in ((0, "streaming"), (1, "mixed"), (2, "preload")):
        stats = {"text": {"row_deliveries": 2, "row_hits": hits}}
        explanation = plan.explain(**layout, observed=RuntimeReceipt(rank=0, grain_cache=stats))
        assert explanation.grain_cache[0].delivery == delivery
        assert explanation.compilation.requested_graph == requested
        assert explanation.compilation.trainer_graph == cpu.execution
    assert plan.to_json() == launch.read_text()
    if requested == "per_group":
        with pytest.raises(ValueError, match="device"):
            bind_launch(world_size=1, graphs_supported=False, **layout)
    else:
        unsupported = bind_launch(world_size=1, graphs_supported=False, **layout)
        assert unsupported.execution.mode == "off" and not unsupported.execution.pending


def test_admission_checks_the_original_pending_decision_before_accepting_the_worker(launch):
    layout = _layout(cumulative=True)
    plan = preflight(cluster=ClusterConfig(gpus_per_node=1), model=layout["model"], train=layout["train"])
    launch.write_text(plan.to_json())
    messages = StreamConfig(local="unopened.jsonl", data_type="messages", tokenizer_name="qwen3")
    worker = bind_launch(world_size=1, graphs_supported=True, **(layout | {"streams": [messages]}))
    assert worker.execution.mode == "off" and not worker.execution.pending
    assert "sentence_boundary" in worker.execution.reason
    _rewrite(launch, lambda rows: rows[0]["execution"].update(mode="per_group"))
    with pytest.raises(ValueError, match="Worker execution"):
        bind_launch(world_size=1, graphs_supported=True, **layout)


def test_auto_checks_bound_cumulative_target_without_requiring_fixed_update_lengths():
    layout = _layout(cumulative=True)
    model = layout["model"]
    train = layout["train"].model_copy(update={"global_batch_size": -1})
    execution = resolve_execution(train, model, streams=layout["streams"], graphs_supported=True)
    assert execution.mode == "per_group"
    with pytest.raises(ValueError, match="accelerator_graph.*divisible"):
        plan_inputs(model, train, dp=1, saved_target=129, execution=execution)
    eager = resolve_execution(train, model, saved_schedule={})
    assert plan_inputs(model, train, dp=1, saved_target=129, execution=eager).token_target == 129


@pytest.mark.parametrize("mode", ["off", "per_group", "all_groups"])
def test_plan_rebinds_saved_mode_before_reading_the_real_checkpoint(tmp_path, launch, mode):
    from tests.test_grain_loader import config
    from tests.test_grain_plan import stream
    from tests.test_grain_unified_mix import build

    layout = _layout()
    model = layout["model"]
    train = layout["train"].model_copy(update={"seq_len": 8})
    saved = train.model_copy(update={"accelerator_graph": mode})
    schedule = grain_graph_schedule(saved, model, dp=1, target=16)
    # An unversioned infinite sampler could stop a row at EOF. Capture the
    # new contract from an actual cross-pass draw before rebinding the graph.
    source = stream(tmp_path, ["0123456789"], "text", pack_strategy="hard_truncate")
    cfg = config(source.config, steps=train.steps, global_batch_size=2, mode="infinite")
    with build(cfg, width=train.seq_len) as loader:
        first = loader.prepare_step()
        batches = iter(loader)
        for _ in range(first.gas):
            next(batches)
        loader.commit(first.step)
        data = json.loads(loader.state_dict()["data_plan"])
        assert data["planner"]["rollover"] == "stream-v1"
    checkpoint = {"data": data, "info": {"dp": 1, "schedule": schedule}}
    if mode != "off":
        legacy = dict(checkpoint, data=_data(mode="infinite"))
        archived = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), checkpoint=legacy)
        with pytest.raises(ValueError, match="accelerator_graph"):
            archived.require_valid()
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), checkpoint=checkpoint)
    launch.write_text(plan.to_json())
    bound = bind_launch(model=model, train=train, streams=layout["streams"], world_size=1, graphs_supported=True)
    assert bound.recovery.graph_mode == bound.execution.mode == mode
    assert not bound.execution.pending
    assert bind_grain_target(bound, model, train, SimpleNamespace(**checkpoint)) == 16
    if mode != "off":
        wrong = StreamConfig(local="unopened.jsonl", data_type="messages", tokenizer_name="qwen3")
        with pytest.raises(ValueError, match="hard_truncate"):
            bind_launch(model=model, train=train, streams=[wrong], world_size=1, graphs_supported=True)
    other = train.model_copy(update={"accelerator_graph": "off" if mode != "off" else "per_group"})
    checkpoint["info"]["schedule"] = grain_graph_schedule(other, model, dp=1, target=16)
    with pytest.raises(ValueError, match="graph_mode"):
        bind_grain_target(bound, model, train, SimpleNamespace(**checkpoint))


@pytest.mark.parametrize("cumulative", [False, True])
def test_text_preparation_cap_requires_a_deterministic_single_stream(cumulative):
    layout = _layout(cumulative=cumulative)
    train = layout["train"]
    (stream,) = layout["streams"]

    def budget(source=stream, **edits):
        options = dict(
            source_records=1, seq_len=train.seq_len, steps=train.steps, target=2 * train.seq_len,
            mode=train.grain_end_policy, shuffle=False, streams=[source],
        )
        return InputPlan.prepared_row_bytes(source, **(options | edits))

    # A single source record can fill several physical rows. The worker
    # still needs proof of actual reuse and room for the complete pool.
    assert budget() > 4096 + 64 * train.seq_len
    for edit in (
        {"source_records": None}, {"steps": None}, {"target": None}, {"shuffle": True},
        {"mode": "strict"}, {"streams": [stream, stream]},
    ):
        assert budget(**edit) is None
    explicit = stream.model_copy(update={"proportion": 1.0})
    assert budget(explicit) == (None if cumulative else budget())
    for edit in ({"choose": 1}, {"repeat": 2}, {"proportion": 0.0}):
        assert budget(stream.model_copy(update=edit)) is None
