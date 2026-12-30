"""Exercise the installed TorchTitan configuration objects before launching a process group."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _rl
from tests.training_controls import build_ordinary_config
from titaninfra.config import RLConfig


def test_grain_end_policies_reject_removed_spelling_on_input_and_override():
    from titaninfra.config import TrainConfig

    config = make_test_train_config(steps=512)
    assert config.grain_end_policy == "strict"
    assert TrainConfig.model_json_schema()["properties"]["grain_end_policy"]["enum"] == [
        "strict", "drop_last", "infinite",
    ]
    with pytest.raises(ValidationError, match="grain_end_policy"):
        make_test_train_config(steps=512, grain_end_policy="cycle")
    with pytest.raises(ValidationError, match="grain_end_policy"):
        config.model_copy(update={"grain_end_policy": "cycle"})


def test_looping_text_layout_depends_on_packing_and_budget_regardless_of_shares():
    from titaninfra.config import StreamConfig
    from titaninfra.config.data import grain_full_row_layout

    plain = [StreamConfig(local=sid) for sid in ("a", "b")]
    mixed = [s.model_copy(update={"proportion": 0.5}) for s in plain]
    for streams in (plain, plain[:1], mixed):
        assert grain_full_row_layout(streams, "infinite", "exact")
        assert not grain_full_row_layout(streams, "infinite", "cumulative")
        assert not grain_full_row_layout(streams, "strict", "exact")
    for change in ({"pack_strategy": "full_sample"}, {"choose": 1}, {"repeat": 1.5}):
        assert not grain_full_row_layout([plain[0], plain[1].model_copy(update=change)], "infinite", "exact")


def test_bound_exact_moe_mix_requires_the_full_text_layout():
    from titaninfra.config import StreamConfig
    from titaninfra.config._grain import validate_grain_decoder

    model = make_test_model_config(
        name="qwen3/30B-A3B_titaninfra", dp_shard=8, ep=1, ep_backend="standard",
        ac_mode="selective", attn_mask_type="causal",
    )
    streams = [StreamConfig(local=sid, proportion=0.5, add_bos_eos=True) for sid in ("a", "b")]
    train = make_test_train_config(
        steps=512, grain_end_policy="infinite", global_batch_size=8, seq_len=2048, shuffle=False,
    )
    assert validate_grain_decoder(model, train, streams=streams) == "dp8"
    assert validate_grain_decoder(model, train, streams=streams[:1]) == "dp8"
    unweighted = [s.model_copy(update={"proportion": None}) for s in streams]
    assert validate_grain_decoder(model, train, streams=unweighted) == "dp8"
    short = streams[1].model_copy(update={"pack_strategy": "full_sample"})
    with pytest.raises(ValueError, match="exact infinite text"):
        validate_grain_decoder(model, train, streams=[streams[0], short])


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ("reduce_dtype", "bf16", "fp16"),
        ("reduce_dtype", "fp32", "float32"),
        ("reduce_dtype", "bf16", None),
        ("reduce_dtype", "fp32", True),
        ("enable_sequence_parallel", False, "false"),
        ("enable_sequence_parallel", True, 1),
        ("enable_sequence_parallel", False, None),
        ("fsdp_defer_gradient_reduction", True, "true"),
        ("fsdp_defer_gradient_reduction", False, 0),
        ("fsdp_defer_gradient_reduction", True, None),
        ("fsdp_unshard_in_current_stream", True, 1),
        ("fsdp_unshard_in_current_stream", False, "false"),
        ("fsdp_unshard_in_current_stream", True, None),
        ("fsdp_symm_mem_scope", "dense", "expert"),
        ("fsdp_symm_mem_scope", "all", True),
        ("fsdp_symm_mem_scope", None, "none"),
        ("fsdp_reshard_after_forward", "always", True),
        ("fsdp_reshard_after_forward", "never", False),
        ("fsdp_reshard_after_forward", "default", None),
    ],
)
def test_model_controls_validate_assignment_nested_update_and_reload(field, valid, invalid):
    recipe = _rl()
    original = recipe.model_dump_json()
    explicit = recipe.model.model_fields_set.copy()
    assert field not in explicit

    with pytest.raises(ValidationError) as construction:
        make_test_model_config(name=recipe.model.name, **{field: invalid})
    assert [error["loc"] for error in construction.value.errors()] == [(field,)]
    with pytest.raises(ValidationError) as assignment:
        setattr(recipe.model, field, invalid)
    assert [error["loc"] for error in assignment.value.errors()] == [(field,)]
    with pytest.raises(ValidationError) as nested:
        recipe.model_copy(update={"model": {field: invalid}})
    assert [error["loc"] for error in nested.value.errors()] == [("model", field)]
    payload = json.loads(original)
    payload["model"][field] = invalid
    with pytest.raises(ValidationError) as reload_error:
        RLConfig.model_validate_json(json.dumps(payload))
    assert [error["loc"] for error in reload_error.value.errors()] == [("model", field)]
    assert recipe.model_dump_json() == original
    assert recipe.model.model_fields_set == explicit

    assigned = recipe.model.model_copy()
    setattr(assigned, field, valid)
    updated = recipe.model_copy(update={"model": {field: valid}})
    assert assigned.model_fields_set == updated.model.model_fields_set == explicit | {field}
    restored = RLConfig.model_validate_json(updated.model_dump_json())
    for model in (assigned, updated.model, restored.model):
        value = getattr(model, field)
        assert type(value) is type(valid) and value == valid
        assert field in model.model_fields_set
    assert recipe.model_dump_json() == original
    assert recipe.model.model_fields_set == explicit


def test_fp32_compute_requires_fp32_storage_before_engine_construction():
    model = make_test_model_config(name="qwen3/0.6B", dtype="fp32", param_dtype="fp32", reduce_dtype="bf16")
    archived = model.model_dump(mode="json")
    requirement = r"model\.dtype='fp32' requires model\.param_dtype='fp32'"
    with pytest.raises(ValueError, match=requirement):
        type(model).model_validate({**archived, "param_dtype": "bf16"})
    with pytest.raises(ValueError, match=requirement):
        model.model_copy(update={"param_dtype": "bf16"})
    with pytest.raises(ValueError, match=requirement):
        model.param_dtype = "bf16"
    assert model.model_dump(mode="json") == archived
    actual = build_ordinary_config(model, make_test_train_config())
    assert actual.precision.dtype == actual.precision.param_dtype == "float32"
    assert actual.precision.reduce_dtype == "bfloat16"


@pytest.mark.parametrize("loading", [{}, {"data_loading": "streaming"}], ids=["default", "streaming"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"reduce_dtype": "bf16"},
        {"fsdp_defer_gradient_reduction": True},
        {"enable_sequence_parallel": False},
    ],
)
def test_parallel_and_precision_projection(loading, options):
    model = make_test_model_config(name="qwen3/0.6B", tp=2, attn_mask_type="block_causal", **options)
    train = make_test_train_config(**loading)
    assert train.uses_grain
    actual = build_ordinary_config(type(model).model_validate_json(model.model_dump_json()), train)
    assert actual.precision.dtype == "float32" and actual.precision.param_dtype == "bfloat16"
    assert actual.precision.reduce_dtype == ("bfloat16" if "reduce_dtype" in options else "float32")
    assert actual.parallelism.enable_sequence_parallel == options.get("enable_sequence_parallel", True)
    assert actual.parallelism.fsdp_defer_gradient_reduction == options.get("fsdp_defer_gradient_reduction", False)
    assert actual.training.num_tokens_per_microbatch_per_dp_rank == train.local_batch_size * train.seq_len


@pytest.mark.parametrize(
    ("mode", "lazy", "disabled", "per_group"),
    [
        ("auto", False, False, False),
        ("off", True, True, False),
        ("all_groups", False, False, False),
        ("per_group", False, False, True),
        ("auto", True, True, False),
    ],
)
def test_graph_choices_reach_installed_training_config(tmp_path, monkeypatch, mode, lazy, disabled, per_group):
    from torchtitan.distributed import accelerator_graph

    from tests.test_grain_accelerator_graph import _loader, _pair

    monkeypatch.setattr(accelerator_graph, "accelerator_graphs_supported", lambda: True)
    model, train = _pair(mode)
    train = train.model_copy(update={"preprocess_microbatch_groups_lazily": lazy})
    # Auto selection needs the real unweighted looping text stream, not just a model and a device flag.
    actual = build_ordinary_config(model, train, dataloader_cfg=_loader(tmp_path)).training
    assert actual.disable_accelerator_graphs is disabled
    assert actual.accelerator_graph_per_microbatch_group is per_group
    assert actual.preprocess_microbatch_groups_lazily is lazy


def test_conflict_rejected_before_starting_a_run(monkeypatch):
    from tests.test_grain_accelerator_graph import _pair
    from titaninfra.engine import pretrain

    model, train = _pair("per_group", defer=True)
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    with pytest.raises(ValueError, match="accelerator_graph.*fsdp_defer_gradient_reduction"):
        pretrain.run_train(model, train, [])


@pytest.mark.parametrize("offload", [False, True])
def test_cpu_offload_seeds_shards_independently_but_keeps_replicas_identical(offload):
    model = make_test_model_config(name="qwen3/0.6B", cpu_offload=offload, dp_shard=2, dp_replicate=2)
    config = build_ordinary_config(model, make_test_train_config())
    assert config.parallelism.fsdp_enable_cpu_offloading is offload
    assert config.debug.distinct_seed_mesh_axes == (["pp", "dp_shard"] if offload else ["pp"])
    for degree in ("tp", "cp"):
        with pytest.raises(ValueError, match="cpu_offload.*tp=1.*cp=1"):
            model.model_copy(update={"cpu_offload": True, degree: 2})
    assert model.tp == model.cp == 1


@pytest.mark.parametrize("scope", ["dense", "all"])
def test_symmetric_memory_validates_device_before_communication(monkeypatch, scope):
    import torch

    monkeypatch.delenv("LOCAL_RANK", raising=False)

    model = make_test_model_config(name="qwen3/0.6B", fsdp_symm_mem_scope=scope)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="fsdp_symm_mem_scope"):
        model.to_torchtitan_parallelism_config()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    assert model.to_torchtitan_parallelism_config().fsdp_symm_mem_scope == scope


@pytest.mark.parametrize(
    "visible,rank,current,expected,allowed",
    [(2, 1, 0, 1, False), (2, 0, 1, 0, True), (1, 7, 0, 0, True)],
)
def test_symmetric_memory_checks_the_worker_device(monkeypatch, visible, rank, current, expected, allowed):
    from contextlib import contextmanager

    import torch
    from torchtitan.tools import utils

    from titaninfra.engine import pretrain

    model = make_test_model_config(name="qwen3/0.6B", fsdp_symm_mem_scope="all")
    train = make_test_train_config()
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setattr(utils, "device_type", "cuda")
    monkeypatch.setattr(utils, "device_module", torch.cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    active = [current]
    observed = []

    @contextmanager
    def select(device):
        active.append(device.index)
        try:
            yield
        finally:
            active.pop()

    def capability():
        observed.append(active[-1])
        return (9, 0) if active[-1] == 0 else (8, 0)

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    if allowed:
        assert model.to_torchtitan_parallelism_config().fsdp_symm_mem_scope == "all"
    else:
        with pytest.raises(ValueError, match="fsdp_symm_mem_scope"):
            pretrain.run_train(model, train, [])
    assert observed == [expected]
    assert active == [current]


def test_current_stream_requires_an_ordered_decoder_prefetch_chain():
    from titaninfra.engine._pretrain_helpers import _resolve_training_execution

    model = make_test_model_config(name="qwen3/0.6B", fsdp_unshard_in_current_stream=True)
    train = make_test_train_config()
    assert build_ordinary_config(model, train).parallelism.fsdp_unshard_in_current_stream
    with pytest.raises(ValueError, match="multimodal"):
        model.model_copy(update={"name": "inkling2_loop/Mini"})
    for spec in [SimpleNamespace(mtp_layers=[1]), SimpleNamespace(multimodal_encoder_fqns=["vision_tower"])]:
        with pytest.raises(ValueError, match="fsdp_unshard_in_current_stream.*MTP"):
            _resolve_training_execution(model, train, spec)


def test_gemma_decoder_inherits_current_stream_prefetch():
    from titaninfra.config._grain import validate_grain_decoder

    # Gemma4 here is a decoder. Its EP hook shards expert weights before the normal decoder setup.
    model = make_test_model_config(
        name="gemma4/debugmodel",
        ep=2,
        dp_shard=2,
        ac_mode="selective",
        attn_mask_type="block_causal",
        fsdp_unshard_in_current_stream=True,
    )
    train = make_test_train_config(grain_end_policy="infinite", global_batch_size=2, steps=512)
    assert validate_grain_decoder(model, train, world_size=2) == "parallel_moe"
    assert build_ordinary_config(model, train).parallelism.fsdp_unshard_in_current_stream


@pytest.mark.parametrize("defer,reduce", [(False, "fp32"), (True, "fp32"), (False, "bf16")])
def test_rl_engine_consumes_separate_precision_and_training_options(tmp_path, monkeypatch, defer, reduce):
    from tests.rl.test_trainer_service import _config, _model, _train
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.rl.services.trainer import _default_engine_factory

    # Keep the actual engine constructor and model schema. Stop at the device boundary.
    monkeypatch.setattr(TrainingEngine, "_initialize_distributed_runtime", lambda self: None)
    recipe = _config(
        model=_model(fsdp_defer_gradient_reduction=defer, reduce_dtype=reduce),
        train=_train(dump_folder=str(tmp_path), ckpt_subdir=str(tmp_path / "ckpt"), accelerator_graph="off"),
    )
    engine = _default_engine_factory(recipe, "")
    assert engine.config.parallelism.fsdp_defer_gradient_reduction is defer
    assert engine.config.training.disable_accelerator_graphs
    assert (engine.precision.dtype, engine.precision.param_dtype) == ("float32", "bfloat16")
    assert engine.precision.reduce_dtype == {"fp32": "float32", "bf16": "bfloat16"}[reduce]
