"""CPU checks for model field bounds, cross-field edits and manifest reloads."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config
from titaninfra.config import LoRAConfig, ModelConfig, RLConfig

_DENSE = "qwen3/8B"
_MOE = "deepseek_v3/16B"


@pytest.mark.parametrize("name", ["gemma4/26B-A4B", "gemma4/debugmodel"])
def test_gemma_symmetric_memory_cannot_exclude_its_custom_moe(name):
    model = make_test_model_config(name=name)
    assert model.fsdp_symm_mem_scope is None
    assert model.model_copy(update={"fsdp_symm_mem_scope": "all"}).fsdp_symm_mem_scope == "all"
    with pytest.raises(ValidationError, match="model.fsdp_symm_mem_scope='dense'.*gemma4/.*None.*'all'"):
        model.fsdp_symm_mem_scope = "dense"
    assert model.fsdp_symm_mem_scope is None
    with pytest.raises(ValidationError, match="custom MoE"):
        ModelConfig.model_validate({**model.model_dump(), "fsdp_symm_mem_scope": "dense"})


@pytest.mark.parametrize("name", ["gemma4/26B-A4B", "gemma4/debugmodel"])
@pytest.mark.parametrize("sp", [False, True])
def test_gemma_layout_rejects_tp_even_without_dense_sequence_parallelism(name, sp):
    model = make_test_model_config(name=name, enable_sequence_parallel=sp)
    with pytest.raises(ValidationError, match="gemma4/.*model.tp=2.*model.tp=1"):
        model.tp = 2
    assert model.tp == 1
    with pytest.raises(ValidationError, match="model.tp=1"):
        ModelConfig.model_validate({**model.model_dump(), "tp": 2})


@pytest.mark.parametrize(
    "name",
    [
        "kimi_k2_7/Kimi-VL-A3B",
        "kimi_vl/Kimi-VL-A3B",
        "qwen3_5/debugmodel",
        "muse_glimmer/debugmodel_mm",
        "muse_spark/debugmodel_mm",
    ],
)
def test_vision_models_reject_current_stream_at_configuration_time(name):
    model = make_test_model_config(name=name)
    with pytest.raises(ValidationError, match="fsdp_unshard_in_current_stream.*multimodal.*False") as exc:
        model.model_copy(update={"fsdp_unshard_in_current_stream": True})
    assert name in str(exc.value)
    assert not model.fsdp_unshard_in_current_stream


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        (_DENSE, "dp_shard", 0),
        (_DENSE, "dp_shard", -2),
        (_DENSE, "dp_replicate", 0),
        (_DENSE, "kernel_impls", ["  "]),
        (_DENSE, "pipeline_parallel_schedule", " "),
        (_DENSE, "dp_replicas", 2),
        (_MOE, "moe_top_k", 0),
        (_MOE, "moe_load_balance_coeff", float("nan")),
        (_MOE, "moe_aux_loss_coeff", float("inf")),
    ],
)
def test_invalid_model_field_location(name, field, value):
    payload = make_test_model_config(name=name).model_dump()
    with pytest.raises(ValidationError, match=field) as error:
        ModelConfig.model_validate({**payload, field: value})
    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("field", ["tp", "pp", "cp", "ep", "dp_shard", "dp_replicate", "moe_top_k"])
def test_boolean_is_not_a_parallel_degree_or_count(field):
    with pytest.raises(ValidationError, match=field):
        make_test_model_config(name=_MOE, **{field: True})


@pytest.mark.parametrize("degree", [-1, 1, 2])
def test_explicit_and_automatic_shard_counts_survive_reload(degree):
    model = make_test_model_config(name=_DENSE, dp_shard=degree, dp_replicate=1)
    assert ModelConfig.model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize("name", ["qwen3/", "qwen3/ ", " qwen3/8B", "qwen3/8B/extra"])
def test_name_requires_family_and_flavor(name):
    with pytest.raises(ValidationError, match="family/flavor"):
        make_test_model_config(name=name)


@pytest.mark.parametrize("name", ["kimi_k3/Kimi-K3", "qwen3_5/122B-A10B", "qwen3_5/397B-A17B", "qwen3/debugmodel_moe"])
def test_moe_variants_keep_expert_parallelism(name):
    with pytest.warns(UserWarning, match="NCCL AllToAll"):
        model = make_test_model_config(name=name, ep=2)
    assert model.is_moe_model() and model.ep == 2


@pytest.mark.parametrize(
    ("option", "value"),
    [("moe_top_k", 1), ("moe_load_balance_coeff", 0.001), ("moe_aux_loss_coeff", 0.1), ("freeze_expert_bias", True)],
)
def test_dense_models_reject_moe_only_overrides(option, value):
    model = make_test_model_config(name=_MOE, **{option: value})
    with pytest.raises(ValidationError, match=rf"{option}=.*MoE"):
        model.model_copy(update={"name": _DENSE})
    assert model.name == _MOE


def test_zero_bias_coefficient_is_still_an_explicit_moe_override():
    with pytest.raises(ValidationError, match=r"moe_load_balance_coeff=0\.0 requires a MoE model"):
        make_test_model_config(name=_DENSE, moe_load_balance_coeff=0.0)
    with pytest.raises(ValidationError, match="moe_load_balance_coeff > 0"):
        make_test_model_config(name=_MOE, moe_load_balance_coeff=0.0)


@pytest.mark.parametrize("budget", [-0.01, 0.0, 0.49, 0.5, 0.51, 1.0, 1.01, float("nan")])
def test_budget_migration_is_explicit_and_only_accepts_the_inactive_default(budget):
    model = make_test_model_config(name=_DENSE, compile=True, ac_mode="full")
    before = model.model_dump_json()
    with pytest.raises(ValidationError, match="Remove model.ac_memory_budget.*removed"):
        model.model_copy(update={"ac_memory_budget": budget})
    old = {**model.model_dump(), "ac_memory_budget": budget}
    if budget == 0.5:
        assert ModelConfig.from_manifest(old) == model
        assert old["ac_memory_budget"] == 0.5
    else:
        with pytest.raises(ValidationError, match="Remove model.ac_memory_budget"):
            ModelConfig.from_manifest(old)
    assert model.model_dump_json() == before
    assert ModelConfig.model_validate_json(before) == model
    with pytest.raises(ValidationError, match="memory_budget.*TorchTitan"):
        model.ac_mode = "memory_budget"
    assert model.ac_mode == "full"


@pytest.mark.parametrize("key", ["enable_async_tensor_parallel", "fsdp_explicit_prefetch"])
def test_ambiguous_restores_fail_even_when_compiled(key):
    model = make_test_model_config(name=_DENSE, tp=2, compile=True)
    old = {**model.model_dump(), "enable_async_tensor_parallel": False, "fsdp_explicit_prefetch": False}
    assert ModelConfig.from_manifest(old) == model
    with pytest.raises(ValidationError, match=key):
        ModelConfig.model_validate(old)
    for legacy in (0, True, None, "false"):
        with pytest.raises(ValidationError, match=key):
            ModelConfig.from_manifest(old | {key: legacy})
    assert model.compile and key not in model.model_dump()


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("ep", 6, r"model\.ep=6.*128 experts"),
        ("ep", 4, r"model\.ep=4.*divide model\.dp_shard=6"),
        ("dp_shard", 3, r"model\.ep=2.*divide model\.dp_shard=3"),
        ("tp", 2, r"model\.tp=2"),
        ("cp", 2, r"model\.cp=2"),
        ("pp", 2, r"model\.pp=1"),
    ],
)
def test_mini_rejects_impossible_topology_before_launch(field, value, message):
    model = make_test_model_config(name="inkling2_loop/Mini", dp_shard=6, ep=2)
    before = model.model_dump_json()
    with pytest.raises(ValidationError, match=message):
        setattr(model, field, value)
    assert model.model_dump_json() == before
    with pytest.raises(ValidationError, match=message):
        model.model_copy(update={field: value})
    with pytest.raises(ValidationError, match=message):
        ModelConfig.model_validate(model.model_dump() | {field: value})
    assert ModelConfig.model_validate_json(before) == model


def test_override_revalidates_both_sides_and_preserves_explicit_fields():
    model = make_test_model_config(name=_MOE)
    fields = model.model_fields_set.copy()
    with pytest.raises(ValidationError, match="ep_backend='deepep'.*ep>1"):
        model.ep_backend = "deepep"
    assert model.model_fields_set == fields
    assert model.ep_backend == "standard"
    parallel = model.model_copy(update={"ep": 2, "ep_backend": "deepep"})
    with pytest.raises(ValidationError, match="ep_backend='deepep'.*ep>1"):
        parallel.ep = 1
    assert parallel.ep == 2
    parallel.ep_backend = "hybridep"
    assert parallel.ep_backend == "hybridep"
    assert ModelConfig.model_validate_json(parallel.model_dump_json()) == parallel


def test_nested_override_and_manifest_report_the_model_field(tmp_path):
    from examples.rl.kimi_tool_math import make_kimi_tool_math_config

    recipe = make_kimi_tool_math_config(dump_folder=str(tmp_path), ckpt_subdir="ckpt")
    original = recipe.model_dump_json()
    with pytest.raises(ValidationError, match="dp_shard") as override:
        recipe.model_copy(update={"model": {"dp_shard": 0}})
    assert override.value.errors()[0]["loc"] == ("model", "dp_shard")
    assert recipe.model_dump_json() == original
    payload = recipe.model_dump(mode="json")
    payload["model"].update(ep_backend="deepep", ep=1)
    with pytest.raises(ValidationError, match="ep_backend='deepep'.*ep>1") as reload:
        RLConfig.model_validate(payload)
    assert reload.value.errors()[0]["loc"] == ("model",)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rank", 0),
        ("rank", -1),
        ("rank", True),
        ("rank", "8"),
        ("rank", 8.0),
        ("alpha", 0),
        ("alpha", float("inf")),
        ("alpha", float("nan")),
        ("alpha", True),
        ("target_modules", []),
        ("target_modules", [""]),
        ("target_modules", ["layers.*.wo"]),
        ("target_modules", ["wq", "wq"]),
        ("trainable_modules", ["head", "head"]),
        ("trainable_modules", [" output"]),
        ("trainable_modules", ["layers..0"]),
        ("expert_adapter_layout", "unknown"),
        ("enabled", True),
    ],
)
def test_lora_invalid_inputs(field, value):
    with pytest.raises(ValidationError, match=field) as error:
        make_test_model_config(name=_DENSE, lora={"rank": 8} | {field: value})
    assert error.value.errors()[0]["loc"] == ("lora", field)


def test_lora_defaults_and_editing():
    base = make_test_model_config(name=_DENSE)
    assert base.lora is None
    assert base == base.model_copy(update={"lora": None})
    with pytest.raises(ValidationError, match="rank"):
        LoRAConfig()
    adapter = LoRAConfig(rank=3)
    assert adapter.model_dump() == dict(
        rank=3, alpha=16.0, target_modules=None, trainable_modules=[], expert_adapter_layout="per_expert"
    )
    one = make_test_model_config(name=_DENSE, lora=adapter)
    assert one.lora == adapter
    changed = one.model_copy(update={"lora": {"alpha": 24, "target_modules": ["wq"]}})
    assert changed.lora == LoRAConfig(rank=3, alpha=24, target_modules=["wq"])
    assert changed.model_copy(update={"lora": None}) == base
    with pytest.raises(ValidationError, match="rank"):
        changed.lora.rank = None
    assert changed.lora.rank == 3
    assert one.lora.alpha == 16.0 and one.lora.target_modules is None
    one.lora.trainable_modules.append("output")
    assert LoRAConfig(rank=3).trainable_modules == []


def test_lora_archive_requires_unmixed_schema_and_preserves_original_model_execution():
    import hashlib
    import json

    model = make_test_model_config(name="qwen2_5/debugmodel", attn_backend="varlen")
    original = model.model_dump(mode="json", exclude={"lora"})
    adapter = LoRAConfig(rank=8, alpha=32, target_modules=["attention.wo"], trainable_modules=["output"])
    legacy = {**original, **{f"lora_{k}": v for k, v in adapter.model_dump().items()}}
    raw = json.dumps(legacy, sort_keys=True)
    receipt = {"attn_backend": "varlen", "model_sha256": hashlib.sha256(raw.encode()).hexdigest()}
    with pytest.raises(ValidationError, match="lora_rank"):
        ModelConfig.model_validate(legacy)
    with pytest.raises(ValueError, match="mixes"):
        ModelConfig.from_manifest(legacy | {"lora": None})
    with pytest.raises(ValueError, match="attn_backend"):
        ModelConfig.from_manifest(legacy | {"lora_rank": 0}, model_execution=receipt)
    restored = ModelConfig.from_manifest(legacy, model_execution=receipt)
    assert restored == model.model_copy(update={"lora": adapter})
    assert ModelConfig.model_validate_json(restored.model_dump_json()) == restored
    assert json.dumps(legacy, sort_keys=True) == raw


def test_lora_disabled_archive_and_unknown_fields():
    base = make_test_model_config(name=_DENSE)
    fields = base.model_dump(mode="json", exclude={"lora"})
    old = fields | dict(
        lora_rank=None,
        lora_alpha=16.0,
        lora_target_modules=None,
        lora_trainable_modules=[],
        lora_expert_adapter_layout="per_expert",
    )
    assert ModelConfig.from_manifest(old) == base == ModelConfig.from_manifest(fields)
    for field, value in (
        ("alpha", 32),
        ("target_modules", ["wq"]),
        ("trainable_modules", ["output"]),
        ("expert_adapter_layout", "shared_outer"),
    ):
        with pytest.raises(ValueError, match=f"lora_{field}.*lora_rank"):
            ModelConfig.from_manifest(old | {f"lora_{field}": value})
    with pytest.raises(ValidationError, match="lora_dropout"):
        ModelConfig.from_manifest(old | {"lora_dropout": 0.1})
    with pytest.raises(ValidationError, match="rank"):
        ModelConfig.from_manifest(old | {"lora_rank": False})


def test_lora_layout_is_resolved_against_projections_instead_of_names():
    model = make_test_model_config(name=_DENSE, lora=LoRAConfig(rank=8, expert_adapter_layout="shared_outer"))
    assert model.lora.expert_adapter_layout == "shared_outer"
    old = model.model_dump(mode="json", exclude={"lora"}) | {
        "lora_rank": 8,
        "lora_expert_adapter_layout": "shared_outer",
    }
    assert ModelConfig.from_manifest(old) == model


def test_dualpipev_needs_pipeline_and_experts_without_activation_recomputation():
    model = make_test_model_config(name=_MOE, pp=2, ep=2, ep_backend="deepep", pipeline_parallel_schedule="DualPipeV")
    with pytest.raises(ValidationError, match="dualpipev.*pp>1.*ep>1"):
        model.pp = 1
    with pytest.raises(ValidationError, match="dualpipev.*pp>1.*ep>1"):
        model.model_copy(update={"ep": 1, "ep_backend": "standard"})
    with pytest.raises(ValidationError, match="dualpipev.*ac_mode='none'"):
        model.ac_mode = "full"
    assert (model.pp, model.ep, model.ac_mode) == (2, 2, "none")
