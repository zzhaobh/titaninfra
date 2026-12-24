"""Guard old factory ambiguities without rewriting model or checkpoint identities."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ModelConfig
from titaninfra.monitoring.experiment import record_model_execution


def _digest(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("qwen2_5/7B-Instruct_titaninfra", {"attn_backend": "flex"}),
        ("qwen3/debugmodel", {"attn_backend": "varlen"}),
        ("gemma4/debugmodel", {}),
        ("gemma4/debugmodel_titaninfra", {"moe_top_k": 4}),
        ("gemma4/26B-A4B", {"moe_top_k": 8}),
    ],
)
def test_unchanged_execution_needs_no_new_metadata(name, options):
    model = make_test_model_config(name=name, **options)
    legacy = {**model.model_dump(mode="json"), "fsdp_explicit_prefetch": False}
    original = _digest(legacy)
    assert ModelConfig.from_manifest(legacy) == model
    with pytest.raises(ValueError, match="Unexpected model_execution"):
        ModelConfig.from_manifest(legacy, model_execution={"attn_backend": "varlen"})
    assert _digest(legacy) == original
    state = {}
    record_model_execution(state, model, None)
    assert state == {}


@pytest.mark.parametrize(
    ("name", "field", "value", "old"),
    [
        ("qwen2_5/debugmodel", "attn_backend", "varlen", "flex"),
        ("gemma4/debugmodel", "moe_top_k", 1, 4),
        ("gemma4/26B-A4B_titaninfra", "moe_top_k", 4, 8),
    ],
)
def test_archive_requires_matching_execution_and_exact_model_identity(name, field, value, old):
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    pipeline = dict(pp=2, num_pp_microbatches=2) if field == "attn_backend" else {}
    model = make_test_model_config(name=name, **{field: value}, **pipeline)
    fields = model.model_dump(mode="json")
    receipt = {field: value, "model_sha256": _digest(fields)}
    assert ModelConfig.model_validate(fields) == model
    assert "model_execution" not in fields
    train = make_test_train_config(data_loading="full_preload")
    spec = build_model_spec(model, train)
    output = SimpleNamespace(
        _model=model, trainer=SimpleNamespace(config=SimpleNamespace(model=spec), model_parts=[spec.layers[0]]),
        state={}, persist=Mock(), rank=1, metrics_rank=0,
    )
    OrdinaryRunOutput.initialize_experiment(output, train)
    assert output.state["model_execution"] == receipt
    stale = {**receipt, field: old}
    output.state = {"model_execution": stale}
    with pytest.raises(ValueError, match="Conflicting model_execution"):
        OrdinaryRunOutput.initialize_experiment(output, train)
    assert output.state["model_execution"] == stale
    assert ModelConfig.from_manifest(fields, model_execution=receipt).model_dump(mode="json") == fields
    for proof in (None, {}, {**receipt, field: old}, {**receipt, field: True}, {**receipt, "model_sha256": "0" * 64}):
        with pytest.raises(ValueError, match=rf"model\.{field}.*model_execution"):
            ModelConfig.from_manifest(fields, model_execution=proof)
    legacy = {**fields, "ac_memory_budget": 0.5}
    before = _digest(legacy)
    with pytest.raises(ValueError, match=field):
        ModelConfig.from_manifest(legacy, model_execution=receipt)
    assert _digest(legacy) == before
    with pytest.raises(ValidationError, match="model_execution"):
        ModelConfig.model_validate({**fields, "model_execution": receipt})
    if field == "attn_backend":
        from torchtitan.models.common.attention import FlexInnerAttention

        spec.layers[-1].attention.inner_attention = FlexInnerAttention.Config()
    else:
        moe = spec.layers[-1].moe
        branch = moe.router if value == 1 else moe.routed_experts.token_dispatcher
        branch.top_k = old
    output.state = {}
    with pytest.raises(ValueError, match=field):
        OrdinaryRunOutput.initialize_experiment(output, train)
    assert "model_execution" not in output.state
