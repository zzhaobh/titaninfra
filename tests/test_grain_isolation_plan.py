"""Only a bound decoder can prove that independent record rows may share a mask."""

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from titaninfra.config import ClusterConfig, DSparkConfig, FusedSwiGLU, KernelConfig, StreamConfig, preflight
from titaninfra.models import load_model_spec
from titaninfra.planning.inputs import resolve_grain_isolation, validate_grain_visibility


def _model(**options):
    return make_test_model_config(**({"name": "qwen3/debugmodel", "attn_mask_type": "block_causal"} | options))


def _records(**options):
    return recipe(local_batch_size=2, global_batch_size=4, grain_budget_policy="cumulative", shuffle=False, **options)


@pytest.mark.parametrize("backend", ["flex", "varlen"])
def test_dense_boundaries_require_the_actual_inner_attention_in_every_layer(backend):
    model, train = _model(attn_backend=backend), _records()
    spec = load_model_spec(model.family, model.flavor, attn_backend=backend)
    assert resolve_grain_isolation(model, train)[0] is None
    assert resolve_grain_isolation(model, train, spec=spec)[0] == backend
    other = "varlen" if backend == "flex" else "flex"
    spec.layers[-1].attention.inner_attention = load_model_spec(
        model.family, model.flavor, attn_backend=other,
    ).layers[-1].attention.inner_attention
    with pytest.raises(ValueError, match=rf"conflicts with layers\.{len(spec.layers) - 1}"):
        resolve_grain_isolation(model, train, spec=spec)


def test_dense_override_parallelism_and_recurrent_state_are_separate_checks():
    model, train = _model(), _records()
    spec = load_model_spec(model.family, model.flavor)
    fused = _model(kernels=KernelConfig(overrides=(FusedSwiGLU(),)))
    assert resolve_grain_isolation(fused, train, spec=spec)[0] == "flex"
    with pytest.raises(ValueError, match="FusedSwiGLU"):
        resolve_grain_isolation(fused.model_copy(update={"attn_backend": "varlen"}), train, spec=spec)
    for dim in ("tp", "cp", "pp"):
        assert resolve_grain_isolation(_model(**{dim: 2}), train, spec=spec)[0] is None
    with pytest.raises(ValueError, match="override"):
        _records(torchtitan_overrides=["test.unverified"])
    hybrid = _model(name="qwen3_5/debugmodel")
    gated = load_model_spec(hybrid.family, hybrid.flavor)
    assert resolve_grain_isolation(hybrid, train, spec=gated)[0] is None
    spec.layers[-1].attention = gated.layers[0].attention
    assert resolve_grain_isolation(model, train, spec=spec)[0] is None


def test_loop_checks_sliding_masks_and_preserves_legacy_draft_sampling():
    from torchtitan.models.common.attention import FlexInnerAttention

    model = _model(name="inkling2_loop/debugmodel")
    spec = load_model_spec(model.family, model.flavor)
    draft = DSparkConfig(raw_model_path="/unopened")
    legacy = _records(speculative=draft)
    assert resolve_grain_isolation(model, legacy, spec=spec)[0] is None
    train = _records(speculative=draft.model_copy(update={"anchors_per_document": 2}))
    assert resolve_grain_isolation(model, train, spec=spec)[0] == "flex"
    spec.layers[0].attention.inner_attention = FlexInnerAttention.Config()
    with pytest.raises(ValueError, match="full and sliding masks"):
        resolve_grain_isolation(model, train, spec=spec)


@pytest.mark.parametrize("mask", ["causal", "block_causal"])
def test_explain_reports_isolation_without_mutating_admission(mask):
    streams = [StreamConfig(local="unopened", data_type="messages", pack_strategy="no_pack", repeat=4)]
    options = dict(model=_model(attn_mask_type=mask), train=_records(), streams=streams)
    plan = preflight(**options, cluster=ClusterConfig(gpus_per_node=1))
    before = plan.to_json()
    trace = plan.explain(**options)
    reason = "pending worker verification" if mask == "block_causal" else "independent records"
    assert reason in trace.data_loading.source
    assert plan.to_json() == before and reason not in before


def test_explicit_causal_packing_is_rejected_before_opening_training_or_validation():
    model = _model(attn_mask_type="causal")
    options = dict(model=model, cluster=ClusterConfig(gpus_per_node=1))
    packed = StreamConfig(local="unopened", pack_strategy="hard_truncate")
    for train, streams in (
        (recipe(steps=2), [packed]),
        (recipe(steps=2, val_streams=[packed], eval_steps=1), [StreamConfig(local="train", pack_strategy="no_pack")]),
    ):
        with pytest.raises(ValueError, match="causal requires explicit no_pack"):
            preflight(**options, train=train, streams=streams).require_valid()


@pytest.mark.parametrize("name", ["kimi_k2_7/Kimi-VL-A3B", "qwen3/30B-A3B_titaninfra"])
def test_existing_causal_text_alias_does_not_authorize_message_compaction(name):
    model = _model(name=name, attn_mask_type="causal")
    text = StreamConfig(local="unopened", pack_strategy="hard_truncate")
    validate_grain_visibility(model, [text], causal_text=True)
    with pytest.raises(ValueError, match="causal requires"):
        validate_grain_visibility(model, [StreamConfig(local="chat", data_type="messages")], causal_text=True)
    assert resolve_grain_isolation(model, _records())[0] is None


@pytest.mark.parametrize("data_type", ["text", "messages"])
def test_sequential_kimi_alias_rejects_unpacked_records_before_io(data_type):
    model = _model(name="kimi_k2_7/Kimi-VL-A3B", attn_mask_type="causal", dp_shard=1)
    train = recipe(steps=3, seq_len=2048, global_batch_size=1, shuffle=False)
    stream = StreamConfig(local="unopened", data_type=data_type, pack_strategy="no_pack")
    plan = preflight(model=model, train=train, streams=[stream], cluster=ClusterConfig(gpus_per_node=1))
    with pytest.raises(ValueError, match="Kimi-VL causal requires unweighted local hard_truncate text"):
        plan.require_valid()


def test_dp8_full_rows_require_document_markers_but_allow_implicit_weights_before_io():
    model = _model(
        name="qwen3/30B-A3B_titaninfra", dp_shard=8, ep=1, ep_backend="standard",
        ac_mode="selective", attn_mask_type="causal",
    )
    train = recipe(
        steps=3, seq_len=2048, global_batch_size=8, shuffle=False, grain_end_policy="infinite",
    )
    options = dict(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))
    for weight in (None, 1.0):
        source = StreamConfig(local="unopened", proportion=weight)
        preflight(streams=[source], **options).require_valid()
        without_markers = source.model_copy(update={"add_bos_eos": False})
        with pytest.raises(ValueError, match="DP8 infinite requires local streams with add_bos_eos=True"):
            preflight(streams=[without_markers], **options).require_valid()
