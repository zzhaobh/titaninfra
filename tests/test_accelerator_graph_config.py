from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import StreamConfig
from titaninfra.config._execution import resolve_execution


def _bound_graph(model_spec):
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = make_test_train_config(steps=4, grain_end_policy="infinite")
    text = StreamConfig(local="train", tokenizer_name="qwen3", pack_strategy="hard_truncate")
    return resolve_execution(train, model, model_spec=model_spec, streams=[text], graphs_supported=True)


def test_multimodal_models_disable_accelerator_graphs():
    assert _bound_graph(SimpleNamespace(multimodal_encoder_fqns=())).mode == "all_groups"
    model_spec = SimpleNamespace(multimodal_encoder_fqns=("vision_encoder",))
    result = _bound_graph(model_spec)
    assert result.disable_accelerator_graphs and "multimodal_encoder_fqns" in result.reason


def test_multimodal_owner_class_disables_accelerator_graphs():
    model_spec = SimpleNamespace(_owner=SimpleNamespace(multimodal_encoder_fqns=("vision_encoder",)))
    assert _bound_graph(model_spec).disable_accelerator_graphs
    model_spec.multimodal_encoder_fqns = ()
    assert _bound_graph(model_spec).disable_accelerator_graphs
    layout = SimpleNamespace(_owner=SimpleNamespace(vision_parameter_layout=object()))
    result = _bound_graph(layout)
    assert result.disable_accelerator_graphs and "vision tower" in result.reason


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("kimi_vl/A3B", "vision tower"),
        ("kimi_k2_7/Kimi-VL-A3B", "multimodal_encoder_fqns"),
    ],
)
def test_kimi_vl_disables_capture_even_for_text_before_starting_a_worker(monkeypatch, name, reason):
    from titaninfra.engine import pretrain

    model = make_test_model_config(name=name, ep=1)
    # Grain rejects these decoders before the model-specific graph check.
    train = make_test_train_config(data_loading="full_preload")
    decision = resolve_execution(train, model)
    assert decision.disable_accelerator_graphs and reason in decision.reason
    monkeypatch.setattr(pretrain, "_run_train", lambda *a, **kw: pytest.fail("worker started"))
    for mode in ("all_groups", "per_group"):
        with pytest.raises(ValueError, match=rf"train.accelerator_graph.*model.name.*{reason}.*'off'"):
            pretrain.run_train(model, train.model_copy(update={"accelerator_graph": mode}), [])


@pytest.mark.parametrize(
    ("family", "flavor", "owner", "vision"),
    [
        ("kimi_vl", "A3B", "KimiVLModel", True),
        ("deepseek_v3", "kimi_vl_a3b", "DeepSeekV3Model", False),
        ("kimi_k2_7", "debugmodel", "KimiK25Model", True),
        ("kimi_k2_7", "Kimi-VL-A3B", "KimiK25Model", True),
        ("kimi_k2_7", "Kimi-K2.5", "KimiK25Model", True),
        ("kimi_k2_7", "moonlight-16B-A3B", "KimiK2Model", False),
        ("inkling2_loop", "debugmodel", "Inkling2Mini", True),
        ("qwen3_5", "debugmodel", "Qwen35MultimodalModel", True),
        ("muse_glimmer", "debugmodel", "MuseGlimmerModel", False),
        ("muse_glimmer", "debugmodel_mm", "MuseGlimmerMultimodalModel", True),
        ("muse_spark", "debugmodel", "MuseSparkModel", False),
        ("muse_spark", "debugmodel_mm", "MuseSparkMultimodalModel", True),
    ],
)
def test_graph_preflight_agrees_with_the_bound_model_class(family, flavor, owner, vision):
    pytest.importorskip("torchtitan")
    from titaninfra.engine.pretrain import _load_model_spec

    model = make_test_model_config(name=f"{family}/{flavor}")
    spec = _load_model_spec(family, flavor, seq_len=512)
    assert spec._owner.__name__ == owner
    # This matrix includes text-only MoE controls outside Grain graph admission.
    train = make_test_train_config(data_loading="full_preload", seq_len=512)
    result = resolve_execution(train, model, model_spec=spec, graphs_supported=True)
    assert result.disable_accelerator_graphs is vision
    assert resolve_execution(train, model) == result
    for mode in ("all_groups", "per_group"):
        explicit = train.model_copy(update={"accelerator_graph": mode})
        if vision:
            with pytest.raises(ValueError, match="train.accelerator_graph.*model.name"):
                resolve_execution(explicit, model)
        else:
            assert resolve_execution(explicit, model).mode == mode
            assert resolve_execution(explicit, model, model_spec=spec, graphs_supported=True).mode == mode


def test_text_only_models_only_disable_accelerator_graphs_for_ep():
    # The shared EP guard is only reached after loader-specific checks.
    train = make_test_train_config(data_loading="full_preload")
    model_spec = SimpleNamespace(multimodal_encoder_fqns=())
    model = make_test_model_config(name="deepseek_v3/16B")
    assert resolve_execution(train, model, model_spec=model_spec, graphs_supported=True).mode == "all_groups"
    result = resolve_execution(train, model.model_copy(update={"ep": 2}), model_spec=model_spec, graphs_supported=True)
    assert result.disable_accelerator_graphs and "model.ep" in result.reason
