"""Controlled budgeted rendering with fixed context and public RL guards."""

import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import BaseModel, ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from tests.sft.test_inkling2_loop import hf as hf_fixture
from titaninfra.rl.config import RendererConfig, RLConfig
from titaninfra.rl.environments.renderer import build_configured_renderer
from titaninfra.rl.runtime import monarch
from titaninfra.rl.sft_replay import verified_sft_record
from titaninfra.rl.types import BridgeAction

hf = hf_fixture
_BUDGET = {"min_side": 40, "max_side": 4096, "max_tokens_per_image": 1, "max_tokens_total": 2}


def _renderer_config():
    return RendererConfig(family="inkling2_loop", image_budget=_BUDGET, reasoning_effort=0.1)


def test_budget_schema_preserves_default_and_rejects_unverified_family():
    assert RendererConfig().model_dump(mode="json") == {"family": "kimi_vl"}
    config = _renderer_config()
    assert RendererConfig.model_validate(config.model_dump(mode="json")) == config
    with pytest.raises(ValidationError, match="verified Inkling image budget adapter"):
        RendererConfig(family="kimi_vl", image_budget=_BUDGET)
    with pytest.raises(ValidationError, match="4096"):
        RendererConfig(family="inkling2_loop", image_budget={**_BUDGET, "max_side": 4097})


@pytest.mark.parametrize(("prompt", "response", "context", "expected"), [(100, 40, 200, 100), (100, 40, 90, 50)])
def test_prompt_limit_reserves_response(prompt, response, context, expected):
    assert (
        _renderer_config().image_prompt_limit(
            max_prompt_tokens=prompt, max_response_tokens=response, max_context_tokens=context
        )
        == expected
    )


@pytest.mark.parametrize(("prompt", "response", "context"), [(100, 100, 100), (100, 105, 100), (True, 4, 100)])
def test_invalid_limits_fail_before_renderer_construction(prompt, response, context):
    with pytest.raises(ValueError, match="prompt space|positive prompt"):
        build_configured_renderer(
            None, _renderer_config(), max_prompt_tokens=prompt, max_response_tokens=response, max_context_tokens=context
        )


def test_native_renderer_bindings_are_repeatable_and_prefix_reuse_is_rejected(hf):
    with io.BytesIO() as stream:
        Image.new("RGBA", (81, 81), (33, 45, 250, 150)).save(stream, "PNG")
        image = base64.b64encode(stream.getvalue()).decode()
    messages = [
        {
            "role": "user",
            "blocks": [
                {"type": "image", "source": {"type": "base64", "data": image}},
                {"type": "text", "text": "What color is it?"},
            ],
        }
    ]
    config = _renderer_config().model_dump(mode="json")
    limits = dict(max_prompt_tokens=256, max_response_tokens=64, max_context_tokens=256)
    renderer = build_configured_renderer(hf, RendererConfig.model_validate(config), **limits)
    first = renderer.render(messages)
    second = build_configured_renderer(hf, RendererConfig.model_validate(config), **limits).render(messages)
    assert first.token_ids == second.token_ids
    assert len(first.token_ids) <= 192
    assert first.multimodal == second.multimodal
    assert first.receipt.options["image_budget"] == second.receipt.options["image_budget"]
    assert first.receipt.options["image_budget"]["available_prompt_tokens"] <= 192
    assert first.token_ids.count(200054) == 1
    assert first.multimodal[0].grid_thw == (1, 1, 1)
    result = renderer.bridge(first.token_ids, (renderer.stop_token_ids[0],), messages, allow_full_render=True)
    assert result.action == BridgeAction.REJECT


def test_monarch_pinned_renderer_forwards_budget_for_controlled_probe(hf, monkeypatch):
    import titaninfra.data.sft_utils as sft_utils

    monkeypatch.setattr(sft_utils, "load_tokenizer", lambda *args, **kwargs: hf)
    renderer = monarch._build_renderer(
        "/pinned/mini",
        model_family="inkling2_loop",
        renderer_family="inkling2_loop",
        renderer_config=_renderer_config(),
        max_prompt_tokens=200,
        max_response_tokens=51,
        max_context_tokens=199,
    )
    assert renderer.image_prompt_tokens == 148 and renderer.reasoning_effort == 0.1


def test_public_mini_rule_and_unchecked_runtime_both_fail_closed():
    base = build_config(gpus=4)
    budgeted = base.renderer.model_copy(update={"image_budget": _renderer_config().image_budget})
    data = base.model_dump()
    data["renderer"] = budgeted.model_dump()
    with pytest.raises(ValidationError, match="only supported in controlled renderer probes"):
        RLConfig.model_validate(data)
    data["generator"]["image_inputs"] = True
    with pytest.raises(ValidationError, match="image_inputs requires verified vLLM"):
        RLConfig.model_validate(data)
    bypass = BaseModel.model_copy(base, update={"renderer": budgeted})
    with pytest.raises(ValueError, match="only supported in controlled renderer probes"):
        monarch.MonarchRuntime(bypass)


def test_replay_refuses_budget_without_rerendering_archived_media():
    stream = SimpleNamespace(image_budget=_renderer_config().image_budget)
    with pytest.raises(ValueError, match="requires original image evidence"):
        verified_sft_record(None, {}, stream, None, seq_len=512)
