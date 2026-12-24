"""Data configuration must fail before opening a source or starting a worker."""

import pytest
from pydantic import ValidationError

from titaninfra.config import (
    ArithmeticDatasetConfig,
    GSM8KDatasetConfig,
    ImageBudgetConfig,
    Inkling2ImageBudgetConfig,
    MessageMaskConfig,
    OpenMathDatasetConfig,
    PackStrategy,
    ResolutionPolicy,
    RLConfig,
    StreamConfig,
    TrainConfig,
    VisionTrainingConfig,
)
from titaninfra.config.data import validate_streams_mixing_mode


@pytest.mark.parametrize("side", [40, 41, 4095, 4096])
def test_mini_minimum_grid_includes_both_pixel_boundaries(side):
    cells = ((side + 39) // 40) ** 2
    budget = Inkling2ImageBudgetConfig(min_side=side, max_side=side, max_tokens_per_image=cells, max_tokens_total=cells)
    assert Inkling2ImageBudgetConfig.model_validate_json(budget.model_dump_json()) == budget
    for field in ("max_tokens_per_image", "max_tokens_total"):
        with pytest.raises(ValidationError, match=field):
            budget.model_copy(update={field: cells - 1})
    assert budget.max_tokens_per_image == budget.max_tokens_total == cells


@pytest.mark.parametrize("field", ["min_side", "max_side"])
@pytest.mark.parametrize("side", [39, 4097])
def test_mini_out_of_range_side_fails_even_with_enough_tokens(field, side):
    values = dict(min_side=40, max_side=4096, max_tokens_per_image=10609, max_tokens_total=10609)
    with pytest.raises(ValidationError, match=field):
        Inkling2ImageBudgetConfig(**(values | {field: side}))
    with pytest.raises(ValidationError) as exc:
        StreamConfig(
            local="pending",
            data_type="messages",
            family="inkling2_loop",
            resolution_policy={"min_pixels": 1},
            image_budget=values | {field: side},
        )
    assert exc.value.errors()[0]["loc"][0] == "image_budget"


def test_mini_nested_override_rechecks_the_caps_and_preserves_the_original():
    stream = StreamConfig(
        local="pending",
        data_type="messages",
        family="inkling2_loop",
        resolution_policy={"min_pixels": 1},
        image_budget=ImageBudgetConfig(min_side=40, max_side=4096, max_tokens_per_image=4, max_tokens_total=3),
    )
    before = stream.model_dump_json()
    with pytest.raises(ValidationError, match="max_tokens_total"):
        stream.model_copy(update={"image_budget": {"min_side": 41}})
    with pytest.raises(ValidationError, match="resolution_policy"):
        stream.resolution_policy = None
    assert stream.model_dump_json() == before
    updated = stream.model_copy(update={"image_budget": {"min_side": 41, "max_tokens_total": 4}})
    assert updated.image_budget.max_side == 4096
    assert updated.image_budget.max_tokens_per_image == 4
    assert StreamConfig.model_validate_json(updated.model_dump_json()) == updated


def test_resolution_bounds_and_atomic_assignment():
    policy = ResolutionPolicy(min_pixels=1, max_pixels=1)
    with pytest.raises(ValidationError, match="min_pixels.*max_pixels"):
        policy.min_pixels = 2
    assert policy.min_pixels == 1
    stream = StreamConfig(local="unmounted", resolution_policy=policy)
    assert stream.pack_strategy is PackStrategy.FULL_SAMPLE
    with pytest.raises(ValidationError, match="full_sample"):
        stream.model_copy(update={"pack_strategy": "hard_truncate"})
    with pytest.raises(ValidationError) as exc:
        stream.model_copy(update={"resolution_policy": {"max_pixels": False}})
    assert exc.value.errors()[0]["loc"] == ("resolution_policy", "max_pixels")
    assert stream.resolution_policy.max_pixels == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("local", "  "),
        ("local", "s3://bucket/data"),
        ("remote", " "),
        ("remote", "https://example.org/dataset"),
        ("remote", "s3://"),
        ("remote", "s3://bucket/../train"),
        ("split", ".."),
        ("split", "one/two"),
        ("stream_id", ""),
        ("tokenizer_name", " "),
        ("family", ""),
        ("text_key", ""),
        ("messages_key", "\t"),
        ("repeat", float("inf")),
        ("proportion", float("nan")),
        ("choose", True),
        ("chat_template", "qwen3"),
    ],
)
def test_stream_validation_rejects_invalid_values_at_the_field(field, value):
    with pytest.raises(ValidationError) as exc:
        StreamConfig.model_validate({"local": "future-mount", field: value})
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("limit", ["", "0", "0 GiB", "-1", "1.5g", "abc"])
def test_remote_cache_size(limit):
    stream = StreamConfig(local="cache", remote="s3://bucket/train", cache_limit="1 GiB")
    with pytest.raises(ValidationError, match="cache_limit"):
        stream.model_copy(update={"cache_limit": limit})
    with pytest.raises(ValidationError, match="cache_limit.*remote"):
        stream.remote = None
    assert stream.remote == "s3://bucket/train"


@pytest.mark.parametrize(
    "field,value",
    [
        ("messages_key", "chat"),
        ("sft_mask_mode", "manual"),
        ("thinking_scale", 0.0),
        ("thinking_mode", "off"),
        ("max_turns", 1),
        ("validate_template_alignment", True),
        ("history_policy", {"insert_summary": True}),
    ],
)
def test_message_options_require_messages(field, value):
    stream = StreamConfig(local="pending", data_type="messages", **{field: value})
    with pytest.raises(ValidationError, match=field):
        stream.model_copy(update={"data_type": "text"})
    assert stream.data_type == "messages"


def test_sentence_packing_requires_real_markers_and_plain_text():
    stream = StreamConfig(local="pending", pack_strategy="sentence_boundary", sentence_end_tokens=["\n"])
    for update in ({"sentence_end_tokens": []}, {"sentence_end_tokens": [""]}, {"data_type": "messages"}):
        with pytest.raises(ValidationError, match="sentence_boundary"):
            stream.model_copy(update=update)


def test_zero_weight_can_disable_one_source_only_if_another_remains():
    off = StreamConfig(local="off", proportion=0)
    active = StreamConfig(local="active", proportion=1)
    validate_streams_mixing_mode([off, active])
    with pytest.raises(ValueError, match="proportion"):
        validate_streams_mixing_mode([off, active.model_copy(update={"proportion": 0})])


def test_replay_includes_resolved_marker_without_making_it_an_explicit_recipe_option():
    stream = StreamConfig(local="pending", data_type="messages")
    fields = stream.model_fields_set.copy()
    assert "add_bos_eos" not in fields
    assert stream.replay_options(mode="json")["add_bos_eos"] is True
    assert stream.model_fields_set == fields
    assert "add_bos_eos" not in stream.model_dump()
    changed = stream.model_copy(update={"message_mask": {"supervise_only": ["action"]}})
    assert changed.sft_mask_mode == "manual"
    assert changed.family is changed.tokenizer_name is None
    assert changed.model_copy(update={"family": "qwen3"}).message_mask == changed.message_mask
    with pytest.raises(ValidationError, match="qwen3"):
        changed.model_copy(update={"family": "llama3"})
    with pytest.raises(ValidationError, match="add_bos_eos"):
        changed.model_copy(update={"add_bos_eos": True})
    assert StreamConfig.model_validate_json(changed.model_dump_json()).replay_options() == changed.replay_options()


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_history_policy_schema_is_embeddable_in_training_recipes(mode):
    for model in (StreamConfig, TrainConfig, RLConfig):
        schema = model.model_json_schema(mode=mode)
        stream = schema if model is StreamConfig else schema["$defs"]["StreamConfig"]
        options = stream["properties"]["history_policy"]["anyOf"]
        assert {"type": "null"} in options
        (policy,) = (entry for entry in options if entry.get("type") == "object")
        assert policy["additionalProperties"] is False
        assert set(policy["properties"]) == {"per_type", "keep_last_n", "insert_summary"}
        assert policy["then"]["properties"]["per_type"]["maxProperties"] == 0
        assert policy["else"]["properties"]["keep_last_n"]["minimum"] == 1
        assert "thinking" in policy["properties"]["per_type"]["propertyNames"]["enum"]
        action = policy["properties"]["per_type"]["additionalProperties"]
        assert action["additionalProperties"] is False
        assert set(action["properties"]["action"]["enum"]) == {"keep", "drop", "summarize"}
        assert "summary_template" in action["properties"]


def test_stream_history_round_trip_and_unknown_fields():
    policy = {"keep_last_n": 1, "per_type": {"thinking": {"action": "drop"}}}
    stream = StreamConfig(local="pending", data_type="messages", history_policy=policy)
    assert stream.replay_options(mode="json")["history_policy"] == {
        "keep_last_n": 1,
        "insert_summary": False,
        "per_type": {"thinking": {"action": "drop", "summary_template": None}},
    }
    summary = stream.model_copy(update={"history_policy": {"insert_summary": True}})
    assert summary.replay_options(mode="json")["history_policy"] == {
        "keep_last_n": None,
        "insert_summary": True,
        "per_type": {},
    }
    assert StreamConfig.model_validate_json(stream.model_dump_json()).history_policy == stream.history_policy
    for change in (
        {"keep_last_n": True},
        {"keep_last": 2},
        {"insert_summary": True},
        {"per_type": {"thinking": {"action": "drop", "extra": True}}},
        {"per_type": {"thinking": {"action": "keep", "summary_template": "unused"}}},
        {"per_type": {"thinking": {"action": "summarize", "summary_template": " "}}},
        {"per_type": {"misspelled": {"action": "keep"}}},
    ):
        with pytest.raises(ValidationError, match="history_policy"):
            stream.model_copy(update={"history_policy": policy | change})


def test_dataset_window_mask_and_vision_overrides():
    window = OpenMathDatasetConfig(offset=2, max_samples=3, scan_rows=5)
    with pytest.raises(ValidationError, match="scan_rows.*offset.*max_samples"):
        window.model_copy(update={"scan_rows": 4})
    with pytest.raises(ValidationError, match="seed"):
        ArithmeticDatasetConfig(seed=True)
    with pytest.raises(ValidationError, match="revision"):
        GSM8KDatasetConfig(split="train", revision=" ")
    mask = MessageMaskConfig(supervise_only=["text"])
    with pytest.raises(ValidationError, match="supervise_only"):
        mask.model_copy(update={"supervise_only": ["text", "text"]})
    with pytest.raises(ValidationError, match="float32"):
        mask.type_overrides = {"text": 1e39}
    assert mask.type_overrides == {}
    vision = VisionTrainingConfig(backbone={"freeze": False, "lr_multiplier": 1.0})
    with pytest.raises(ValidationError) as exc:
        vision.model_copy(update={"backbone": {"lr_multiplier": float("inf")}})
    assert exc.value.errors()[0]["loc"] == ("backbone", "lr_multiplier")
    assert vision.backbone.lr_multiplier == 1.0
