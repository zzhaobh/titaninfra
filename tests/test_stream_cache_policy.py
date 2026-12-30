"""Grain owns record retention. Recipes still control the remote file cache."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from titaninfra.config import StreamConfig, TrainConfig


@pytest.mark.parametrize("value", ["auto", "resident", "window", "stream", None])
def test_stale_stream_cache_setting_requires_removal(value):
    message = r"Remove StreamConfig\.cache_policy"
    raw = {"local": "unmounted", "cache_policy": value}
    with pytest.raises(ValidationError, match=message):
        StreamConfig.model_validate(raw)
    with pytest.raises(ValidationError, match=message):
        make_test_train_config(val_streams=[raw], eval_steps=1)
    with pytest.raises(ValidationError, match=message):
        StreamConfig(local="unmounted").model_copy(update={"cache_policy": value})


def test_automatic_reuse_keeps_remote_limits_and_replay_options():
    stream = StreamConfig(local="cache", remote="s3://bucket/train", cache_limit="1 GiB")
    saved = stream.model_dump_json()
    assert "cache_policy" not in saved
    restored = StreamConfig.model_validate_json(saved)
    assert restored.cache_limit == "1 GiB"
    assert "cache_policy" not in restored.replay_options()
    assert restored.replay_options() == stream.replay_options()
    with pytest.raises(ValidationError, match="cache_limit.*remote"):
        stream.model_copy(update={"remote": None})


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_cache_setting_absent_from_recipe_schemas(mode):
    for schema in (
        StreamConfig.model_json_schema(mode=mode),
        TrainConfig.model_json_schema(mode=mode)["$defs"]["StreamConfig"],
    ):
        assert "cache_policy" not in schema["properties"]
        assert "cache_limit" in schema["properties"]


@pytest.mark.parametrize("locale", ["en", "zh-CN"])
def test_stream_field_reference(locale):
    docs = Path(__file__).resolve().parents[1] / "docs" / locale
    config = (docs / "config.md").read_text(encoding="utf-8")
    section = config.split("\n## StreamConfig\n", 1)[1].split("\n## ", 1)[0]
    assert sorted(re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE)) == sorted(StreamConfig.model_fields)
