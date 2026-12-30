"""Stream identity retains the pre-optimization checkpoint digest."""

from unittest.mock import Mock, patch

import pytest

from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.grain_packing import Stream, digest
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.multimodal.image_processor import KIMI_IMAGE_RECIPE


@pytest.mark.parametrize("vision", [False, True])
def test_identity_serializes_live_options_once(vision):
    config = StreamConfig(
        local="cache/train",
        remote="s3://bucket/train",
        cache_limit="1 GiB",
        family="kimi_vl" if vision else "qwen3",
        data_type="messages" if vision else "text",
        resolution_policy=ResolutionPolicy() if vision else None,
    )
    stream = Stream(config, Mock(spec=IndexedSource, digest="snapshot"), None, "assets")
    legacy = config.replay_options(mode="json", exclude={"local", "remote", "cache_limit"})
    if vision:
        legacy["image_recipe"] = KIMI_IMAGE_RECIPE
    expected = digest(("train", "snapshot", "assets", legacy))
    with patch.object(StreamConfig, "replay_options", autospec=True, side_effect=StreamConfig.replay_options) as dump:
        assert stream.identity == expected
        dump.assert_called_once_with(config, mode="json")


@pytest.mark.parametrize("change", [{"local": "new/train"}, {"cache_limit": "2 GiB"}])
def test_identity_still_rejects_live_drift_before_excluding_paths_and_file_limits(change):
    config = StreamConfig(local="old/train", remote="s3://bucket/train", cache_limit="1 GiB", family="qwen3")
    stream = Stream(config, Mock(spec=IndexedSource, digest="snapshot"), None, "assets")
    original = stream.identity
    for field, value in change.items():
        setattr(config, field, value)
    with pytest.raises(ValueError, match="stream config drift"):
        _ = stream.identity
    assert Stream(config, stream.source, None, stream.assets).identity == original
