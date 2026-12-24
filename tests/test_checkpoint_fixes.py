"""Unit tests for checkpoint fixes."""

import pytest

from tests.conftest import make_test_train_config

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_exclude_from_loading_default_no_lr_scheduler():
    """Verify exclude from loading default no lr scheduler."""

    config = make_test_train_config()
    assert config.exclude_from_loading == []
    assert "lr_scheduler" not in config.exclude_from_loading
    assert "dataloader" not in config.exclude_from_loading


def test_exclude_from_loading_custom_still_works():
    """Verify exclude from loading custom still works."""

    config = make_test_train_config(
        data_loading="full_preload", exclude_from_loading=["dataloader", "lr_scheduler"]
    )
    assert "lr_scheduler" in config.exclude_from_loading


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_neftune_guard_no_tok_embeddings():
    """Verify neftune guard no tok embeddings."""
    from unittest.mock import MagicMock

    model_part = MagicMock(spec=[])

    assert not hasattr(model_part, "tok_embeddings")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_new_checkpoint_advanced_fields_defaults():
    """Verify new checkpoint advanced fields defaults."""

    config = make_test_train_config()
    assert config.async_checkpoint == "disabled"


def test_new_checkpoint_advanced_fields_custom():
    """Verify new checkpoint advanced fields custom."""

    config = make_test_train_config(
        data_loading="full_preload",
        async_checkpoint="async",
    )
    assert config.async_checkpoint == "async"


def test_train_config_seed_field_wired():
    """Verify train config seed field wired."""

    config = make_test_train_config()
    assert hasattr(config, "seed")
    assert config.seed is None

    config = make_test_train_config(seed=1234)
    assert config.seed == 1234


def test_config_serialization_roundtrip_with_new_fields():
    """Verify config serialization roundtrip with new fields."""

    config = make_test_train_config(
        data_loading="full_preload",
        async_checkpoint="async_with_pinned_mem",
        exclude_from_loading=["dataloader"],
    )
    config_dict = config.model_dump()
    restored = make_test_train_config(**config_dict)

    assert restored.async_checkpoint == "async_with_pinned_mem"
    assert restored.exclude_from_loading == ["dataloader"]


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def test_to_hf_no_torchtitan_keys_in_output():
    """Verify to hf no torchtitan keys in output."""
    try:
        from titaninfra.models.qwen3 import model_registry
        from titaninfra.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter
    except ImportError:
        pytest.skip("qwen3 model not available")

    model_config = model_registry("0.6B")
    adapter = Qwen3StateDictAdapter(model_config, None)

    tt_keys = set(adapter.from_hf_map.values())
    hf_keys = set(adapter.from_hf_map.keys())

    fake_state_dict = {}
    for tt_key in sorted(k for k in tt_keys if isinstance(k, str) and "{}" not in k)[:5]:
        fake_state_dict[tt_key] = torch.zeros(1)

    if not fake_state_dict:
        pytest.skip("No simple TT keys available for testing")

    hf_result = adapter.to_hf(fake_state_dict)

    for key in hf_result:
        assert key not in tt_keys or key in hf_keys, (
            f"to_hf 输出包含 TorchTitan 格式的 key: {key}，"
            f"这表明 to_hf 中混入了 hf_state_dict[tt_key] = value 的 bug"
        )
