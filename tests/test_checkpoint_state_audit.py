"""Unit tests for checkpoint state audit."""

from unittest.mock import MagicMock

import pytest

from tests.conftest import make_test_model_config, make_test_train_config


class TestCheckpointConfigMapping:
    """Tests for test checkpoint config mapping."""

    @staticmethod
    def _build_config(**overrides):
        """Build config."""
        from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
        from titaninfra.utils.resume import CheckpointSetup

        train_config = make_test_train_config(**overrides)
        model_config = make_test_model_config(name="qwen3/0.6B")
        ckpt_setup = CheckpointSetup(
            ckpt_subdir="checkpoints",
            dump_folder="./outputs",
            initial_load_path=None,
            initial_load_in_hf=False,
        )

        model_spec = MagicMock()
        model_spec.cls = MagicMock()
        model_spec.config = {}
        model_spec.display_name = "test"

        try:
            tt_config = build_torchtitan_trainer_config(
                model_spec=model_spec,
                hf_assets_path="/fake/tokenizer",
                dump_folder="./outputs",
                dataloader_cfg=MagicMock(),
                validator_cfg=MagicMock(),
                train_config=train_config,
                model_config=model_config,
                ckpt_setup=ckpt_setup,
                ckpt_dir="checkpoints",
                build_quantization_config_fn=lambda mc: {},
            )
            return tt_config.checkpointer
        except ImportError:
            pytest.skip("torchtitan not available")

    def test_keep_latest_k_mapping(self):
        """Verify keep latest k mapping."""
        ckpt_cfg = self._build_config(keep_latest_k=5)
        assert ckpt_cfg.keep_latest_k == 5

    def test_keep_latest_k_default(self):
        """Verify keep latest k default."""
        ckpt_cfg = self._build_config()
        assert ckpt_cfg.keep_latest_k == 3

    def test_async_checkpoint_rejected_for_grain(self):
        """Grain requires synchronous full checkpoints."""
        with pytest.raises(ValueError, match="synchronous full checkpoints"):
            make_test_train_config(async_checkpoint="async")

    def test_async_checkpoint_disabled_default(self):
        """Verify async checkpoint disabled default."""
        ckpt_cfg = self._build_config()
        assert ckpt_cfg.async_mode == "disabled"

    def test_exclude_from_loading_rejected_for_grain(self):
        """Grain requires full checkpoint state."""
        with pytest.raises(ValueError, match="full checkpoint state"):
            make_test_train_config(exclude_from_loading=["dataloader", "lr_scheduler"])

    def test_ckpt_interval_mapping(self):
        """Verify ckpt interval mapping."""
        ckpt_cfg = self._build_config(ckpt_interval=200)
        assert ckpt_cfg.interval == 200

    def test_initial_load_hf_mode(self):
        """Verify initial load hf mode."""
        from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
        from titaninfra.utils.resume import CheckpointSetup

        ckpt_setup = CheckpointSetup(
            ckpt_subdir="checkpoints",
            dump_folder="./outputs",
            initial_load_path="/fake/hf/model",
            initial_load_in_hf=True,
        )

        try:
            tt_config = build_torchtitan_trainer_config(
                model_spec=MagicMock(),
                hf_assets_path="/fake/tokenizer",
                dump_folder="./outputs",
                dataloader_cfg=MagicMock(),
                validator_cfg=MagicMock(),
                train_config=make_test_train_config(),
                model_config=make_test_model_config(name="qwen3/0.6B"),
                ckpt_setup=ckpt_setup,
                ckpt_dir="checkpoints",
                build_quantization_config_fn=lambda mc: {},
            )
        except ImportError:
            pytest.skip("torchtitan not available")

        assert tt_config.checkpointer.initial_load_in_hf is True
        assert tt_config.checkpointer.initial_load_model_only is True
        assert tt_config.checkpointer.initial_load_path == "/fake/hf/model"

    def test_initial_load_model_only_override(self):
        from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
        from titaninfra.utils.resume import CheckpointSetup

        ckpt_setup = CheckpointSetup(
            ckpt_subdir="checkpoints",
            dump_folder="./outputs",
            initial_load_path="/fake/dcp/base",
            initial_load_in_hf=False,
        )
        try:
            tt_config = build_torchtitan_trainer_config(
                model_spec=MagicMock(),
                hf_assets_path="/fake/tokenizer",
                dump_folder="./outputs",
                dataloader_cfg=MagicMock(),
                validator_cfg=MagicMock(),
                train_config=make_test_train_config(initial_load_model_only=True),
                model_config=make_test_model_config(name="qwen3/0.6B"),
                ckpt_setup=ckpt_setup,
                ckpt_dir="checkpoints",
                build_quantization_config_fn=lambda mc: {},
            )
        except ImportError:
            pytest.skip("torchtitan not available")

        assert tt_config.checkpointer.initial_load_model_only is True

    def test_lora_checkpoint_type_map_matches_native_upstream_contract(self):
        from torchtitan.components.checkpointer import CheckpointManager

        from titaninfra.engine._pretrain_helpers import _build_lora_checkpoint_type_map

        model_config = make_test_model_config(
            name="qwen3/0.6B",
            lora_rank=8,
            lora_trainable_modules=["layers.0.attention"],
        )
        type_map = _build_lora_checkpoint_type_map(model_config)

        assert type_map.fn("layers.0.attention.wqkv.lora_a.weight").value == "new"
        assert type_map.fn("layers.0.attention.wqkv.weight").value == "checkpoint"
        assert type_map.fn("layers.0.feed_forward.w13.weight").value == "base"

        checkpoint = CheckpointManager.Config(
            folder="checkpoints",
            interval=1,
            model_param_checkpoint_type_map=type_map,
        )
        assert checkpoint.model_param_checkpoint_type_map is type_map


# ============================================================================
# ============================================================================


class TestDataMetricsPluginResume:
    """Tests for test data metrics plugin resume."""

    def test_plugin_no_state_dict_method(self):
        """Verify plugin no state dict method."""
        from titaninfra.utils.metrics_plugin import DataMetricsPlugin

        plugin = DataMetricsPlugin(tokens_per_step=4096)
        assert not hasattr(plugin, "state_dict")
        assert not hasattr(plugin, "load_state_dict")

    def test_plugin_works_from_zero(self):
        """Verify plugin works from zero."""
        from titaninfra.utils.metrics_plugin import DataMetricsPlugin

        plugin = DataMetricsPlugin(
            tokens_per_step=8192,
            stream_total_tokens={"zh": 1_000_000, "en": 500_000},
            stream_proportions={"zh": 0.7, "en": 0.3},
        )

        metrics = plugin.collect(step=0, trainer=None)
        assert metrics["data/total_tokens_seen"] == 0.0

        metrics = plugin.collect(step=100, trainer=None)
        assert metrics["data/total_tokens_seen"] == 100 * 8192
        assert metrics["data/zh/tokens"] == 100 * 8192 * 0.7
        assert metrics["data/en/tokens"] == 100 * 8192 * 0.3

    def test_plugin_epoch_progress_from_zero(self):
        """Verify plugin epoch progress from zero."""
        from titaninfra.utils.metrics_plugin import DataMetricsPlugin

        plugin = DataMetricsPlugin(
            tokens_per_step=4096,
            stream_total_tokens={"data": 40960},
            stream_proportions={"data": 1.0},
        )

        # 10 steps × 4096 tokens = 40960 = 1 epoch
        metrics = plugin.collect(step=10, trainer=None)
        assert abs(metrics["data/data/epoch_progress"] - 1.0) < 1e-6

    def test_plugin_protocol_compliance(self):
        """Verify plugin protocol compliance."""
        from titaninfra.utils.metrics_plugin import DataMetricsPlugin, MetricsPlugin

        plugin = DataMetricsPlugin(tokens_per_step=4096)
        assert isinstance(plugin, MetricsPlugin)
