"""Unit tests for wandb utils."""

import os

from tests.conftest import make_test_train_config


class TestSetupWandbEnv:
    """Tests for test setup wandb env."""

    def _make_config(self, **overrides):
        """Make config."""
        defaults = {
            "enable_wandb": True,
            "wandb_project": None,
            "wandb_entity": None,
            "wandb_run_name": None,
            "wandb_run_id": None,
            "wandb_tags": None,
            "wandb_notes": None,
            "wandb_mode": None,
        }
        defaults.update(overrides)
        return make_test_train_config(**defaults)

    def test_disabled_wandb_sets_nothing(self, monkeypatch):
        """Verify disabled wandb sets nothing."""
        from titaninfra.utils.wandb import setup_wandb_env

        for key in ["WANDB_PROJECT", "WANDB_TEAM", "WANDB_RUN_NAME"]:
            monkeypatch.delenv(key, raising=False)

        config = self._make_config(enable_wandb=False, wandb_project="should-not-set")
        setup_wandb_env(config)

        assert "WANDB_PROJECT" not in os.environ
        assert "WANDB_TEAM" not in os.environ
        assert "WANDB_RUN_NAME" not in os.environ

    def test_enabled_wandb_sets_non_none_fields(self, monkeypatch):
        """Verify enabled wandb sets non none fields."""
        from titaninfra.utils.wandb import setup_wandb_env

        env_keys = [
            "WANDB_PROJECT", "WANDB_TEAM", "WANDB_RUN_NAME",
            "WANDB_RUN_ID", "WANDB_RUN_TAGS", "WANDB_RUN_NOTES",
            "WANDB_MODE",
        ]
        for key in env_keys:
            monkeypatch.delenv(key, raising=False)

        config = self._make_config(
            enable_wandb=True,
            wandb_project="my-project",
            wandb_entity="my-team",
            wandb_run_name="run-001",
            wandb_mode="offline",
        )
        setup_wandb_env(config)

        assert os.environ["WANDB_PROJECT"] == "my-project"
        assert os.environ["WANDB_TEAM"] == "my-team"
        assert os.environ["WANDB_RUN_NAME"] == "run-001"
        assert os.environ["WANDB_MODE"] == "offline"
        assert "WANDB_RUN_ID" not in os.environ
        assert "WANDB_RUN_TAGS" not in os.environ
        assert "WANDB_RUN_NOTES" not in os.environ

    def test_all_fields_set(self, monkeypatch):
        """Verify all fields set."""
        from titaninfra.utils.wandb import setup_wandb_env

        env_keys = [
            "WANDB_PROJECT", "WANDB_TEAM", "WANDB_RUN_NAME",
            "WANDB_RUN_ID", "WANDB_RUN_TAGS", "WANDB_RUN_NOTES",
            "WANDB_MODE",
        ]
        for key in env_keys:
            monkeypatch.delenv(key, raising=False)

        config = self._make_config(
            enable_wandb=True,
            wandb_project="proj",
            wandb_entity="team",
            wandb_run_name="run",
            wandb_run_id="abc123",
            wandb_tags="tag1,tag2",
            wandb_notes="test run notes",
            wandb_mode="online",
        )
        setup_wandb_env(config)

        assert os.environ["WANDB_PROJECT"] == "proj"
        assert os.environ["WANDB_TEAM"] == "team"
        assert os.environ["WANDB_RUN_NAME"] == "run"
        assert os.environ["WANDB_RUN_ID"] == "abc123"
        assert os.environ["WANDB_RUN_TAGS"] == "tag1,tag2"
        assert os.environ["WANDB_RUN_NOTES"] == "test run notes"
        assert os.environ["WANDB_MODE"] == "online"

    def test_none_fields_skipped(self, monkeypatch):
        """Verify none fields skipped."""
        from titaninfra.utils.wandb import setup_wandb_env

        env_keys = [
            "WANDB_PROJECT", "WANDB_TEAM", "WANDB_RUN_NAME",
            "WANDB_RUN_ID", "WANDB_RUN_TAGS", "WANDB_RUN_NOTES",
            "WANDB_MODE",
        ]
        for key in env_keys:
            monkeypatch.delenv(key, raising=False)

        config = self._make_config(enable_wandb=True)
        setup_wandb_env(config)

        for key in env_keys:
            assert key not in os.environ

    def test_uses_real_train_config(self, monkeypatch):
        """Verify uses real train config."""
        from titaninfra.utils.wandb import setup_wandb_env

        for key in ["WANDB_PROJECT", "WANDB_TEAM", "WANDB_MODE"]:
            monkeypatch.delenv(key, raising=False)

        config = make_test_train_config(
            enable_wandb=True,
            wandb_project="real-project",
            wandb_mode="dryrun",
        )
        setup_wandb_env(config)

        assert os.environ["WANDB_PROJECT"] == "real-project"
        assert os.environ["WANDB_MODE"] == "dryrun"


class TestBuildMetricsConfig:
    """Legacy output directories still use the allowlisted W&B adapter."""

    def test_returns_config_with_wandb_enabled(self, monkeypatch, tmp_path):
        from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger

        from titaninfra.monitoring import adapters
        from titaninfra.utils.wandb import build_metrics_config

        settings = build_metrics_config(make_test_train_config(enable_wandb=True, log_interval=10))
        assert type(settings) is MetricsProcessor.Config
        assert settings.log_freq == 10 and not settings.disable_color_printing
        tb, wb = settings.loggers
        assert type(tb) is TensorBoardLogger.Config
        assert isinstance(wb, adapters.RunWandBConfig)
        calls = []
        monkeypatch.setattr(adapters, "RunWandBLogger", lambda config, **kwargs: calls.append(kwargs))
        wb.build(log_dir=str(tmp_path), config_dict={"password": "must-not-leak"})
        assert calls == [{"log_dir": str(tmp_path), "config_dict": wb.selected_config}]
        assert wb.selected_config["lr"] == 1e-4 and "password" not in wb.selected_config

    def test_returns_config_with_wandb_disabled(self):
        from torchtitan.observability.metrics import TensorBoardLogger

        from titaninfra.utils.wandb import build_metrics_config

        settings = build_metrics_config(make_test_train_config(enable_wandb=False, log_interval=50))
        assert settings.log_freq == 50 and not settings.disable_color_printing
        (tb,) = settings.loggers
        assert type(tb) is TensorBoardLogger.Config

    def test_log_freq_matches_config(self):
        from titaninfra.utils.wandb import build_metrics_config

        settings = build_metrics_config(make_test_train_config(log_interval=25))
        assert settings.log_freq == 25

    def test_master_disable_skips_sdk_discovery_resume_and_hparams(self, monkeypatch, tmp_path):
        from unittest.mock import Mock

        from titaninfra.engine._monitoring import DiagnosticMetrics
        from titaninfra.utils import wandb

        train = make_test_train_config(
            logging={
                "enabled": False,
                "metrics": {"enabled": True, "interval": 11},
                "diagnostics": {"resources": {"enabled": True}},
                "tensorboard": {"enabled": True},
                "wandb": {"enabled": True},
                "trackio": {"enabled": True},
            },
        )
        disabled = Mock(side_effect=AssertionError("disabled W&B initialization"))
        monkeypatch.setattr(wandb, "_load_wandb_run_id", disabled)
        monkeypatch.setattr("titaninfra.monitoring.experiment.selected_hparams", disabled)
        monkeypatch.setenv("WANDB_RUN_ID", "external")
        monkeypatch.setenv("WANDB_PROJECT", "unchanged")
        monkeypatch.setattr(wandb, "importlib", Mock(util=Mock(find_spec=disabled)))
        for rl in (False, True):
            wandb.setup_wandb_env(train, is_resume=True, resume_folders=(str(tmp_path),), rl=rl)
        settings = wandb.build_metrics_config(train)
        assert type(settings) is DiagnosticMetrics.Config
        assert settings.loggers == [] and settings.log_freq == 11
        assert os.environ["WANDB_RUN_ID"] == "external" and os.environ["WANDB_PROJECT"] == "unchanged"
        disabled.assert_not_called()

    def test_wandb_only_defers_setup_without_tensorboard(self, tmp_path):
        from titaninfra.monitoring.adapters import PendingWandB, RunWandBConfig
        from titaninfra.monitoring.lifecycle import resolve_lifecycle
        from titaninfra.utils.wandb import build_metrics_config

        train = make_test_train_config(
            dump_folder=str(tmp_path),
            logging={"tensorboard": {"enabled": False}, "wandb": {"enabled": True}},
        )
        identity = resolve_lifecycle(train, inferred_task="pretrain")
        settings = build_metrics_config(train, run_paths=identity.paths, defer_wandb=True)
        (sink,) = settings.loggers
        assert isinstance(sink, RunWandBConfig)
        pending = sink.build(log_dir=str(tmp_path), config_dict={"credentials": "private"})
        assert isinstance(pending, PendingWandB)
        assert sink.selected_config == {}
        pending.close()

    def test_probes_remain_independently_routable_without_periodic_scalars(self):
        from torchtitan.observability.metrics import TensorBoardLogger

        from titaninfra.engine._monitoring import DiagnosticMetrics
        from titaninfra.utils.wandb import build_metrics_config

        train = make_test_train_config(
            logging={
                "metrics": {"enabled": False},
                "diagnostics": {"weight_norm": {"enabled": True, "interval": 5}},
                "wandb": {"enabled": False},
            },
        )
        settings = build_metrics_config(train)
        assert type(settings) is DiagnosticMetrics.Config
        (sink,) = settings.loggers
        assert isinstance(sink, TensorBoardLogger.Config)

    def test_scalar_windows_work_with_all_sdks_disabled(self):
        from torchtitan.observability.metrics import MetricsProcessor

        from titaninfra.utils.wandb import build_metrics_config

        train = make_test_train_config(
            logging={
                "metrics": {"interval": 4},
                "tensorboard": {"enabled": False},
                "wandb": {"enabled": False},
                "trackio": {"enabled": False},
            },
        )
        settings = build_metrics_config(train)
        assert type(settings) is MetricsProcessor.Config
        assert settings.log_freq == 4 and settings.loggers == []
