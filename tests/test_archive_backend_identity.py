"""Backend identity across independent projects, tasks and restarted attempts."""

import json
import os
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from titaninfra.config import LoggingConfig
from titaninfra.monitoring.experiment import TrackioProjection
from titaninfra.monitoring.run import resolve_run_paths
from titaninfra.utils import wandb


@pytest.fixture
def isolated_env(monkeypatch):
    monkeypatch.setattr(wandb, "_metadata_overrides", {})
    for key in ("RUN_ID", "RESUME", "PROJECT", "TEAM", "RUN_NAME", "RUN_TAGS", "RUN_NOTES", "MODE"):
        monkeypatch.setenv("WANDB_" + key, "")
        monkeypatch.delenv("WANDB_" + key)


@pytest.mark.parametrize("project", [None, "lab"])
def test_archive_after_resume_does_not_inherit_run_identity_or_notes(project, isolated_env, monkeypatch):
    monkeypatch.setenv("WANDB_TEAM", "shell-team")
    monkeypatch.setenv("WANDB_API_KEY", "external-value")
    old = make_test_train_config(
        logging={"project": "prior", "wandb": {}},
        wandb_run_id="previous-sdk-id",
        wandb_run_name="previous-name",
        wandb_entity="previous-team",
        wandb_notes="previous-experiment-only",
        wandb_tags="prior",
    )
    wandb.setup_wandb_env(old)
    assert os.environ["WANDB_RUN_NOTES"] == old.wandb_notes
    assert os.environ["WANDB_RUN_ID"] == old.wandb_run_id
    monkeypatch.setenv("WANDB_RUN_TAGS", "user-override")
    fresh = make_test_train_config(logging={"project": project, "wandb": {}})
    wandb.setup_wandb_env(fresh)
    assert os.environ["WANDB_PROJECT"] == (project or "titaninfra")
    for key in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_RUN_NAME", "WANDB_RUN_NOTES"):
        assert key not in os.environ
    assert os.environ["WANDB_TEAM"] == "shell-team"
    assert os.environ["WANDB_RUN_TAGS"] == "user-override"
    assert os.environ["WANDB_API_KEY"] == "external-value"


def test_archive_resume_prefers_own_latest_attempt_to_shared_state(tmp_path, isolated_env):
    folders = []
    for name, sdk_id in (
        ("shared", "stale"),
        ("checkpoints", "source"),
        ("attempt-0002", "newest"),
        ("attempt-0001", "older"),
    ):
        root = tmp_path / name
        root.mkdir()
        (root / wandb.WANDB_STATE_FILE).write_text(json.dumps({"run_id": sdk_id}))
        folders.append(str(root))
    dump, *history = folders
    for options, expected in (
        ({"logging": {"wandb": {}}}, "newest"),
        ({"logging": {"wandb": {}}, "wandb_run_id": "explicit"}, "explicit"),
        ({"enable_wandb": True}, "stale"),
    ):
        cfg = make_test_train_config(**options)
        wandb.setup_wandb_env(cfg, dump_folder=dump, is_resume=True, resume_folders=tuple(history))
        assert os.environ["WANDB_RUN_ID"] == expected
    cfg = make_test_train_config(logging={"wandb": {}})
    # An existing logging attempt alone cannot turn a model-only seed into a resume.
    wandb.setup_wandb_env(cfg, dump_folder=dump, is_resume=False, resume_folders=tuple(history))
    assert "WANDB_RUN_ID" not in os.environ
    wandb.setup_wandb_env(cfg, dump_folder=dump, is_resume=True, resume_folders=(dump,))
    assert "WANDB_RUN_ID" not in os.environ


def test_trackio_distinguishes_same_run_across_tasks_and_attempts(tmp_path):
    logging = LoggingConfig(log_root=str(tmp_path), trackio={})
    actual = []
    for task, attempt in (("rl", 1), ("sft", 1), ("rl", 2)):
        paths = resolve_run_paths(logging, dump_folder=tmp_path, inferred_task=task, run_id="same", attempt=attempt)
        identity = SimpleNamespace(task=task, run_id="same", attempt=attempt)
        output = SimpleNamespace(paths=paths, identity=identity, state={})
        projection = TrackioProjection(output, {}, rl=task == "rl")
        try:
            # Inspect the actual writer handoff without starting an SDK or a dashboard.
            project, name, _ = json.loads(projection._queue._sink._header)
            actual.append((project, name))
        finally:
            projection.close()
    assert actual == [
        ("titaninfra", "same-rl-attempt-0001"),
        ("titaninfra", "same-sft-attempt-0001"),
        ("titaninfra", "same-rl-attempt-0002"),
    ]


def test_archive_restore_requires_training_state():
    from titaninfra.engine.pretrain import _resume_metrics

    train = make_test_train_config(logging={"project": "archive"})
    setup = SimpleNamespace(initial_load_path=None, initial_load_in_hf=False)
    recovered = SimpleNamespace(info={"step": 3}, folder=True, model_only=False)
    assert _resume_metrics(train, setup, selection=recovered)
    assert not _resume_metrics(train, setup, selection=SimpleNamespace(info=None, model_only=True))
    assert not _resume_metrics(train, setup)
    setup.initial_load_path = "step-3"
    assert _resume_metrics(train, setup)
    assert not _resume_metrics(train.model_copy(update={"initial_load_model_only": True}), setup)
    setup.initial_load_in_hf = True
    assert not _resume_metrics(train, setup)


@pytest.mark.parametrize("component", ["optimizer", "train_state"])
def test_archive_does_not_resume_metrics_on_partial_restore(component):
    from titaninfra.engine.pretrain import _resume_metrics

    train = make_test_train_config(data_loading="full_preload", logging={"project": "archive"})
    setup = SimpleNamespace(initial_load_path="step-3", initial_load_in_hf=False)
    assert _resume_metrics(train, setup)
    partial = train.model_copy(update={"exclude_from_loading": [component]})
    assert not _resume_metrics(partial, setup)


def test_grain_rejects_partial_restore_before_archive_setup():
    options = {"data_loading": "streaming", "logging": {"project": "archive"}}
    train = make_test_train_config(**options)
    with pytest.raises(ValidationError, match="Grain requires full checkpoint state"):
        make_test_train_config(**options, exclude_from_loading=["optimizer"])
    with pytest.raises(ValidationError, match="Grain requires full checkpoint state"):
        train.model_copy(update={"exclude_from_loading": ["optimizer"]})
    assert train.exclude_from_loading == []
