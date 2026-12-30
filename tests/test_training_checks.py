"""Public training checks share one implementation and one choice of W&B run."""

import json
from types import SimpleNamespace

import pytest

import titaninfra.eval as evaluation
from titaninfra.diagnostics import training_checks as checks
from titaninfra.eval import pretrain_checks
from titaninfra.tools import training_checks as tools


def test_training_checks_are_static_reexports():
    for name in evaluation.__all__:
        if name.startswith("check_") or name in ("make_batch_validator", "validate_sft_batch"):
            for surface in evaluation, pretrain_checks, tools:
                assert getattr(surface, name) is getattr(checks, name)


def test_export_inspection_requires_an_explicit_request(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    incomplete = tmp_path / "step-10"
    incomplete.mkdir()
    (incomplete / "__0_0.distcp").touch()
    export = tmp_path / "exports/step-9"
    export.mkdir(parents=True)
    (export / ".metadata").touch()
    (export / "weights.safetensors").touch()

    with pytest.raises(AssertionError, match="shard"):
        checks.check_checkpoint_dir(str(tmp_path), expect_dataloader_state=False)
    checks.check_checkpoint_dir(str(tmp_path), expect_dataloader_state=False, include_exports=True)


def test_resume_requires_advancing_steps_in_the_same_stage():
    first = SimpleNamespace(stage="sft", steps=9)
    checks.check_checkpoint_resume_continuity(first, SimpleNamespace(stage="sft", steps=10))
    with pytest.raises(AssertionError, match="steps"):
        checks.check_checkpoint_resume_continuity(first, first)
    with pytest.raises(AssertionError, match="stage"):
        checks.check_checkpoint_resume_continuity(first, SimpleNamespace(stage="cpt", steps=10))


def _summary(root, run, tokens=None):
    path = root / "wandb" / run / "files" / "wandb-summary.json"
    path.parent.mkdir(parents=True)
    if tokens is None:
        path.write_text("{}")
        return
    metrics = {
        "data/total_tokens_seen": tokens,
        "data/chat/tokens": tokens,
        "moe/dead_expert_ratio": 0.125,
        "moe/expert_load_cv": 0.25,
        "loss_metrics/global_avg_loss": 2.1,
        "validation_metrics/loss": 2.3,
    }
    path.write_text(json.dumps(metrics))


def test_resume_and_stream_checks_use_the_same_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    first, second = tmp_path / "start", tmp_path / "resume"
    _summary(first, "offline-run-001", 10)
    _summary(second, "offline-run-003")
    _summary(second, "run-001")
    _summary(second, "run-002", 20)

    checks.check_resume_tokens_continuity(str(first), str(second))
    checks.check_per_stream_metrics(str(second), ["chat"])
    checks.check_moe_health_metrics(str(second))
    checks.check_sft_data_health(str(second))
    checks.check_eval_metrics(str(second))
    with pytest.raises(AssertionError, match="data/missing/tokens"):
        checks.check_per_stream_metrics(str(second), ["chat", "missing"])
    with pytest.raises(AssertionError, match="Resume"):
        checks.check_resume_tokens_continuity(str(second), str(first))

    monkeypatch.setenv("RANK", "1")
    checks.check_per_stream_metrics(str(second), ["missing"])
    checks.check_resume_tokens_continuity(str(second), str(first))
