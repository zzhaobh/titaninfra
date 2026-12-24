"""Unit checks for the W&B summary contract independent of SDK storage."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from titaninfra.monitoring.adapters import RunWandBLogger
from titaninfra.rl.metrics_export import RLWandBLogger


@pytest.fixture
def sdk(monkeypatch):
    run = SimpleNamespace(resumed=False, summary={})
    wandb = SimpleNamespace(run=run, init=Mock(return_value=run), log=Mock(), define_metric=Mock(), finish=Mock())
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setattr("titaninfra.monitoring.wandb_summary.monotonic", Mock(side_effect=(100.0, 108.25)))
    return wandb


def test_ordinary_summary_preserves_tagged_sparse_metrics_and_history(sdk, tmp_path):
    logger = RunWandBLogger(None, log_dir=str(tmp_path), tag="sft")
    logger.log({"validation_metrics/loss": 0.5, "lr/adamw": 0.001}, 1)
    logger.log({"validation_metrics/loss": 0.25}, 2)
    logger.log({"validation_metrics/loss": 0.25}, 3)
    logger.log({"validation_metrics/loss": 0.75}, 4)
    logger.log_system({"resources/memory": 64}, 120.5)
    assert sdk.run.summary == {}
    logger.close()
    logger.close()
    sdk.finish.assert_called_once_with()
    assert sdk.log.call_args_list == [
        call({"sft/validation_metrics/loss": 0.5, "sft/train/lr/adamw": 0.001, "trainer/step": 1}),
        call({"sft/validation_metrics/loss": 0.25, "trainer/step": 2}),
        call({"sft/validation_metrics/loss": 0.25, "trainer/step": 3}),
        call({"sft/validation_metrics/loss": 0.75, "trainer/step": 4}),
        call({"sft/resources/memory": 64, "system/sample_time": 120.5}),
    ]
    assert sdk.run.summary == {
        "final/trainer/step": 4,
        "final/sft/train/lr/adamw": 0.001,
        "final/sft/validation_metrics/loss": 0.75,
        "final/system/sample_time": 120.5,
        "final/sft/resources/memory": 64,
        "best/sft/validation_metrics/loss": 0.25,
        "best/sft/validation_metrics/loss_step": 2,
        "elapsed_seconds": 8.25,
    }


def test_rl_summary_keeps_eval_serial_and_commit_axes_independent(sdk, tmp_path):
    logger = RLWandBLogger(None, log_dir=str(tmp_path))
    logger.log({"eval/mean_reward": -1.0}, 0)
    logger.log({"train/loss": 1.0, "train/grad_norm": 0.0}, 1)
    logger.log({"eval/mean_reward": 0.0}, 1)
    logger.log({"eval/mean_reward": -0.5, "eval/num_samples": 2}, 2)
    logger.log({"reward/mean": 5.0}, 6)
    logger.log({"admission/accepted": 0}, 7)
    logger.close()
    assert sdk.log.call_count == 6
    sdk.log.assert_called_with({"admission/accepted": 0, "rl/step_serial": 7})
    assert sdk.run.summary == {
        "final/trainer/step": 1,
        "final/train/loss": 1.0,
        "final/train/grad_norm": 0.0,
        "final/eval/policy_version": 2,
        "final/eval/mean_reward": -0.5,
        "final/eval/num_samples": 2,
        "final/rl/step_serial": 7,
        "final/reward/mean": 5.0,
        "final/admission/accepted": 0,
        "best/eval/mean_reward": 0.0,
        "best/eval/mean_reward_step": 1,
        "elapsed_seconds": 8.25,
    }


@pytest.mark.parametrize(("new_reward", "best", "step"), [(0.5, 0.5, 0), (0.25, 0.5, 0), (1.0, 1.0, 8)])
def test_online_resume_compares_restored_best_and_restarts_elapsed(sdk, tmp_path, new_reward, best, step):
    sdk.run.resumed = True
    sdk.run.summary = {"best/eval/mean_reward": 0.5, "best/eval/mean_reward_step": 0, "elapsed_seconds": 180.0}
    logger = RLWandBLogger(None, log_dir=str(tmp_path))
    logger.log({"eval/mean_reward": new_reward}, 8)
    logger.close()
    sdk.log.assert_called_once_with({"eval/mean_reward": new_reward, "eval/policy_version": 8})
    assert sdk.run.summary["final/eval/mean_reward"] == new_reward
    assert sdk.run.summary["best/eval/mean_reward"] == best
    assert sdk.run.summary["best/eval/mean_reward_step"] == step
    assert sdk.run.summary["elapsed_seconds"] == 8.25


def test_failed_write_leaves_no_results(sdk, tmp_path):
    logger = RunWandBLogger(None, log_dir=str(tmp_path))
    sdk.log.side_effect = RuntimeError("write failed")
    with pytest.raises(RuntimeError, match="write failed"):
        logger.log({"validation_metrics/loss": 1.0}, 0)
    logger.close()
    assert sdk.run.summary == {"elapsed_seconds": 8.25}


def test_invalid_observations_do_not_replace_last_finite_result(sdk, tmp_path):
    logger = RunWandBLogger(None, log_dir=str(tmp_path))
    logger.log({"loss": 0.5}, 0)
    logger.log({"loss": float("nan"), "validation_metrics/loss": float("inf"), "note": "omitted"}, 1)
    logger.close()
    assert sdk.run.summary == {"elapsed_seconds": 8.25, "final/loss": 0.5, "final/trainer/step": 1}


def test_late_close_does_not_modify_the_next_run(sdk, tmp_path):
    logger = RunWandBLogger(None, log_dir=str(tmp_path))
    logger.log({"loss": 0.5}, 1)
    sdk.run = SimpleNamespace(summary={})
    logger.close()
    assert sdk.run.summary == {}
    sdk.finish.assert_not_called()


def test_sdk_finish_runs_even_if_summary_write_fails(sdk, tmp_path):
    logger = RunWandBLogger(None, log_dir=str(tmp_path))
    sdk.run.summary = Mock()
    sdk.run.summary.update.side_effect = RuntimeError("summary failed")
    with pytest.raises(RuntimeError, match="summary failed"):
        logger.close()
    logger.close()
    sdk.finish.assert_called_once_with()
