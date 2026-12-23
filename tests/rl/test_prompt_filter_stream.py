"""Run the public trainer through fresh, rejected and restored prompt selections."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.rl.test_rl_trainer import (
    _HF_CKPT_PATH,
    _committed,
    _FakeRuntime,
    _make_config,
    _only_run_dir,
    _resources,
    _run_trainer,
)
from titaninfra.rl import PromptFilterConfig, RLTrainer
from titaninfra.rl.prompt_filter_state import screening_config
from titaninfra.rl.scheduling.controller import SyncController


def _profile(monkeypatch, positions=(0, 2, 4, 5, 6, 7)):
    def choose(config, runtime, candidates):
        selected = tuple(candidates[i] for i in positions)
        return selected, {
            "candidate_ids": [sample.sample_id for sample in candidates],
            "selected_ids": [sample.sample_id for sample in selected],
            "status": "ok" if selected else "no_signal",
            "global": {"raw_generated_tokens": 80},
        }

    profile = Mock(side_effect=choose)
    monkeypatch.setattr("titaninfra.rl.prompt_filter_state.screen_prompts", profile)
    monkeypatch.setattr("titaninfra.rl.prompt_filter_state.build_screening_runtime", Mock())
    return profile


def _options(**overrides):
    return PromptFilterConfig(enabled=True, sample_count=8, **overrides)


def _fresh(tmp_path, **options):
    config = _make_config(tmp_path, prompt_filter=_options(**options))
    runtime = _FakeRuntime([_committed(1), _committed(2)])
    runtime.bind_prompt_filter = Mock()
    result, _ = _run_trainer(config, runtime)
    runtime.bind_prompt_filter.assert_called_once()
    bound = runtime.bind_prompt_filter.call_args.args[0]
    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest["prompt_filter"]["binding"] == bound
    assert [step["sample_ids"] for step in manifest["step_results"]] == [
        bound["selected_ids"][:2],
        bound["selected_ids"][2:4],
    ]
    assert len(manifest["prompt_filter"]["candidate_ids"]) == 8
    assert len(bound["selected_ids"]) == 6
    assert manifest["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    return bound


def _initial(binding, cursor=2):
    return {
        "policy_version": 1,
        "data_cursor": cursor,
        "step_serial": cursor // 2,
        "totals": {"accepted": 4, "excluded": (cursor - 2) * 2, "pending": 0},
        "prompt_filter": binding,
    }


def _resume(config):
    (Path(config.train.dump_folder) / config.train.ckpt_subdir / "step-1").mkdir(parents=True)
    return config


@pytest.mark.parametrize("cursor", [2, 4])
def test_selected_cursor_restores_without_another_rollout_test(tmp_path, monkeypatch, cursor):
    profile = _profile(monkeypatch)
    binding = _fresh(tmp_path / "first")
    runtime = _FakeRuntime([_committed(2)], initial_state=_initial(binding, cursor))
    config = _make_config(tmp_path / "second", prompt_filter=_options())
    result, _ = _run_trainer(_resume(config), runtime)
    assert result.steps == 1 and result.final_policy_version == 2
    assert profile.call_count == 1
    assert [row.sample_id for row in runtime.received_sample_batches[0]] == binding["selected_ids"][cursor : cursor + 2]
    assert json.loads(Path(result.manifest_path).read_text())["prompt_filter"]["status"] == "restored"


def test_streaming_window_is_bound_across_restore_without_rescreening(tmp_path, monkeypatch):
    profile = _profile(monkeypatch)
    options = dict(prompts_per_batch=4, streaming=True, streaming_window_batches=2)
    binding = _fresh(tmp_path / "first", **options)
    changed = _options(prompts_per_batch=4, streaming=True)
    runtime = _FakeRuntime([], initial_state=_initial(binding))
    with pytest.raises(ValueError, match="prompt_filter configuration or source changed"):
        _run_trainer(_resume(_make_config(tmp_path / "bad", prompt_filter=changed)), runtime)
    assert not runtime.received_sample_batches
    resumed = _FakeRuntime([_committed(2)], initial_state=_initial(binding))
    config = _resume(_make_config(tmp_path / "resume", prompt_filter=_options(**options)))
    result, _ = _run_trainer(config, resumed)
    assert result.final_policy_version == 2
    assert [sample.sample_id for sample in resumed.received_sample_batches[0]] == binding["selected_ids"][2:4]
    assert profile.call_count == 1


@pytest.mark.parametrize("change", ["source", "order", "threshold", "disabled", "absent", "cursor"])
def test_filter_drift_never_reaches_training_or_rescreening(tmp_path, monkeypatch, change):
    profile = _profile(monkeypatch)
    binding = _fresh(tmp_path / "first")
    state = _initial(binding)
    settings = _options()
    if change == "source":
        binding["candidates_sha256"] = "b" * 64
    elif change == "order":
        binding["selected_ids"].reverse()
    elif change == "threshold":
        settings = _options(min_pass_rate=0.2)
    elif change == "disabled":
        settings = None
    elif change == "absent":
        del state["prompt_filter"]
    elif change == "cursor":
        state["data_cursor"] += 1
    runtime = _FakeRuntime([], initial_state=state)
    with pytest.raises(ValueError, match="prompt_filter"):
        _run_trainer(_resume(_make_config(tmp_path / "resume", prompt_filter=settings)), runtime)
    assert profile.call_count == 1
    assert not runtime.received_sample_batches


@pytest.mark.parametrize("positions", [(), (0, 2, 4)])
def test_insufficient_selection_keeps_distribution_without_a_step(tmp_path, monkeypatch, positions):
    _profile(monkeypatch, positions)
    factory = Mock()
    with pytest.raises(RuntimeError, match="selected prompts left"):
        RLTrainer(_make_config(tmp_path, prompt_filter=_options()), runtime_factory=factory).run()
    factory.assert_not_called()
    manifest = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["prompt_filter"]["status"] == "insufficient"
    assert len(manifest["prompt_filter"]["selected_ids"]) == len(positions)
    assert manifest["step_results"] == []
    assert manifest["prompt_filter"]["execution"]["released_before_training"] is True


def test_filter_owns_disjoint_gpu_union_and_shuts_down_before_training(tmp_path, monkeypatch):
    profile = _profile(monkeypatch)
    config = _make_config(
        tmp_path,
        resources=_resources(device_ids=("4", "1", "0", "7")),
        prompt_filter=_options(
            prompts_per_batch=8,
            resources={"gpu_memory_utilization": 0.8, "max_num_seqs": 12, "max_num_batched_tokens": 2048},
        ),
    )
    serving = Mock()
    train = _FakeRuntime([_committed(1), _committed(2)])
    train.bind_prompt_filter = Mock()
    calls = []
    serving.close.side_effect = lambda: calls.append("released")
    build = Mock(return_value=serving)
    monkeypatch.setattr("titaninfra.rl.prompt_filter_state.build_screening_runtime", build)

    def create_trainer(recipe, path):
        assert recipe.resources == config.resources and recipe.generator == config.generator
        assert (Path(_only_run_dir(tmp_path)) / "prompt_filter.json").is_file()
        assert path == _HF_CKPT_PATH and calls == ["released"]
        calls.append("training")
        return train

    result = RLTrainer(config, _HF_CKPT_PATH, runtime_factory=create_trainer).run()
    assert calls == ["released", "training"]
    assert build.call_args.kwargs["screening_root"] == Path(result.manifest_path).parent
    assert profile.call_args.args[1] is serving
    projected = profile.call_args.args[0]
    assert projected.resources.device_ids == ("4", "1", "0")
    assert projected.resources.generator_gpus == 3
    assert projected.resources.max_concurrent_rollouts == 36
    assert projected.resources.max_concurrent_rollout_groups == 8
    assert projected.resources.global_rollout_pool and not projected.resources.colocate_generators
    assert projected.generator.gpu_memory_utilization == 0.8
    assert projected.generator.max_num_seqs == 12
    assert projected.generator.max_num_batched_tokens == 2048
    assert not projected.generator.enable_sleep_mode and projected.mtp is None
    receipt = json.loads(Path(result.manifest_path).read_text())["prompt_filter"]
    execution = receipt["execution"]
    assert execution["trainer_gpus"] == 0 and execution["training_initialized"] is False
    assert execution["released_at_ns"] <= receipt["training_initializing_at_ns"]
    assert execution["wall_tokens_per_gpu_second"] <= execution["tokens_per_gpu_second"]
    assert execution["selected_prompts_per_second"] > 0


def test_colocated_cards_count_once_and_defaults_do_not_leak_into_training(tmp_path):
    base = _make_config(tmp_path, prompt_filter=_options())
    shared = _resources(trainer_gpus=8, generator_gpus=8, colocate_generators=True)
    projected = screening_config(base.model_copy(update={"resources": shared}))
    assert projected.resources.device_ids == tuple(str(index) for index in range(8))
    assert projected.resources.generator_gpus == 8
    assert projected.resources.max_concurrent_rollouts == 128
    assert base.resources.max_concurrent_rollouts == 8


@pytest.mark.parametrize("failure", ["start", "score", "release", "both"])
def test_broken_screening_never_starts_training(tmp_path, monkeypatch, failure):
    profile = _profile(monkeypatch)
    factory = Mock()
    start = Mock()
    if failure == "start":
        start.side_effect = RuntimeError("startup failed")
    if failure in ("score", "both"):
        profile.side_effect = RuntimeError("reward failed")
    if failure in ("release", "both"):
        start.return_value.close.side_effect = RuntimeError("release failed")
    monkeypatch.setattr("titaninfra.rl.prompt_filter_state.build_screening_runtime", start)
    with pytest.raises(RuntimeError, match={"start": "startup", "release": "release"}.get(failure, "reward")):
        RLTrainer(_make_config(tmp_path, prompt_filter=_options()), runtime_factory=factory).run()
    factory.assert_not_called()
    assert start.return_value.close.call_count == int(failure != "start")
    receipt = json.loads((_only_run_dir(tmp_path) / "manifest.json").read_text())["prompt_filter"]
    assert receipt["status"] == "failed"
    assert receipt["execution"]["released_before_training"] is (failure == "score")
    assert "training_initializing_at_ns" not in receipt


def test_controller_pins_selection_before_first_empty_barrier(tmp_path):
    trainer = SimpleNamespace(save_checkpoint=AsyncMock())
    controller = SyncController(None, trainer, None, _make_config(tmp_path).algorithm)
    binding = {"selected_ids": ["first", "second"]}
    controller.bind_prompt_filter(binding)
    binding["selected_ids"].reverse()
    with pytest.raises(RuntimeError, match="cannot replace"):
        controller.bind_prompt_filter(binding)
    asyncio.run(
        controller._save_barrier(
            version=0, data_cursor=2, totals={"accepted": 0, "excluded": 4, "pending": 0}, optimizer_updated=False
        )
    )
    assert trainer.save_checkpoint.await_args.args[0]["prompt_filter"]["selected_ids"] == ["first", "second"]
