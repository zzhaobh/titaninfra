import pytest

from examples.rl.kimi_fixed_math import make_kimi_fixed_math_config
from titaninfra.config import DisjointGPUConfig, EvaluationConfig, RLGeneratorConfig, RolloutTestConfig, SyncConfig


def recipe(**overrides):
    return make_kimi_fixed_math_config(
        dump_folder="/outputs/kimi",
        ckpt_subdir="checkpoints",
        max_prompt_tokens=273,
        **overrides,
    )


@pytest.mark.parametrize(
    ("prompts", "siblings", "ranks", "dispatch"),
    [(8, 8, 2, "whole"), (16, 16, 4, "serial"), (32, 16, 4, "early"), (16, 16, 4, "adaptive")],
)
def test_fixed_draw_resolution(prompts, siblings, ranks, dispatch):
    ids = tuple(str(rank) for rank in reversed(range(2 * ranks)))
    cfg = recipe(
        num_prompts_per_step=prompts,
        group_size=siblings,
        dispatch=dispatch,
        optimizer="AdamW" if ranks == 2 else "DistMuon",
        resources=DisjointGPUConfig(
            trainer_gpus=ranks,
            generator_gpus=ranks,
            device_ids=ids,
            global_rollout_pool=True,
            max_concurrent_rollouts=12,
        ),
    )
    assert isinstance(cfg.schedule, SyncConfig)
    assert cfg.environment.dataset_mode == "fixed_batch"
    assert cfg.environment.dataset_kwargs["max_samples"] == prompts
    assert cfg.evaluation.dataset_kwargs["offset"] == prompts
    assert cfg.evaluation.seed == 707
    assert cfg.rollout_test.sample_count == prompts
    assert cfg.train.global_batch_size == prompts * siblings
    assert "global_batch_size" not in cfg.train.model_fields_set
    assert cfg.resources.device_ids == ids
    assert cfg.resources.max_concurrent_rollouts == 12
    assert cfg.resources.max_concurrent_rollout_groups == ranks
    assert (cfg.model.ep, cfg.model.dp_shard, cfg.model.dp_replicate) == (2, 2, ranks // 2)
    assert cfg.train.seq_len == cfg.generator.max_model_len == 32768
    assert cfg.generator.max_tokens == cfg.rollout.max_response_tokens == 32768 - 273
    assert cfg.rollout.temperature == cfg.generator.temperature == 0.8
    assert cfg.train.optimizer.lr == 1e-6
    assert cfg.train.scheduler.min_lr_ratio == 0.1
    assert cfg.algorithm.expert_replay.record_artifacts
    assert cfg.train.logging.rl.record_rollouts
    assert not cfg.train.logging.rl.block_metrics and not cfg.train.logging.rl.logprob_ulp
    if dispatch == "whole":
        assert cfg.stream_training is None
    else:
        assert cfg.stream_training.dispatch == dispatch
        assert cfg.stream_training.groups_per_batch == 1


def test_joint_profile_binds_optimizer_layout_and_fails_closed():
    from titaninfra.config import RLConfig
    from titaninfra.rl.services.trainer import TrainerStateError, _check_training_determinism, _optimizer_bindings

    joint = recipe()
    assert joint.model.ep_backend == "deepep"
    assert joint.train.optimizer.name == "DistMuon"
    assert joint.train.optimizer.muon_lr == 5e-6
    assert joint.train.optimizer.muon_gather_mode and not joint.train.optimizer.muon_include_router
    assert joint.train.optimizer.dist_muon_compile_ns is False
    assert tuple(joint.train.freeze_params) == ("vision_encoder",)
    state = _optimizer_bindings(joint)
    assert set(state) == {"kimi_vl_dist_muon_sha256"}
    _check_training_determinism(RLConfig.model_validate_json(joint.model_dump_json()), state)
    baseline = recipe(ep_backend="standard", optimizer="AdamW")
    assert baseline.model.ep_backend == "standard" and baseline.train.optimizer.name == "AdamW"
    for other in (
        baseline,
        recipe(ep_backend="standard"),
        joint.model_copy(update={"train": {"optimizer": {"muon_lr": 3e-6}}}),
    ):
        with pytest.raises(TrainerStateError, match="kimi_vl_dist_muon_sha256"):
            _check_training_determinism(other, state)
    with pytest.raises(TrainerStateError, match="kimi_vl_dist_muon_sha256"):
        _check_training_determinism(joint, {})
    with pytest.raises(ValueError, match="eager BF16"):
        recipe(optimizer=joint.train.optimizer.model_copy(update={"dist_muon_compile_ns": True}))
    with pytest.raises(ValueError, match="Kimi-VL"):
        recipe(resources=DisjointGPUConfig(trainer_gpus=2, generator_gpus=2, global_rollout_pool=True))


@pytest.mark.parametrize("dispatch", ["early", "adaptive"])
def test_kimi_trim_and_ready_window_keep_the_logical_budget(dispatch):
    cfg = recipe(dispatch=dispatch, ready_window=5, groups_per_batch=2, packed_trim_alignment=4096)
    assert cfg.packed_trim_alignment == 4096 and cfg.stream_training.ready_window == 5
    assert cfg.train.seq_len == cfg.generator.max_model_len == 32768
    assert cfg.algorithm.expert_replay.enabled
    with pytest.raises(ValueError, match="ready_window"):
        recipe(dispatch="serial", ready_window=4)
    with pytest.raises(ValueError, match="ready_window"):
        recipe(dispatch=dispatch, ready_window=17)
    with pytest.raises(ValueError, match="packed_trim_alignment"):
        recipe(packed_trim_alignment=300)


@pytest.mark.parametrize("dispatch", ["whole", "early"])
def test_async_trim_keeps_group_budget_and_rejects_batch_fifo(dispatch):
    from titaninfra.config import AsyncConfig

    fixed = recipe(dispatch=dispatch, packed_trim_alignment=8192)
    grouped = fixed.model_copy(update={
        "environment": {"dataset_mode": "stream"},
        "schedule": AsyncConfig(group_mode=True, stale_policy="drop", max_policy_age=1),
        "algorithm": {"off_policy_correction": "ppo_clip"},
        "rollout_test": None,
        "evaluation": None,
    })
    assert grouped.packed_trim_alignment == 8192
    assert grouped.rollout.max_response_tokens == fixed.rollout.max_response_tokens
    assert grouped.train.global_batch_size == fixed.train.global_batch_size
    with pytest.raises(ValueError, match="packed_trim_alignment"):
        grouped.model_copy(update={"schedule": AsyncConfig(group_mode=False, stale_policy="drop")})


def test_minimal_generator_override_keeps_kimi_defaults():
    cfg = recipe(generator=RLGeneratorConfig(base_url="http://127.0.0.1:18100", max_num_batched_tokens=2048))
    assert cfg.generator.base_url == "http://127.0.0.1:18100"
    assert cfg.generator.max_num_batched_tokens == 2048
    assert cfg.generator.expected_weight_version == "default"
    assert cfg.generator.enable_prefix_caching and cfg.generator.stop_token_ids
    assert cfg.generator.request_timeout_seconds is None
    assert cfg.resources.max_concurrent_rollouts == 64
    assert cfg.weights.full_checksum_mode == "pinned"


def test_graph_profile_only_changes_generator_execution():
    from titaninfra.rl.runtime.monarch import _default_generator_server_spec, _generator_configs

    base = recipe()
    settings = {"enforce_eager": False}
    cfg = recipe(generator=settings)
    assert settings == {"enforce_eager": False}
    assert cfg == base.model_copy(update={"generator": settings})
    workers = _generator_configs(cfg)
    for replica, worker in enumerate(workers):
        command, _, _ = _default_generator_server_spec(cfg, "model", replica)
        assert not worker.enforce_eager and "--enforce-eager" not in command
        assert "--enable-return-routed-experts" in command
        assert "--no-async-scheduling" in command
        assert command[command.index("--logprobs-mode") + 1] == "processed_logprobs"
        assert worker.max_tokens == base.rollout.max_response_tokens
    assert len({worker.base_url for worker in workers}) == cfg.resources.generator_gpus


def test_generator_profile_validates_partial_overrides():
    url = "http://127.0.0.1:18411"
    cfg = recipe(generator={"enforce_eager": False}, base_url=url)
    assert cfg.generator.base_url == url
    with pytest.raises(ValueError, match="generator.base_url"):
        recipe(generator={"base_url": "http://127.0.0.1:18412"}, base_url=url)
    with pytest.raises(ValueError, match="generator.temperature"):
        recipe(generator={"temperature": 0.3})
    for invalid in ({"enforce_eager": "false"}, {"enforce_eagr": False}, ["enforce_eager"]):
        with pytest.raises(ValueError, match="generator|enforce_eag"):
            recipe(generator=invalid)


def test_custom_frozen_dataset_retains_caller_arguments():
    cfg = recipe(
        dataset="trusted_math:samples",
        dataset_kwargs={"digest": "train", "size": 16},
        evaluation=EvaluationConfig(
            dataset="trusted_math:samples",
            dataset_kwargs={"digest": "heldout", "size": 24},
            sample_count=24,
            seed=999,
        ),
    )
    assert cfg.environment.dataset == "trusted_math:samples"
    assert cfg.environment.dataset_kwargs == {"digest": "train", "size": 16}
    assert cfg.evaluation.sample_count == 24 and cfg.evaluation.seed == 999


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"dispatch": "whole", "groups_per_batch": 2}, "groups_per_batch"),
        ({"dispatch": "early", "groups_per_batch": 17}, "groups_per_batch"),
        ({"dispatch": "autotune"}, "dispatch"),
        ({"window": 273}, "room for a response"),
        ({"rollout_test": RolloutTestConfig(sample_count=32)}, "rollout_test.sample_count"),
        (
            {"generator": RLGeneratorConfig(base_url="http://127.0.0.1:18091", max_model_len=8192)},
            "generator.max_model_len",
        ),
    ],
)
def test_fixed_draw_rejects_conflicting_settings(override, message):
    with pytest.raises(ValueError, match=message):
        recipe(**override)
