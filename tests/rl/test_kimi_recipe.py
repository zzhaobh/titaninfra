"""RED tests for the real P2 Kimi math recipe (plan P2, design §4.1).

``examples/rl/kimi_math.py::make_kimi_math_config`` is the first real recipe:
upstream ``kimi_k2_7/Kimi-VL-A3B`` (the case57 model configuration: bf16
compute + fp32 master/state, EP=2 over FSDP, flex/block_causal, selective
activation checkpointing, no compile) trained with GRPO on the pinned-revision
GSM8K train split through the trusted examples math functions. These tests pin
the full public surface of the returned :class:`RLConfig`:

- it reuses the existing ``ModelConfig`` / ``TrainConfig`` types by identity
  (no RL-specific copies) and every algorithm/numeric field is explicit
  (AdamW numerics, lr=1e-6, local batch 1, global batch 2, seq_len 2048,
  2 optimizer updates, no warmup, vision tower + projector frozen by their
  real FQN patterns);
- the environment points at the trusted ``GSM8KDatasetConfig`` import path
  with the fixed ``dataset_kwargs`` (train split, seed 0, 4 samples, 4096
  prompt chars) that must instantiate the real GSM8K config (offline — no
  network, no ``build()``);
- controlled sampling (temperature=0.5, top_p=1, top_k=0) with a 1024-token
  response budget that the generator mirrors, initial policy_version=0 with
  ``expected_weight_version='default'``, nccl/bfloat16 weight transfer, and
  explicit ``strict_native`` stability thresholds;
- Monarch topology of 2 trainer GPUs + 1 generator GPU + 1 rollout worker on
  the explicit device ids ``("1", "2", "3")`` (order preserved);
- the whole recipe JSON-serializes (the facade hashes a sorted-keys dump);
- the optional ``smoke_sample_id`` live-smoke switch: the default recipe is
  byte-identical in model/train/algorithm/sampling fields and swaps only the
  environment to the trusted ``examples.rl.kimi_math:smoke_dataset`` factory
  with serialized kwargs, while ``smoke_dataset`` itself resolves one real
  pinned-revision GSM8K train sample (source-order scan, train split only) and
  repeats it in order — unknown ids fail loud.

All checks are offline: no GPU, no network, no vLLM. The dataset path is only
import-resolved and config-instantiated, never built; ``smoke_dataset`` is
exercised through a monkeypatched row loader with offline rows.
"""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from examples.rl import kimi_math as kimi_math_module
from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.config import GSM8KDatasetConfig, ModelConfig, RLConfig, TrainConfig
from titaninfra.rl.datasets import gsm8k
from titaninfra.rl.types import Sample

_GSM8K_DATASET_PATH = "titaninfra.config:GSM8KDatasetConfig"
_SMOKE_DATASET_PATH = "examples.rl.kimi_math:smoke_dataset"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"
_DEFAULT_BASE_URL = "http://127.0.0.1:18091"
_DUMP_FOLDER = "./test_outputs/rl_kimi_math"
_CKPT_SUBDIR = "test_checkpoints/rl_kimi_math"
_SMOKE_SAMPLE_ID = "gsm8k-cf1b0625c043"


def _config(**overrides) -> RLConfig:
    kwargs = {"dump_folder": _DUMP_FOLDER, "ckpt_subdir": _CKPT_SUBDIR}
    kwargs.update(overrides)
    return make_kimi_math_config(**kwargs)


@pytest.mark.parametrize("enabled", [True, False])
def test_math_replays_routes_by_default_and_respects_explicit_opt_out(enabled):
    assert _config().algorithm.expert_replay.enabled
    assert _config().generator.enable_prefix_caching
    config = _config(expert_replay=enabled)
    assert config.algorithm.expert_replay.enabled is enabled
    assert config.generator.enable_prefix_caching is enabled


def test_unverified_kimi_recipes_explicitly_disable_route_replay():
    from examples.rl.kimi_dr_grpo import build_config as dr_grpo
    from examples.rl.kimi_long_horizon_agent import make_kimi_long_horizon_agent_config
    from examples.rl.kimi_vlm_grpo import with_image_qa

    for config in (
        with_image_qa(_config()),
        dr_grpo(),
        make_kimi_long_horizon_agent_config(dump_folder=_DUMP_FOLDER, ckpt_subdir=_CKPT_SUBDIR),
    ):
        assert not config.algorithm.expert_replay.enabled


def test_recipe_returns_frozen_rl_config_with_shared_config_types():
    config = _config()

    assert isinstance(config, RLConfig)
    assert type(config.model) is ModelConfig
    assert isinstance(config.train, TrainConfig)
    assert config.train.receives_rollouts and not config.train.uses_grain
    assert "data_loading" not in config.model_dump()["train"]


def test_recipe_uses_case57_kimi_vl_a3b_model_settings():
    model = _config().model

    assert model.name == "kimi_k2_7/Kimi-VL-A3B"
    # bf16 compute + fp32 master weights (case57 mixed-precision axis).
    assert model.dtype == "bf16"
    assert model.param_dtype == "fp32"
    # EP=2 over FSDP; TP=PP=CP=1; dp_shard=-1 selects full sharding.
    assert model.ep == 2
    assert model.tp == 1
    assert model.pp == 1
    assert model.cp == 1
    assert model.dp_shard == -1
    # flex attention with block-causal masks, selective AC, no compile.
    assert model.attn_backend == "flex"
    assert model.attn_mask_type == "block_causal"
    assert model.ac_mode == "selective"
    assert model.compile is False


def test_recipe_train_fields_are_all_explicit():
    train = _config().train

    assert train.optimizer.name == "AdamW"
    assert train.optimizer.lr == 1e-6
    assert train.local_batch_size == 1
    assert train.global_batch_size == 2
    assert train.seq_len == 8192
    assert train.steps == 2
    assert train.scheduler.warmup_steps == 0
    # AdamW numerics are pinned, not inherited.
    assert train.optimizer.beta1 == 0.9
    assert train.optimizer.beta2 == 0.95
    assert train.optimizer.eps == 1e-8
    assert train.optimizer.weight_decay == 0.1
    assert train.optimizer.state_dtype == "fp32"
    assert train.scheduler.min_lr_ratio == 0.1
    assert train.scheduler.name == "cosine"
    assert train.max_grad_norm == 1.0
    assert train.dump_folder == _DUMP_FOLDER
    assert train.ckpt_subdir == _CKPT_SUBDIR
    assert train.ckpt_interval == 1


def test_recipe_freezes_vision_tower_and_projector_by_real_fqn():
    train = _config().train

    assert train.freeze_params is not None
    assert "vision_tower" in train.freeze_params
    assert "vision_encoder" in train.freeze_params
    assert "projector" in train.freeze_params


def test_recipe_grpo_is_group_two_single_prompt_token_mean():
    algorithm = _config().algorithm

    assert algorithm.group_size == 2
    assert algorithm.num_prompts_per_step == 1
    assert algorithm.clip_epsilon == 0.2
    assert algorithm.kl_coef == 0.0
    assert algorithm.loss_reduction == "token_mean"
    assert algorithm.normalize_advantage is True


def test_recipe_environment_uses_trusted_gsm8k_config_and_math_functions():
    environment = _config().environment

    assert environment.dataset == _GSM8K_DATASET_PATH
    assert environment.rollout_fn == _ROLLOUT_FN_PATH
    assert environment.max_turns == 1
    assert environment.timeout_seconds is None


def test_recipe_dataset_kwargs_pin_train_split_seed_sample_and_char_budget():
    environment = _config().environment

    # Fixed dataset_kwargs: train split, seed 0, 4 samples, 4096 prompt chars.
    assert environment.dataset_kwargs == {
        "split": "train",
        "seed": 0,
        "max_samples": 4,
        "max_prompt_chars": 4096,
    }


def test_recipe_dataset_kwargs_instantiate_the_real_gsm8k_config():
    """The kwargs must fit the trusted GSM8K config exactly (offline check)."""

    dataset_kwargs = _config().environment.dataset_kwargs
    cfg = GSM8KDatasetConfig(**dataset_kwargs)

    assert cfg.split == "train"
    assert cfg.seed == 0
    assert cfg.max_samples == 4
    assert cfg.max_prompt_chars == 4096


def test_recipe_rubric_is_the_examples_math_reward():
    assert _config().rubric.fn == _REWARD_FN_PATH


def test_recipe_rollout_is_controlled_with_full_response_budget():
    rollout = _config().rollout

    assert rollout.temperature == 0.5
    assert rollout.top_p == 1
    assert rollout.top_k == 0
    assert rollout.logprobs_mode == "processed_logprobs"
    assert rollout.max_response_tokens == 7168


def test_recipe_monarch_topology_and_explicit_device_ids():
    resources = _config().resources

    assert resources.trainer_gpus == 2
    assert resources.generator_gpus == 1
    assert resources.rollout_workers == 1
    assert resources.max_concurrent_rollouts >= 1
    assert resources.device_ids == ("1", "2", "3")
    assert resources.startup_timeout_seconds == 1800.0


def test_recipe_generator_starts_at_policy_zero_default_weights():
    generator = _config().generator

    assert generator.base_url == _DEFAULT_BASE_URL
    assert generator.policy_version == 0
    assert generator.expected_weight_version == "default"
    # Generator sampling/token budget mirrors the rollout config exactly.
    assert generator.temperature == 0.5
    assert generator.top_p == 1
    assert generator.top_k == 0
    assert generator.max_tokens == 7168
    assert generator.stop_token_ids == (163586,)
    assert generator.seed == _config().rollout.seed == 0


def test_recipe_base_url_is_overridable():
    config = _config(base_url="http://127.0.0.1:8000")

    assert config.generator.base_url == "http://127.0.0.1:8000"
    assert config.generator.policy_version == 0


def test_recipe_weights_and_schedule_and_stability():
    config = _config()

    assert config.weights.backend == "nccl"
    assert config.weights.transfer_dtype == "bfloat16"
    assert config.stability.mode == "strict_native"
    assert config.stability.max_abs_logprob_diff is not None
    assert config.stability.max_k3_kl is not None


def test_recipe_is_json_serializable_for_the_facade_hash():
    config = _config()

    payload = json.dumps(config.model_dump(), sort_keys=True)
    assert payload
    resolved = json.loads(payload)
    assert resolved["environment"]["dataset_kwargs"]["max_samples"] == 4
    assert resolved["resources"]["device_ids"] == ["1", "2", "3"]


def test_recipe_rejects_unknown_make_kwargs():
    with pytest.raises(TypeError):
        make_kimi_math_config(
            dump_folder=_DUMP_FOLDER,
            ckpt_subdir=_CKPT_SUBDIR,
            unknown_recipe_field=True,
        )


# ---------------------------------------------------------------------------
# smoke_dataset: fixed train-split source, ordered repetition, fail-loud lookup
# ---------------------------------------------------------------------------


def _derived_sample_id(question: str) -> str:
    """The real GSM8K rows carry no ``id``: ids derive from the question sha1."""
    return "gsm8k-" + hashlib.sha1(question.encode("utf-8")).hexdigest()[:12]


def _install_fake_train_rows(monkeypatch, rows: list[dict]) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake_load_rows(split: str, revision: str) -> list[dict]:
        calls.append((split, revision))
        return list(rows)

    monkeypatch.setattr(gsm8k, "load_gsm8k_rows", fake_load_rows)
    return calls


def test_smoke_dataset_resolves_from_the_fixed_train_split(monkeypatch):
    question = "Weng earns $12 an hour for babysitting."
    rows = [
        {"question": "First row question.", "answer": "1+1=2.\n#### 2"},
        {"question": question, "answer": "5*3=15.\n#### 15"},
        {"question": "Last row question.", "answer": "2+2=4.\n#### 4"},
    ]
    calls = _install_fake_train_rows(monkeypatch, rows)
    sample_id = _derived_sample_id(question)

    samples = list(kimi_math_module.smoke_dataset(sample_id=sample_id, repeat=2))

    # The lookup comes only from the fixed pinned-revision TRAIN split, in one
    # call, with the dataset's own loader contract (no test split, no shuffle).
    assert calls == [("train", gsm8k.GSM8K_REVISION)]
    assert len(samples) == 2
    for sample in samples:
        assert isinstance(sample, Sample)
        assert sample.sample_id == sample_id
        assert sample.messages == ({"role": "user", "content": question},)
        # Real provenance from the trusted GSM8K build, not a synthetic record.
        assert sample.metadata["source"] == "openai/gsm8k"
        assert sample.metadata["revision"] == gsm8k.GSM8K_REVISION
        assert sample.metadata["split"] == "train"
        assert sample.metadata["expected"] == "15"


def test_smoke_dataset_repeats_the_real_sample_in_order(monkeypatch):
    question = "Janet's ducks lay 16 eggs per day."
    rows = [{"question": question, "answer": "16-3-4=9.\n#### 9"}]
    _install_fake_train_rows(monkeypatch, rows)
    sample_id = _derived_sample_id(question)

    samples = list(kimi_math_module.smoke_dataset(sample_id=sample_id, repeat=3))

    assert [s.sample_id for s in samples] == [sample_id, sample_id, sample_id]
    assert all(s.messages == samples[0].messages for s in samples)
    # Every repetition is a fresh copy, never the same object handed out twice.
    assert len({id(s) for s in samples}) == 3


def test_smoke_dataset_unknown_id_fails_loud(monkeypatch):
    rows = [{"question": "Some other question.", "answer": "1+1=2.\n#### 2"}]
    _install_fake_train_rows(monkeypatch, rows)
    missing_id = _derived_sample_id("A question that is not in the split.")

    with pytest.raises(ValueError, match="smoke sample"):
        list(kimi_math_module.smoke_dataset(sample_id=missing_id, repeat=1))


def test_smoke_dataset_rejects_nonpositive_repeat(monkeypatch):
    rows = [{"question": "Any question.", "answer": "1+1=2.\n#### 2"}]
    _install_fake_train_rows(monkeypatch, rows)
    sample_id = _derived_sample_id("Any question.")

    with pytest.raises(ValueError, match="repeat"):
        list(kimi_math_module.smoke_dataset(sample_id=sample_id, repeat=0))
    with pytest.raises(ValueError, match="repeat"):
        list(kimi_math_module.smoke_dataset(sample_id=sample_id, repeat=True))


def test_smoke_dataset_signature_defaults_pin_the_recipe_sample():
    signature = inspect.signature(kimi_math_module.smoke_dataset)

    assert signature.parameters["sample_id"].default == kimi_math_module.SMOKE_SAMPLE_ID
    assert signature.parameters["sample_id"].default == _SMOKE_SAMPLE_ID
    assert signature.parameters["repeat"].default == kimi_math_module.SMOKE_REPEAT
    assert signature.parameters["repeat"].default == 16


def test_recipe_default_environment_uses_gsm8k_not_smoke():
    environment = _config().environment

    assert environment.dataset == _GSM8K_DATASET_PATH
    assert environment.dataset_kwargs == {
        "split": "train",
        "seed": 0,
        "max_samples": 4,
        "max_prompt_chars": 4096,
    }


def test_recipe_smoke_sample_id_selects_the_trusted_smoke_dataset():
    environment = _config(smoke_sample_id=_SMOKE_SAMPLE_ID).environment

    assert environment.dataset == _SMOKE_DATASET_PATH
    assert environment.dataset_kwargs == {
        "sample_id": _SMOKE_SAMPLE_ID,
        "repeat": 16,
    }
    assert environment.dataset_kwargs["repeat"] == kimi_math_module.SMOKE_REPEAT
    # The rollout/reward trusted paths and single-turn contract are untouched.
    assert environment.rollout_fn == _ROLLOUT_FN_PATH
    assert environment.max_turns == 1
    assert environment.timeout_seconds is None


def test_recipe_smoke_sample_id_keeps_model_train_and_sampling_identical():
    default = _config()
    smoke = _config(smoke_sample_id=_SMOKE_SAMPLE_ID)

    assert smoke.model == default.model
    assert smoke.train == default.train
    assert smoke.algorithm == default.algorithm
    assert smoke.rollout == default.rollout
    assert smoke.generator == default.generator
    assert smoke.resources == default.resources
    assert smoke.weights == default.weights
    assert smoke.stability == default.stability


def test_recipe_smoke_config_stays_json_serializable():
    config = _config(smoke_sample_id=_SMOKE_SAMPLE_ID)

    payload = json.dumps(config.model_dump(), sort_keys=True)
    resolved = json.loads(payload)
    assert resolved["environment"]["dataset"] == _SMOKE_DATASET_PATH
    assert resolved["environment"]["dataset_kwargs"] == {
        "sample_id": _SMOKE_SAMPLE_ID,
        "repeat": 16,
    }


def test_recipe_rejects_invalid_smoke_sample_id():
    with pytest.raises(ValueError, match="smoke_sample_id"):
        _config(smoke_sample_id="")
    with pytest.raises(ValueError, match="smoke_sample_id"):
        _config(smoke_sample_id=123)
