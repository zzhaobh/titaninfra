"""Validate the complete public Pretrain, SFT, and native RL recipes without training."""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODEL_FIELDS = {
    "dtype", "param_dtype", "attn_backend", "attn_mask_type", "ac_mode", "compile",
}
REQUIRED_TRAIN_FIELDS = {
    "local_batch_size", "global_batch_size", "seq_len", "optimizer_name", "lr",
    "beta1", "beta2", "eps", "weight_decay", "optimizer_state_dtype",
    "min_lr_ratio", "lr_decay_type", "max_grad_norm",
}


def _load_example(name: str):
    path = REPO_ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"public_{name.replace('/', '_')}_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["pretrain", "sft"])
def test_example_configs_validate(name: str) -> None:
    """Every required field is explicit and scheduling accepts the configuration."""
    from titaninfra.config.data import validate_scheduling_combination, validate_streams_mixing_mode

    module = _load_example(name)
    model, train, streams = module.build_config()
    assert REQUIRED_MODEL_FIELDS <= model.model_fields_set
    assert REQUIRED_TRAIN_FIELDS <= train.model_fields_set
    assert {"warmup_steps", "warmup_ratio"} & train.model_fields_set
    assert streams
    validate_streams_mixing_mode(streams)
    validate_scheduling_combination(streams, train)


def test_native_rl_recipe_is_import_safe_and_valid() -> None:
    """The public GRPO recipe validates without starting servers or training."""
    config = _load_example("rl/kimi_math").build_config()
    assert config.model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert config.model.tp == 1
    assert REQUIRED_MODEL_FIELDS <= config.model.model_fields_set
    assert REQUIRED_TRAIN_FIELDS <= config.train.model_fields_set
    assert config.algorithm.kl_coef == 0
    assert config.algorithm.loss_reduction == "token_mean"
    assert config.train.global_batch_size == (
        config.algorithm.group_size * config.algorithm.num_prompts_per_step
    )
    assert config.environment.max_turns == 1
    assert (config.rollout.temperature, config.rollout.top_p, config.rollout.top_k) == (1, 1, 0)


def test_openmath_rl_recipe_is_import_safe_and_valid() -> None:
    """The harder bounded math recipe exposes the same no-argument API."""
    config = _load_example("rl/kimi_openmath16").build_config()
    assert config.model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert config.train.steps == 32
    assert config.train.keep_latest_k == 2
    assert config.algorithm.group_size == 16
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.algorithm.num_prompts_per_step == 16
    assert config.train.global_batch_size == 256
    assert config.algorithm.num_loss_chunks == 8
    assert config.evaluation.sample_count == 16
    assert config.rollout_test.sample_count == 16
    assert (config.rollout.temperature, config.rollout.top_p, config.rollout.top_k) == (1, 1, 0)


def _build_rl_example(name: str, factory: str):
    module = _load_example(f"rl/{name}")
    return getattr(module, factory)(dump_folder="/outputs/rl", ckpt_subdir="/outputs/rl-checkpoints")


def test_tool_math_message_recipe_is_import_safe_and_valid() -> None:
    """The two-turn calculator recipe builds offline with a bounded turn budget."""
    config = _build_rl_example("kimi_tool_math", "make_kimi_tool_math_config")
    assert config.model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert config.environment.max_turns == 2
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.train.global_batch_size == (
        config.algorithm.group_size * config.algorithm.num_prompts_per_step
    )
    assert (config.rollout.temperature, config.rollout.top_p, config.rollout.top_k) == (1, 1, 0)


def test_ppo_recipe_is_critic_free_batch_mean() -> None:
    """The PPO recipe swaps only the algorithm arm of the tool-math recipe."""
    config = _build_rl_example("kimi_ppo", "make_kimi_ppo_config")
    assert type(config.algorithm).__name__ == "PPOConfig"
    assert config.algorithm.advantage_estimator == "batch_mean"
    assert config.algorithm.kl_coef == 0
    assert config.algorithm.loss_reduction == "token_mean"
    assert config.environment.max_turns == 2
    assert config.train.global_batch_size == (
        config.algorithm.group_size * config.algorithm.num_prompts_per_step
    )


def test_if_recipe_uses_if_gym_and_group_rubric() -> None:
    """The instruction-following recipe pairs the IF gym with per-turn scoring."""
    config = _build_rl_example("kimi_if", "make_kimi_if_config")
    assert type(config.algorithm).__name__ == "PPOConfig"
    assert config.environment.gym.source == "builtin_single"
    assert config.environment.max_turns == 1
    assert config.algorithm.num_prompts_per_step == config.environment.gym.size
    assert config.train.global_batch_size == (
        config.algorithm.group_size * config.algorithm.num_prompts_per_step
    )
    assert config.rubric.group.fn == "titaninfra.rl.gym:if_turn_rewards"
    assert config.rubric.group.weight == 1.0


def test_rl_gym_recipe_uses_project_gym() -> None:
    """The RLGym recipe pins the project-owned deterministic task gym."""
    config = _build_rl_example("kimi_rl_gym", "make_kimi_rl_gym_config")
    assert config.environment.dataset == "titaninfra.rl.gym:rl_gym_dataset"
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.environment.gym.size == config.algorithm.num_prompts_per_step
    assert config.environment.max_turns == 2


def test_rl_gym_actor_environment_example_uses_fixed_batch() -> None:
    """The documented actor-arm RLGym construction validates end to end.

    ``ActorEnvironmentConfig`` inherits ``dataset_mode="stream"`` from the
    function environment, which would exhaust the fixed size-N gym after one
    pass; the public docs example therefore pins ``fixed_batch`` so every
    update reuses the same ``num_prompts_per_step`` samples. This test builds
    exactly that documented construction inside a full recipe.
    """
    from titaninfra.rl import ActorEnvironmentConfig, RLConfig
    from titaninfra.rl.gym import RL_GYM_DATASET_PATH, RL_GYM_FACTORY_PATH, RLGymConfig

    base = _build_rl_example("kimi_rl_gym", "make_kimi_rl_gym_config")
    gym = RLGymConfig(size=base.algorithm.num_prompts_per_step)
    environment = ActorEnvironmentConfig(
        dataset=RL_GYM_DATASET_PATH,
        factory=RL_GYM_FACTORY_PATH,
        dataset_mode="fixed_batch",
        dataset_kwargs=gym.model_dump(mode="json"),
        max_context_tokens=base.environment.max_context_tokens,
        workers=2,
    )
    data = base.model_dump(mode="python")
    data["environment"] = environment.model_dump(mode="python")
    config = RLConfig(**data)
    assert type(config.environment) is ActorEnvironmentConfig
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.environment.workers == 2
    assert config.environment.max_turns == 2
    assert config.environment.dataset_kwargs == gym.model_dump(mode="json")
    # Omitting the pin keeps the inherited stream default — the reason the
    # documented construction sets it explicitly.
    stream_default = ActorEnvironmentConfig(
        dataset=RL_GYM_DATASET_PATH,
        factory=RL_GYM_FACTORY_PATH,
        dataset_kwargs=gym.model_dump(mode="json"),
        max_context_tokens=base.environment.max_context_tokens,
        workers=2,
    )
    assert stream_default.dataset_mode == "stream"


def test_tool_recipes_reuse_the_bounded_two_turn_contract() -> None:
    """The GSM8K-tool and search-QA recipes keep the two-turn message contract."""
    gsm8k = _build_rl_example("kimi_gsm8k_tool", "make_kimi_gsm8k_tool_config")
    assert gsm8k.environment.dataset == "examples.rl.kimi_gsm8k_tool:gsm8k_tool_dataset"
    assert gsm8k.environment.max_turns == 2
    search = _build_rl_example("kimi_search_qa", "make_kimi_search_qa_config")
    assert search.environment.factory == "examples.rl.kimi_search_qa:make_environment"
    assert search.environment.max_turns == 2
    assert search.rubric.fn == "titaninfra.rl.rubrics.qa:qa_reward"


def test_pretrain_recipe_uses_token_proportions() -> None:
    """Pretrain combines two text streams with explicit steps and packing."""
    from titaninfra.config.data import PackStrategy

    _, train, streams = _load_example("pretrain").build_config()
    assert train.steps == 100_000
    assert train.seq_len == 16_384
    assert [stream.data_type for stream in streams] == ["text", "text"]
    assert [stream.proportion for stream in streams] == [0.7, 0.3]
    assert all(stream.pack_strategy == PackStrategy.HARD_TRUNCATE for stream in streams)


def test_sft_recipe_uses_native_messages_and_repeat() -> None:
    """SFT uses the native Qwen3 encoder, full samples, and three epochs."""
    from titaninfra.config.data import PackStrategy

    _, train, streams = _load_example("sft").build_config()
    assert train.seq_len == 8_192
    assert len(streams) == 1
    stream = streams[0]
    assert stream.data_type == "messages"
    assert stream.family == "qwen3"
    assert stream.repeat == 3.0
    assert stream.pack_strategy == PackStrategy.FULL_SAMPLE
    assert "add_bos_eos" not in stream.model_fields_set


def test_api_tour_mixed_recipe_and_model_families() -> None:
    """The opening API tour builds valid mixed streams and model families."""
    from titaninfra.config.data import validate_scheduling_combination, validate_streams_mixing_mode

    module = _load_example("api_tour")
    models = module.build_model_configs()
    assert tuple(models) == module.MODEL_NAMES
    model, train, streams = module.build_config()
    assert model.name == "qwen3/debugmodel"
    assert {stream.data_type for stream in streams} == {"text", "messages"}
    validate_streams_mixing_mode(streams)
    validate_scheduling_combination(streams, train)
    module.main()


def test_message_conversion_apis_roundtrip_tool_and_thinking() -> None:
    """Documented rich-block/HF conversion APIs preserve structure and weights."""
    from titaninfra.data.sft.message_converter import normalize_to_hf_messages, to_ir_messages

    rich = [
        {"role": "user", "blocks": [{"type": "text", "text": "Find TitanInfra."}], "weight": 0},
        {
            "role": "assistant",
            "blocks": [
                {"type": "thinking", "text": "Search first."},
                {"type": "tool_use", "id": "call_1", "name": "search", "input": {"query": "TitanInfra"}},
            ],
            "weight": 1,
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_use_id": "call_1", "text": "Documentation"}],
            "weight": 0,
        },
    ]
    hf_messages, weights = normalize_to_hf_messages(rich, system="Be helpful.")
    assert weights == [0.0, 0, 1, 0]
    assert hf_messages[0] == {"role": "system", "content": "Be helpful."}
    assert hf_messages[2]["tool_calls"][0]["function"]["name"] == "search"
    assert hf_messages[3]["tool_call_id"] == "call_1"

    restored = to_ir_messages(hf_messages[1:])
    block_types = [block["type"] for message in restored for block in message["blocks"]]
    assert block_types == ["text", "thinking", "tool_use", "tool_result"]


def test_plain_thinking_roundtrip_preserves_blocks() -> None:
    """Non-tool assistant thinking+text must not collapse into one text block."""
    from titaninfra.data.sft.message_converter import normalize_to_hf_messages, to_ir_messages

    rich = [{
        "role": "assistant",
        "blocks": [
            {"type": "thinking", "text": "Add the numbers."},
            {"type": "text", "text": "4"},
        ],
        "weight": 1,
    }]
    hf_messages, _ = normalize_to_hf_messages(rich)
    restored = to_ir_messages(hf_messages)
    assert [block["type"] for block in restored[0]["blocks"]] == ["thinking", "text"]
    assert restored[0]["blocks"][0]["text"] == "Add the numbers."
    assert restored[0]["blocks"][1]["text"] == "4"
