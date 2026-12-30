"""Validate the complete public Pretrain, SFT, and native RL recipes without training."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import ANY

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODEL_FIELDS = {
    "dtype", "param_dtype", "attn_backend", "attn_mask_type", "ac_mode", "compile",
}
REQUIRED_TRAIN_FIELDS = {
    "local_batch_size", "global_batch_size", "seq_len", "optimizer", "scheduler", "max_grad_norm",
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
    assert train.data_loading == "streaming" and train.uses_grain and not train.receives_rollouts
    assert {"lr", "beta1", "beta2", "eps", "weight_decay", "state_dtype"} <= train.optimizer.model_fields_set
    assert train.optimizer.name == "AdamW" and train.scheduler.name == "cosine"
    assert "min_lr_ratio" in train.scheduler.model_fields_set
    assert {"warmup_steps", "warmup_ratio"} & train.scheduler.model_fields_set
    assert streams
    validate_streams_mixing_mode(streams)
    validate_scheduling_combination(streams, train)


def _assert_default_sampling(config) -> None:
    from titaninfra.config.vllm import DEFAULT_ROLLOUT_TEMPERATURE

    assert config.train.receives_rollouts and not config.train.uses_grain
    assert {"data_loading", "num_workers"}.isdisjoint(config.model_dump()["train"])
    for sampler in (config.rollout, config.generator):
        assert (sampler.temperature, sampler.top_p, sampler.top_k) == (DEFAULT_ROLLOUT_TEMPERATURE, 1.0, 0)


def test_math_recipe_imports_without_running_the_training_service():
    source = """
import sys
sys.path.insert(0, sys.argv[1])
class Guard:
    def find_spec(self, fullname, path, target=None):
        if fullname in {
            "torch", "torchtitan", "vllm", "monarch", "titaninfra.rl.services.trainer",
            "titaninfra.rl.runtime.monarch", "titaninfra.rl.trainer", "titaninfra.engine",
        }:
            raise AssertionError(fullname)

sys.meta_path.insert(0, Guard())
from examples.rl.kimi_math import make_kimi_math_config
recipe = make_kimi_math_config(dump_folder="/runs", ckpt_subdir="checkpoints")
assert recipe.environment.rollout_fn == "examples.rl.math_env:rollout"
assert recipe.rubric.fn == "examples.rl.math_env:reward"
"""
    subprocess.run([sys.executable, "-IB", "-c", source, str(REPO_ROOT)], check=True, timeout=60)


def test_native_rl_recipe_is_import_safe_and_valid() -> None:
    """The public GRPO recipe validates without starting servers or training."""
    config = _load_example("rl/kimi_math").build_config()
    assert config.model.name == "kimi_k2_7/Kimi-VL-A3B"
    assert config.model.tp == 1
    assert REQUIRED_MODEL_FIELDS <= config.model.model_fields_set
    assert REQUIRED_TRAIN_FIELDS - {"global_batch_size"} <= config.train.model_fields_set
    assert "global_batch_size" not in config.train.model_fields_set
    assert {"lr", "beta1", "beta2", "eps", "weight_decay", "state_dtype"} <= config.train.optimizer.model_fields_set
    assert "min_lr_ratio" in config.train.scheduler.model_fields_set
    assert config.algorithm.kl_coef == 0
    assert config.algorithm.loss_reduction == "token_mean"
    assert config.train.global_batch_size == (
        config.algorithm.group_size * config.algorithm.num_prompts_per_step
    )
    larger = config.model_copy(update={"algorithm": {"group_size": 2 * config.algorithm.group_size}})
    assert larger.train.global_batch_size == 2 * config.train.global_batch_size
    assert larger.train.local_batch_size == config.train.local_batch_size
    assert config.environment.max_turns == 1
    _assert_default_sampling(config)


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
    _assert_default_sampling(config)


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
    _assert_default_sampling(config)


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
    from titaninfra.config import ActorEnvironmentConfig, RLConfig, RLGymConfig
    from titaninfra.config.gym import RL_GYM_DATASET_PATH, RL_GYM_FACTORY_PATH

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


def test_pretrain_recipe_uses_packed_row_proportions() -> None:
    """Grain mixes raw text by packed row while retaining the Qwen3 recipe."""
    from titaninfra.config import PackStrategy

    model, train, streams = _load_example("pretrain").build_config()
    assert train.data_loading == "streaming"
    assert train.tokenizer_path and Path(train.tokenizer_path).is_absolute()
    assert (model.name, model.attn_backend, model.attn_mask_type) == ("qwen3/8B", "flex", "block_causal")
    assert (train.local_batch_size, train.global_batch_size, train.seed) == (1, -1, 42)
    assert (train.optimizer.name, train.optimizer.lr, train.scheduler.warmup_steps) == ("AdamW", 3e-4, 2_000)
    assert (train.ckpt_interval, train.keep_latest_k) == (1_000, 3)
    assert [s.stream_id for s in streams] == ["general-text", "code-text"]
    assert [Path(s.local).suffix for s in streams] == [".jsonl", ".parquet"]
    for stream in streams:
        assert stream.add_bos_eos is True
        assert {"tokenizer_name", "family"}.isdisjoint(stream.model_fields_set)
    assert train.steps == 100_000
    assert train.seq_len == 16_384
    assert [stream.data_type for stream in streams] == ["text", "text"]
    assert [stream.proportion for stream in streams] == [0.7, 0.3]
    assert all(stream.pack_strategy == PackStrategy.HARD_TRUNCATE for stream in streams)


def test_pretrain_main_forwards_grain_recipe() -> None:
    """Exercise OfflineTrainer validation and dispatch without starting the engine."""
    from unittest.mock import patch

    module = _load_example("pretrain")
    model, train, streams = module.build_config()
    with patch("titaninfra.engine.pretrain.run_train", autospec=True) as run:
        module.main()
    run.assert_called_once_with(
        model, train, streams, "/models/Qwen3-8B", train.task_name, _batch_validator=None, _trainer=ANY
    )
    assert run.call_args.args[1].tokenizer_path == train.tokenizer_path == "/models/Qwen3-8B"


@pytest.mark.parametrize("bundled", [(False, False), (False, True), (True, False), (True, True)])
def test_pretrain_cli(tmp_path, monkeypatch, bundled):
    import json
    import runpy
    import sys
    from unittest.mock import patch

    import pyarrow as pa
    import pyarrow.parquet as pq
    from torchtitan.trainer import Trainer as TorchTitanTrainer

    from titaninfra.data.grain_records import convert

    module = _load_example("pretrain")
    model, train, defaults = module.build_config()
    assets, output = tmp_path / "assets", tmp_path / "run"
    shutil.copytree(REPO_ROOT / "tests/fixtures/tokenizers/qwen3", assets)
    (assets / "config.json").write_text("{}")
    (assets / "model.safetensors").touch()
    raw = [tmp_path / "a.jsonl", tmp_path / "b.parquet"]
    raw[0].write_text(json.dumps({"text": " hello" * train.seq_len}) + "\n")
    pq.write_table(pa.table({"text": [" code" * train.seq_len]}), raw[1])
    paths, expected = [], []
    for i, source in enumerate(raw):
        path = source
        sid, split = defaults[i].stream_id, None
        if bundled[i]:
            path = tmp_path / f"bundle{i}.parquet"
            sid, split = f"corpus-{i}", f"part-{i}"
            (tmp_path / split).mkdir()
            shutil.copy(source, tmp_path / split)
            convert(tmp_path, path, stream_id=sid, split=split)
        paths.append(str(path))
        expected.append((str(path), sid, split))

    actual_model, actual_train, streams = module.build_config(*paths)
    assert (actual_model, actual_train) == (model, train)
    for i, stream in enumerate(streams):
        assert stream == defaults[i].model_copy(update={
            "local": paths[i], "stream_id": None if bundled[i] else defaults[i].stream_id,
        })

    script = str(REPO_ROOT / "examples/pretrain.py")
    monkeypatch.setattr(sys, "argv", [script, "--data-a", paths[0], "--data-b", paths[1],
                                      "--model-dir", str(assets), "--output", str(output)])

    class AtBuild(Exception):
        pass

    with patch.object(TorchTitanTrainer, "__init__", side_effect=AtBuild) as build, pytest.raises(AtBuild):
        runpy.run_path(script, run_name="__main__")
    (cfg,) = build.call_args.args
    loader = cfg.dataloader
    assert cfg.hf_assets_path == str(assets)
    assert Path(cfg.dump_folder) == Path(f"{output}_{train.task_name}")
    assert [(s.local, s.stream_id, s.split) for s in loader.streams] == expected
    assert [s.proportion for s in loader.streams] == [0.7, 0.3]
    dl = loader.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=train.seq_len,
                      num_tokens_per_microbatch=train.seq_len, vision_processor=None)
    try:
        batch = next(iter(dl))
        assert batch.labels.numel() == train.seq_len
        assert batch.labels.flatten()[-1].item() == 151645
    finally:
        dl.close()


def test_pretrain_rejects_duplicate_bundle_ids(tmp_path):
    from titaninfra.data.grain_records import convert

    src = tmp_path / "text.jsonl"
    src.write_text('{"text":"hello"}\n')
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    for split, dst in (("first", a), ("second", b)):
        (tmp_path / split).mkdir()
        shutil.copy(src, tmp_path / split)
        convert(tmp_path, dst, stream_id="shared", split=split)
    with pytest.raises(ValueError, match="duplicate Grain stream identity"):
        _load_example("pretrain").main(data_a=str(a), data_b=str(b))


def test_sft_recipe_uses_native_messages_and_repeat() -> None:
    """SFT uses the native Qwen3 encoder, full samples, and three epochs."""
    from unittest.mock import patch

    from titaninfra.config import PackStrategy

    module = _load_example("sft")
    with patch("builtins.open", side_effect=AssertionError), patch("io.open", side_effect=AssertionError):
        model, train, streams = module.build_config()
    assert (model.name, model.family, model.attn_backend, model.attn_mask_type) == (
        "qwen3/8B", "qwen3", "flex", "block_causal",
    )
    assert (train.data_loading, train.grain_end_policy) == ("streaming", "strict")
    assert "data_loading" not in train.model_fields_set
    assert {"grain_end_policy", "tokenizer_path"} <= train.model_fields_set
    assert "steps" not in train.model_fields_set
    assert (train.local_batch_size, train.global_batch_size, train.seed) == (1, -1, 42)
    assert (train.optimizer.name, train.optimizer.lr, train.scheduler.warmup_steps) == ("AdamW", 1e-5, 200)
    assert (train.ckpt_interval, train.keep_latest_k) == (500, 3)
    assert train.seq_len == 8_192
    assert len(streams) == 1
    stream = streams[0]
    assert stream.data_type == "messages"
    assert stream.stream_id == "instruction-messages"
    assert (stream.messages_key, stream.sft_mask_mode, stream.thinking_scale) == ("messages", "auto", None)
    assert Path(stream.local).suffix == ".jsonl" and stream.remote is None
    assert stream.family is None and stream.tokenizer_name is None
    assert {"tokenizer_name", "family"}.isdisjoint(stream.model_fields_set)
    assert stream.repeat == 3.0
    assert stream.pack_strategy == PackStrategy.FULL_SAMPLE
    assert "add_bos_eos" not in stream.model_fields_set


def test_sft_main_forwards_grain_recipe() -> None:
    """Validate the public OfflineTrainer call before engine startup."""
    from unittest.mock import patch

    module = _load_example("sft")
    model, train, streams = module.build_config()
    assert "grain_budget_policy" not in train.model_fields_set
    # The request keeps the recipe minimal. The engine receives the resolved
    # whole-message budget for this finite full_sample stream.
    resolved = train.model_copy(update={"grain_budget_policy": "cumulative"})
    with patch("titaninfra.engine.pretrain.run_train", autospec=True) as run:
        module.main()
    run.assert_called_once_with(
        model, resolved, streams, "/models/Qwen3-8B", train.task_name, _batch_validator=None, _trainer=ANY
    )
    assert train.tokenizer_path == "/models/Qwen3-8B"


def test_sft_fsb_cli(tmp_path, monkeypatch):
    import json
    import runpy
    import sys
    from unittest.mock import patch

    from torchtitan.trainer import Trainer as TorchTitanTrainer
    from transformers import PreTrainedTokenizerFast

    from scripts.data.prepare_fsb import prepare
    from titaninfra import OfflineTrainer
    from titaninfra.data.grain_token_stats import token_stats

    module = _load_example("sft")
    src, dst = tmp_path / "raw.jsonl", tmp_path / "fsb.parquet"
    assets = tmp_path / "assets"
    shutil.copytree(REPO_ROOT / "tests/fixtures/tokenizers/qwen3", assets)
    (assets / "config.json").write_text("{}")
    (assets / "model.safetensors").touch()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(assets), local_files_only=True)
    row = {"messages": [
        {"role": "user", "content": "问题 Question"},
        {"role": "assistant", "content": "<think>推理 reason</think>答案 answer"},
    ]}
    src.write_text(json.dumps(row) + "\n")
    prepare(src, dst, "fsb")
    model, train, (stream,) = module.build_config(data=str(dst))
    default_model, default_train, (default_stream,) = module.build_config()
    assert (model, train) == (default_model, default_train)
    assert stream == default_stream.model_copy(update={"local": str(dst), "stream_id": None})
    assert module.build_config(data=str(src))[2][0].stream_id == "instruction-messages"
    with pytest.raises(ValueError, match="conflicts with bundle"):
        OfflineTrainer(model, train, [stream.model_copy(update={"stream_id": "wrong"})]).run()

    def stats(path):
        return token_stats(path, tokenizer, family="qwen3", seq_len=train.seq_len, data_type="messages")

    # Each extra ' x' adds one token, aligning two separate packed rows to one DP=1 update.
    row["messages"][0]["content"] += " x" * (train.seq_len // 2 + 1 - stats(dst)["encoded_tokens"])
    src = tmp_path / "aligned.jsonl"
    src.write_text((json.dumps(row) + "\n") * 2)
    bundle = tmp_path / "aligned.parquet"
    prepare(src, bundle, "fsb")
    counts = stats(bundle)
    assert counts["encoded_tokens"] == 8194
    output = tmp_path / "run"
    script = str(REPO_ROOT / "examples/sft.py")
    monkeypatch.setattr(sys, "argv", [script, "--data", str(bundle), "--model-dir", str(assets), "--output", str(output)])

    class AtBuild(Exception):
        pass

    with patch.object(TorchTitanTrainer, "__init__", side_effect=AtBuild) as build, pytest.raises(AtBuild):
        runpy.run_path(script, run_name="__main__")
    (cfg,) = build.call_args.args
    loader = cfg.dataloader
    assert cfg.hf_assets_path == str(assets)
    assert Path(loader.metadata_dir) == Path(f"{output}_{train.task_name}") / "grain-metadata"
    (bound,) = loader.streams
    assert (bound.local, bound.stream_id, bound.split) == (str(bundle), "fsb", None)
    dl = loader.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=8192,
                      num_tokens_per_microbatch=8192, vision_processor=None)
    try:
        batch = next(iter(dl))
        assert dl.main_steps == 3 and dl.info.global_input_tokens == 8192
        assert list(Path(loader.metadata_dir).glob("*.jsonl"))
        valid = batch.labels[batch.labels != -100]
        assert len(valid) * 2 == counts["valid_labels"]
        supervised = tokenizer.decode(valid.tolist())
        assert "问题" not in supervised and "答案 answer" in supervised and "推理 reason" in supervised
    finally:
        dl.close()


def test_api_tour_mixed_recipe_and_model_families() -> None:
    """The opening API tour builds valid mixed streams and model families."""
    from unittest.mock import patch

    from titaninfra.config import PackStrategy
    from titaninfra.config.data import validate_scheduling_combination, validate_streams_mixing_mode

    module = _load_example("api_tour")
    models = module.build_model_configs()
    assert tuple(models) == module.MODEL_NAMES
    with patch("builtins.open", side_effect=AssertionError), patch("io.open", side_effect=AssertionError):
        model, train, streams = module.build_config()
    assert train.data_loading == "streaming"
    assert train.tokenizer_path == "/models/Qwen3-8B"
    assert (train.steps, train.seq_len, train.local_batch_size, train.global_batch_size) == (1000, 4096, 1, 8)
    assert (train.optimizer.name, train.optimizer.lr, train.scheduler.warmup_steps) == ("AdamW", 3e-4, 100)
    text, chat = streams
    assert [Path(s.local).suffix for s in streams] == [".jsonl", ".parquet"]
    assert [s.proportion for s in streams] == [0.7, 0.3]
    assert text.pack_strategy == PackStrategy.HARD_TRUNCATE and text.add_bos_eos
    assert chat.pack_strategy == PackStrategy.FULL_SAMPLE and "add_bos_eos" not in chat.model_fields_set
    assert (chat.sft_mask_mode, chat.thinking_scale) == ("auto", None)
    for stream in streams:
        assert {"family", "tokenizer_name"}.isdisjoint(stream.model_fields_set)
    assert model.name == "qwen3/8B"
    assert [text.stream_id, chat.stream_id] == ["text", "messages"]
    assert {stream.data_type for stream in streams} == {"text", "messages"}
    validate_streams_mixing_mode(streams)
    validate_scheduling_combination(streams, train)
    module.main()


def test_api_tour_train_dispatch() -> None:
    """Forward the matching Qwen3-8B checkpoint for CPT."""
    from unittest.mock import patch

    module = _load_example("api_tour")
    model, train, streams = module.build_config()
    with patch("titaninfra.engine.pretrain.run_train", autospec=True) as run:
        assert module.train() is run.return_value
    run.assert_called_once_with(
        model, train, streams, "/models/Qwen3-8B", "api-tour-cpt", _batch_validator=None, _trainer=ANY
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_api_tour_preview(tmp_path, monkeypatch, capsys, explicit):
    import runpy
    import sys

    script = str(REPO_ROOT / "examples/api_tour.py")
    args = [script]
    if explicit:
        for flag, name in (("text", "raw.jsonl"), ("messages", "bundle"), ("model-dir", "assets"), ("output", "run")):
            args.extend([f"--{flag}", str(tmp_path / name)])
        (tmp_path / "raw.jsonl").write_bytes(b"\xff")
        (tmp_path / "bundle").mkdir()
        (tmp_path / "bundle/manifest.json").write_text("unreadable manifest")
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(script, run_name="__main__")
    preview = capsys.readouterr().out
    assert "stage=cpt, steps=1000" in preview and "streams=2" in preview
    assert all(value in preview for value in args[2::2])
    assert not (tmp_path / "run_api-tour-cpt").exists()


@pytest.mark.parametrize("bundled", [(False, False), (True, False), (False, True), (True, True)])
def test_api_tour_cli(tmp_path, monkeypatch, bundled):
    import runpy
    import sys
    from unittest.mock import patch

    from torchtitan.trainer import Trainer as TorchTitanTrainer

    from titaninfra.data.grain_records import convert

    module = _load_example("api_tour")
    model, train, defaults = module.build_config()
    assert train.dump_folder == "./outputs" and train.grain_end_policy == "strict"
    assert [s.local for s in defaults] == ["/data/raw/pretrain.jsonl", "/data/raw/sft.parquet"]
    assets, output = tmp_path / "assets", tmp_path / "run"
    shutil.copytree(REPO_ROOT / "tests/fixtures/tokenizers/qwen3", assets)
    (assets / "config.json").write_text("{}")
    (assets / "model.safetensors").touch()
    rows = ('{"text":"hello"}', '{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}')
    paths, expected = [], []
    for i, row in enumerate(rows):
        split = f"part-{i}"
        (tmp_path / split).mkdir()
        path = tmp_path / split / "source.jsonl"
        path.write_text(row + "\n")
        if bundled[i]:
            dst = tmp_path / f"export-{i}.parquet"
            convert(tmp_path, dst, stream_id=f"corpus-{i}", split=split)
            path = dst.rename(tmp_path / f"renamed-{i}")
        paths.append(str(path))
        expected.append(defaults[i].model_copy(update={
            "local": str(path), "stream_id": f"corpus-{i}" if bundled[i] else defaults[i].stream_id,
            "split": split if bundled[i] else None,
        }))
    actual_model, actual_train, streams = module.build_config(*paths, model_dir=str(assets), output=str(output))
    assert actual_model == model
    assert actual_train == train.model_copy(update={"tokenizer_path": str(assets), "dump_folder": str(output)})
    assert [s.stream_id for s in streams] == [None if bundled[i] else s.stream_id for i, s in enumerate(defaults)]
    script = str(REPO_ROOT / "examples/api_tour.py")
    monkeypatch.setattr(sys, "argv", [script, "--train", "--text", paths[0], "--messages", paths[1],
                                      "--model-dir", str(assets), "--output", str(output)])

    class AtBuild(Exception):
        pass

    with patch.object(TorchTitanTrainer, "__init__", side_effect=AtBuild) as build, pytest.raises(AtBuild):
        runpy.run_path(script, run_name="__main__")
    (cfg,) = build.call_args.args
    assert cfg.hf_assets_path == str(assets)
    assert Path(cfg.dump_folder) == Path(f"{output}_api-tour-cpt")
    assert cfg.checkpointer.initial_load_path == str(assets) and cfg.checkpointer.initial_load_in_hf
    assert list(cfg.dataloader.streams) == [
        s.model_copy(update={"family": "qwen3", "tokenizer_name": "qwen3"}) for s in expected
    ]
    assert cfg.dataloader.pad_id == 151643


def test_api_tour_duplicate_identity(tmp_path):
    from titaninfra.data.grain_records import convert

    text, chat = tmp_path / "text.jsonl", tmp_path / "chat.jsonl"
    text.write_text('{"text":"hello"}\n')
    chat.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n')
    a, b = tmp_path / "a.parquet", tmp_path / "b.jsonl"
    convert(text, a, stream_id="messages")
    convert(chat, b, stream_id="messages")
    for messages in (chat, b):
        with pytest.raises(ValueError, match="duplicate Grain stream identity"):
            _load_example("api_tour").train(text=str(a), messages=str(messages))


def test_api_tour_record_conversion(tmp_path) -> None:
    """Both optional bundles preserve ordered source content and identity."""
    module = _load_example("api_tour")
    assert hasattr(module, "convert_records")
    pytest.importorskip("grain")
    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra.data.grain_records import read

    text = tmp_path / "raw.jsonl"
    text.write_text('{"text":"hello"}\n', encoding="utf-8")
    chat = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist([{"messages": [{"role": "assistant", "content": "hi"}]}]), chat)
    reports = module.convert_records(text, chat, tmp_path)
    assert len(reports) == 2
    assert all(r.same_identity and r.same_content for r in reports)

    for name, sid in (("text.parquet", "text"), ("messages.jsonl", "messages")):
        assert read(tmp_path / name).stream_id == sid


def test_api_tour_mixed_loader(tmp_path) -> None:
    pytest.importorskip("grain")
    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra.engine import grain, pretrain

    assets = tmp_path / "assets"
    shutil.copytree(REPO_ROOT / "tests/fixtures/tokenizers/qwen3", assets)
    (assets / "config.json").write_text("{}")
    (assets / "model.safetensors").touch()
    if not (assets / "tokenizer.json").is_file():
        pytest.skip("requires the local Qwen3 tokenizer fixture")
    module = _load_example("api_tour")
    model, train, streams = module.build_config()
    spec = pretrain._load_model_spec(
        *model.parse_name(), parallelism=model.to_torchtitan_parallelism_config(),
        seq_len=train.seq_len, attn_backend=model.attn_backend, enable_compile=model.compile,
    )
    text, chat = tmp_path / "text.jsonl", tmp_path / "chat.parquet"
    text.write_text('{"text":"hello"}\n')
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    pq.write_table(pa.Table.from_pylist([{"messages": messages}]), chat)
    module.convert_records(text, chat, tmp_path)

    def open_pair(paths):
        sources = [s.model_copy(update={"local": str(path)}) for s, path in zip(streams, paths, strict=True)]
        cfg, _ = grain.loaders(sources, train, model, spec, assets)
        assert cfg.pad_id == 151643 < cfg.label_vocab_size == 151936
        return cfg

    raw = open_pair((text, chat))
    bundled = open_pair((tmp_path / "text.parquet", tmp_path / "messages.jsonl"))
    assert raw.pinned == bundled.pinned and raw.pinned_logical == bundled.pinned_logical
    tokenizer = bundled.processors[0]()
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    native = HuggingFaceTokenizer(tokenizer_path=str(assets))
    assert native.bos_id is None and native.eos_id == 151645
    for enabled in (False, True):
        flags = dict(add_bos=enabled, add_eos=enabled)
        expected = native.encode("hello", **flags)
        assert expected == ([14990, 151645] if enabled else [14990])
        assert tokenizer.encode("hello", **flags) == expected
        assert grain.Processor(str(assets), False)().encode("hello", **flags) == expected


def test_pretrain_qwen3_resume(tmp_path):
    import json

    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    from titaninfra.data.grain_plan import Planner
    from titaninfra.data.grain_workers import processor_key, streams
    from titaninfra.engine import grain, pretrain

    assets = REPO_ROOT / "tests/fixtures/tokenizers/qwen3"
    if not (assets / "tokenizer.json").is_file():
        pytest.skip("requires the local Qwen3 tokenizer fixture")
    model, train, sources = _load_example("pretrain").build_config()
    spec = pretrain._load_model_spec(
        *model.parse_name(), parallelism=model.to_torchtitan_parallelism_config(),
        seq_len=train.seq_len, attn_backend=model.attn_backend, enable_compile=model.compile,
    )
    path = tmp_path / "long.jsonl"
    text = "hello" + " hello" * 193
    path.write_text(json.dumps({"text": text}) + "\n")
    source = sources[0].model_copy(update=dict(local=str(path), proportion=None, choose=1))
    train = train.model_copy(update=dict(val_streams=[source], eval_steps=1))
    cfg, val = grain.loaders([source], train, model, spec, assets)
    stream, = streams(cfg).values()
    assert processor_key(val.dataloader.processors[0]()) == processor_key(stream.tokenizer)
    expected = HuggingFaceTokenizer(tokenizer_path=str(assets)).encode(text, add_bos=True, add_eos=True)
    assert len(expected) == 195 and expected[-1] == 151645
    snapshot = None
    for start in range(0, len(expected), 65):
        planner = Planner([stream], seq_len=64, target=64, shuffle=False, snapshot=snapshot)
        step = planner.plan()
        ref, = planner.refs
        batch, labels = stream.materialize(ref, 64, pad_id=cfg.pad_id)
        assert batch["input"].tolist() == expected[start:start + 64]
        assert labels.tolist() == expected[start + 1:start + 65]
        planner.ack(step)
        snapshot = json.loads(json.dumps(planner.snapshot()))
    assert planner.plan() is None


def test_api_tour_rejects_wrong_baseline(tmp_path, monkeypatch) -> None:
    pytest.importorskip("grain")
    from titaninfra.data import grain_records

    module = _load_example("api_tour")
    text, chat = tmp_path / "raw.jsonl", tmp_path / "chat.jsonl"
    text.write_text('{"text":"hello"}\n')
    chat.write_text('{"messages":[]}\n')
    convert = grain_records.convert

    def wrong_source(src, dst, **kwargs):
        return convert(text, dst, **kwargs)

    monkeypatch.setattr(grain_records, "convert", wrong_source)
    with pytest.raises(ValueError, match="messages"):
        module.convert_records(text, chat, tmp_path)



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
