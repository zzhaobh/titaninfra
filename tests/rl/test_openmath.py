"""OpenMathInstruct-2 training data and strict boxed reward contracts."""

from __future__ import annotations

import copy
from fractions import Fraction

import pytest

from titaninfra.config import ColocatedGPUConfig, DisjointGPUConfig, OpenMathDatasetConfig, ScheduleMode
from titaninfra.rl.types import Completion, Sample


def _completion(text: str, finish_reason: str = "stop") -> Completion:
    return Completion(
        token_ids=(11,),
        behavior_logprobs=(-0.1,),
        finish_reason=finish_reason,
        policy_version=0,
        message={"role": "assistant", "content": text},
        request_id="r1",
    )


def _sample(expected: str) -> Sample:
    return Sample(
        sample_id="s1",
        messages=({"role": "user", "content": "solve"},),
        metadata={"expected": expected},
    )


def _boxed_reward(sample, completion):
    from titaninfra.rl.rubrics.math import boxed_math_reward

    return boxed_math_reward(sample, completion)


def test_boxed_reward_handles_nested_fractions_scientific_notation_and_assignment():
    assert _boxed_reward(_sample("1/2"), _completion(r"\boxed{\frac{1}{2}}")).reward == 1.0
    assert _boxed_reward(_sample("0.5"), _completion(r"\boxed{\frac{1}{2}}")).reward == 1.0
    assert _boxed_reward(_sample("1200"), _completion(r"\boxed{1.2e3}")).reward == 1.0
    assert _boxed_reward(_sample("42"), _completion(r"\boxed{x = 42}")).reward == 1.0
    assert _boxed_reward(_sample("42"), _completion("42")).reward == 0.0


def test_boxed_reward_rejects_last_number_fallback_lists_and_truncation():
    assert _boxed_reward(_sample("42"), _completion("The answer is not 42")).reward == 0.0
    assert _boxed_reward(_sample("42"), _completion("If I had to guess: 42")).reward == 0.0
    assert _boxed_reward(_sample("123"), _completion(r"\boxed{1,2,3}")).reward == 0.0
    assert _boxed_reward(_sample("42"), _completion(r"\boxed{42}", "length")).reward == 0.0


def test_boxed_reward_uses_last_complete_box_and_validates_thousands():
    assert _boxed_reward(_sample("2500"), _completion(r"\boxed{1} then \boxed{2,500}")).reward == 1.0
    assert _boxed_reward(_sample("2"), _completion(r"\boxed{\frac{1}{2}}")).reward == 0.0


def test_boxed_reward_accepts_degree_suffix_without_lenient_fallback():
    assert _boxed_reward(_sample("3240"), _completion(r"\boxed{3,240^\circ}")).reward == 1.0
    assert _boxed_reward(_sample("3240"), _completion(r"\boxed{3240 \text{ degrees}}")).reward == 1.0
    assert _boxed_reward(_sample("45"), _completion(r"\boxed{90^\circ}")).reward == 0.0
    assert _boxed_reward(_sample("3240"), _completion("3,240")).reward == 0.0


def test_canonical_math_value_is_exact_and_rejects_ambiguous_lists():
    from titaninfra.rl.rubrics.math import canonical_math_value

    assert canonical_math_value(r"\frac{1}{2}") == Fraction(1, 2)
    assert canonical_math_value("1.2e3") == 1200
    assert canonical_math_value("1,2,3") is None


def _row(problem: str, answer: str, source: str = "math") -> dict:
    return {
        "problem": problem,
        "expected_answer": answer,
        "problem_source": source,
        "generated_solution": "unused",
    }


def _dataset_module():
    from titaninfra.rl.datasets import openmath

    return openmath


def test_openmath_system_prompt_makes_box_mandatory_and_unique():
    prompt = " ".join(_dataset_module().MATH_SYSTEM_PROMPT.lower().split())
    assert "mandatory" in prompt
    assert "exactly one boxed expression" in prompt
    assert "bare" in prompt and "incomplete" in prompt
    assert "do not write anything after the final box" in prompt


def test_openmath_build_deduplicates_filters_and_pins_provenance(monkeypatch):
    module = _dataset_module()
    rows = [
        _row("hard fraction", "1/2"),
        _row("hard fraction", "1/2"),
        _row("integer", "42"),
        _row("augmented", "16", "augmented_math"),
        _row("easy source", "1", "gsm8k"),
        _row("unsupported", "x = \\sqrt{2}"),
    ]
    monkeypatch.setattr(
        module, "load_openmath_rows", lambda revision, *, max_rows: copy.deepcopy(rows)
    )

    samples = list(OpenMathDatasetConfig(seed=0, max_samples=3).build())

    assert len(samples) == 3
    assert len({sample.messages[1]["content"] for sample in samples}) == 3
    assert all(sample.messages[0]["role"] == "system" for sample in samples)
    assert all("step by step" in sample.messages[0]["content"] for sample in samples)
    assert all("\\boxed{" in sample.messages[0]["content"] for sample in samples)
    assert all(sample.messages[1]["role"] == "user" for sample in samples)
    for sample in samples:
        assert sample.metadata["source"] == "nvidia/OpenMathInstruct-2"
        assert sample.metadata["split"] == "train_1M"
        assert sample.metadata["revision"] == module.OPENMATH_REVISION
        assert sample.metadata["problem_source"] in {"math", "augmented_math"}


def test_openmath_offset_selects_disjoint_normalized_problem_content(monkeypatch):
    module = _dataset_module()
    rows = [_row("problem 1", "1"), _row("problem   1", "1")]
    rows.extend(_row(f"problem {index}", str(index)) for index in range(2, 18))
    monkeypatch.setattr(
        module, "load_openmath_rows", lambda revision, *, max_rows: copy.deepcopy(rows)
    )

    train = list(
        OpenMathDatasetConfig(seed=7, max_samples=4, offset=0).build()
    )
    held_out = list(
        OpenMathDatasetConfig(seed=7, max_samples=4, offset=4).build()
    )

    assert {sample.sample_id for sample in train}.isdisjoint(
        sample.sample_id for sample in held_out
    )
    assert {
        sample.metadata["problem_sha256"] for sample in train
    }.isdisjoint(sample.metadata["problem_sha256"] for sample in held_out)
    assert all(
        len(sample.metadata["problem_sha256"]) == 64
        for sample in (*train, *held_out)
    )


def test_openmath_rejects_equivalent_whitespace_as_duplicate_content(monkeypatch):
    module = _dataset_module()
    rows = [_row("problem 1", "1"), _row("problem   1", "1")]
    rows.extend(_row(f"problem {index}", str(index)) for index in range(2, 5))
    monkeypatch.setattr(
        module, "load_openmath_rows", lambda revision, *, max_rows: copy.deepcopy(rows)
    )

    with pytest.raises(RuntimeError, match="usable unique problems"):
        list(
            OpenMathDatasetConfig(
                max_samples=5,
                scan_rows=len(rows),
            ).build()
        )


def test_openmath_rejects_conflicting_duplicate_answers(monkeypatch):
    module = _dataset_module()
    rows = [_row("same problem", "1"), _row("same problem", "2")]
    monkeypatch.setattr(
        module, "load_openmath_rows", lambda revision, *, max_rows: copy.deepcopy(rows)
    )

    with pytest.raises(ValueError, match="conflicting"):
        list(OpenMathDatasetConfig(max_samples=2, scan_rows=2).build())


def test_openmath_loader_reads_one_pinned_shard_with_bounded_batches(monkeypatch):
    module = _dataset_module()
    calls = []

    class _Batch:
        def to_pylist(self):
            return [_row("problem", "1")]

    class _ParquetFile:
        def __init__(self, path):
            calls.append(("open", path))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append(("close",))

        def iter_batches(self, *, batch_size, columns):
            calls.append(("iter_batches", batch_size, columns))
            yield _Batch()

    def fake_download(name, path, *, repo_type, revision):
        calls.append(("download", name, path, repo_type, revision))
        return "/cached/openmath.parquet"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr("pyarrow.parquet.ParquetFile", _ParquetFile)
    rows = module.load_openmath_rows(module.OPENMATH_REVISION, max_rows=1024)

    assert rows[0]["problem"] == "problem"
    assert calls == [
        (
            "download",
            "nvidia/OpenMathInstruct-2",
            "data/train_1M-00000-of-00003.parquet",
            "dataset",
            module.OPENMATH_REVISION,
        ),
        ("open", "/cached/openmath.parquet"),
        (
            "iter_batches",
            1024,
            ["problem", "expected_answer", "problem_source"],
        ),
        ("close",),
    ]


def test_openmath_never_materializes_the_upstream_split(monkeypatch):
    module = _dataset_module()
    calls = []

    def bounded_rows(revision, *, max_rows):
        calls.append((revision, max_rows))
        return iter([_row(f"problem-{index}", str(index)) for index in range(max_rows)])

    monkeypatch.setattr(module, "load_openmath_rows", bounded_rows)
    samples = list(OpenMathDatasetConfig(max_samples=64).build())
    assert len(samples) == 64
    assert calls == [(module.OPENMATH_REVISION, 1024)]


def test_openmath_config_rejects_nonpositive_sample_limits():
    with pytest.raises(ValueError):
        OpenMathDatasetConfig(max_samples=0)
    with pytest.raises(ValueError):
        OpenMathDatasetConfig(max_prompt_chars=0)


def test_openmath_recipe_combines_harder_data_strict_reward_and_preflight():
    from examples.rl.kimi_openmath16 import make_kimi_openmath16_config

    config = make_kimi_openmath16_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )

    assert config.environment.dataset == "titaninfra.config:OpenMathDatasetConfig"
    assert config.environment.dataset_kwargs["max_samples"] == 128
    assert config.environment.timeout_seconds is None
    assert config.generator.request_timeout_seconds is None
    assert config.generator.weight_request_timeout_seconds > 0
    assert config.rubric.fn == "titaninfra.rl.rubrics.math:boxed_math_reward"
    assert config.algorithm.group_size == 16
    assert config.algorithm.num_loss_chunks == 8
    assert config.algorithm.num_prompts_per_step == 2
    assert config.train.global_batch_size == 32
    assert config.train.steps == 32
    assert config.rollout.max_prompt_tokens == 2048
    assert config.rollout.max_response_tokens == 4096
    assert config.generator.max_tokens == 4096
    assert config.generator.max_model_len == 8192
    assert config.train.seq_len == 8192
    assert config.train.scheduler.min_lr_ratio == 1.0
    assert config.train.optimizer.lr == 1e-5
    assert config.rollout_test.sample_count == 16
    assert config.rollout_test.max_accuracy == 0.95
    assert config.rollout_test.max_truncation_rate == 0.2
    assert config.resources.device_ids == ("0", "1", "2", "3")
    assert config.resources.generator_gpus == 2
    assert config.resources.max_concurrent_rollouts == 32
    assert config.resources.max_concurrent_rollout_groups == 2
    assert config.train.logging.rl.record_rollouts is True
    assert config.train.logging.rl.weight_ulp_sample_size == 1024
    assert config.train.logging.rl.logprob_ulp is True
    assert config.evaluation.sample_count == 16
    assert config.evaluation.interval == 8
    assert config.evaluation.before_training is True
    assert config.evaluation.dataset == config.environment.dataset
    assert config.evaluation.dataset_kwargs["max_samples"] == 16


def _make_openmath16_config(**overrides):
    from examples.rl.kimi_openmath16 import make_kimi_openmath16_config

    kwargs = {"dump_folder": "/nonexistent/runs", "ckpt_subdir": "/nonexistent/ckpt"}
    kwargs.update(overrides)
    return make_kimi_openmath16_config(**kwargs)


def test_openmath_fixed_batch_reuses_one_small_set_per_update():
    config = _make_openmath16_config(fixed_batch=True)
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.algorithm.num_prompts_per_step == 16
    assert config.train.global_batch_size == 256
    assert config.environment.dataset_kwargs["max_samples"] == 16
    assert config.rollout_test.sample_count == 16
    assert config.evaluation.sample_count == 16

    stream = _make_openmath16_config()
    assert stream.environment.dataset_mode == "stream"
    assert stream.algorithm.num_prompts_per_step == 2
    assert stream.environment.dataset_kwargs["max_samples"] == 128


@pytest.mark.parametrize("fixed_batch", [False, True])
def test_openmath_recipe_can_select_disjoint_held_out_evaluation(fixed_batch):
    config = _make_openmath16_config(
        fixed_batch=fixed_batch,
        held_out_evaluation=True,
    )

    train_kwargs = config.environment.dataset_kwargs
    evaluation_kwargs = config.evaluation.dataset_kwargs
    assert evaluation_kwargs["seed"] == train_kwargs["seed"]
    assert evaluation_kwargs["scan_rows"] == train_kwargs["scan_rows"]
    assert evaluation_kwargs["offset"] == train_kwargs["max_samples"]
    assert config.evaluation.sample_count == evaluation_kwargs["max_samples"]

    train_fit = _make_openmath16_config(fixed_batch=fixed_batch)
    assert train_fit.evaluation.dataset_kwargs.get("offset", 0) == 0


def test_openmath_dataset_budget_has_empty_step_headroom():
    config = _make_openmath16_config()
    prompts = config.algorithm.num_prompts_per_step
    available_steps = config.environment.dataset_kwargs["max_samples"] // prompts
    assert available_steps >= (
        config.train.steps + config.schedule.max_consecutive_empty_steps
    )


def test_openmath_recipe_supports_serial_baseline_variant():
    config = _make_openmath16_config(
        max_prompt_tokens=1024,
        max_response_tokens=2048,
        max_model_len=4096,
        num_prompts_per_step=1,
        max_concurrent_rollout_groups=1,
    )

    assert config.train.global_batch_size == 16
    assert config.algorithm.num_prompts_per_step == 1
    assert config.resources.max_concurrent_rollouts == 16
    assert config.resources.max_concurrent_rollout_groups == 1


@pytest.mark.parametrize("bad_value", [True, 0, -1, 1.5, "2"])
def test_openmath_recipe_rejects_invalid_group_concurrency(bad_value):
    with pytest.raises(ValueError, match="num_prompts_per_step|max_concurrent_rollout_groups"):
        if bad_value in (1.5, "2"):
            _make_openmath16_config(max_concurrent_rollout_groups=bad_value)
        else:
            _make_openmath16_config(num_prompts_per_step=bad_value)


def test_openmath_recipe_custom_budgets_and_lr_are_reproducible():
    first = _make_openmath16_config(
        max_response_tokens=512,
        max_prompt_tokens=256,
        max_model_len=1024,
        min_lr_ratio=0.5,
        lr=5e-6,
        rollout_timeout_seconds=300,
        num_loss_chunks=4,
    )
    second = _make_openmath16_config(
        max_response_tokens=512,
        max_prompt_tokens=256,
        max_model_len=1024,
        min_lr_ratio=0.5,
        lr=5e-6,
        rollout_timeout_seconds=300,
        num_loss_chunks=4,
    )

    assert first == second
    assert first.rollout.max_prompt_tokens == 256
    assert first.rollout.max_response_tokens == 512
    assert first.generator.max_tokens == 512
    assert first.generator.max_model_len == 1024
    assert first.train.seq_len == 1024
    assert first.train.scheduler.min_lr_ratio == 0.5
    assert first.train.optimizer.lr == 5e-6
    assert first.environment.timeout_seconds == 300.0
    assert first.generator.request_timeout_seconds == 300.0
    # Untouched recipe invariants: model/optimizer, group16 batch, steps,
    # reward thresholds and dataset stay exactly the base values.
    assert first.algorithm.group_size == 16
    assert first.algorithm.num_loss_chunks == 4
    assert first.train.global_batch_size == 32
    assert first.train.steps == 32
    assert first.train.optimizer.name == second.train.optimizer.name
    assert first.train.optimizer.lr == second.train.optimizer.lr
    assert first.environment.dataset_kwargs["max_samples"] == 128
    assert first.rollout_test.sample_count == 16
    assert first.rollout_test.max_accuracy == 0.95


def test_openmath_recipe_accepts_exact_context_budget():
    config = _make_openmath16_config(
        max_prompt_tokens=1024, max_response_tokens=2048, max_model_len=3072
    )
    assert config.generator.max_model_len == 3072
    assert config.train.seq_len == 3072


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_prompt_tokens": 1024, "max_response_tokens": 2048, "max_model_len": 3071},
        {"max_prompt_tokens": 4096, "max_response_tokens": 1, "max_model_len": 4096},
        {"max_prompt_tokens": 1, "max_response_tokens": 4096, "max_model_len": 4096},
    ],
)
def test_openmath_recipe_rejects_context_budget_overrun(overrides):
    with pytest.raises(ValueError, match="max_model_len"):
        _make_openmath16_config(**overrides)


@pytest.mark.parametrize("bad_value", [True, False, 0, -1, 1.5, "2048", 2048.0])
def test_openmath_recipe_rejects_non_strict_max_response_tokens(bad_value):
    with pytest.raises(ValueError, match="max_response_tokens"):
        _make_openmath16_config(max_response_tokens=bad_value)


@pytest.mark.parametrize("bad_value", [True, False, 0, -1, 1.5, "1024", 1024.0])
def test_openmath_recipe_rejects_non_strict_max_prompt_tokens(bad_value):
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        _make_openmath16_config(max_prompt_tokens=bad_value)


@pytest.mark.parametrize("bad_value", [True, False, 0, -1, 1.5, "4096", 4096.0])
def test_openmath_recipe_rejects_non_strict_max_model_len(bad_value):
    with pytest.raises(ValueError, match="max_model_len"):
        _make_openmath16_config(max_model_len=bad_value)


@pytest.mark.parametrize(
    "bad_value", [True, False, float("nan"), float("inf"), float("-inf"), -0.1, 1.1, "1.0"]
)
def test_openmath_recipe_rejects_invalid_min_lr_ratio(bad_value):
    with pytest.raises(ValueError, match="min_lr_ratio"):
        _make_openmath16_config(min_lr_ratio=bad_value)


@pytest.mark.parametrize(
    "bad_value", [True, 0, -1, float("nan"), float("inf"), float("-inf"), "2e-6"]
)
def test_openmath_recipe_rejects_invalid_lr(bad_value):
    with pytest.raises(ValueError, match="lr"):
        _make_openmath16_config(lr=bad_value)


@pytest.mark.parametrize(
    "bad_value", [True, 0, -1, float("nan"), float("inf"), float("-inf"), "600"]
)
def test_openmath_recipe_rejects_invalid_rollout_timeout(bad_value):
    with pytest.raises(ValueError, match="rollout_timeout_seconds"):
        _make_openmath16_config(rollout_timeout_seconds=bad_value)


def test_openmath_recipe_accepts_integer_min_lr_ratio():
    config = _make_openmath16_config(min_lr_ratio=1)
    assert config.train.scheduler.min_lr_ratio == 1.0
    assert config.train.scheduler.name == "cosine"


def test_openmath_recipe_opts_into_four_gpu_colocated_rollout_explicitly():
    default = _make_openmath16_config()
    config = _make_openmath16_config(
        resources=ColocatedGPUConfig(gpus=4, trainer_gpus=2, shared_gpu_memory_utilization=0.4),
    )

    assert default.resources.generator_gpus == 2
    assert isinstance(default.resources, DisjointGPUConfig)
    assert default.physical_schedule is ScheduleMode.STATIC_DISJOINT
    assert default.generator_for_replica().enable_sleep_mode is False
    assert config.resources.trainer_gpus == 2
    assert config.resources.generator_gpus == 4
    assert isinstance(config.resources, ColocatedGPUConfig)
    assert config.resources.shared_gpu_memory_utilization == 0.4
    assert config.physical_schedule is ScheduleMode.COLOCATED_SLEEP
    engines = [config.generator_for_replica(i) for i in range(4)]
    assert [e.gpu_memory_utilization for e in engines] == [0.4, 0.4, 0.85, 0.85]
    assert all(e.enable_sleep_mode and e.sleep_level == 1 for e in engines)


def test_openmath_recipe_trainer_gpus_default_stays_two():
    config = _make_openmath16_config()

    assert config.resources.trainer_gpus == 2
    assert config.resources.dedicated_gpu_memory_utilization == 0.85
    assert config.model.ep == 2
    assert config.model.dp_shard == -1
    assert config.model.tp == 1
    assert config.model.pp == 1
    assert config.model.cp == 1


def test_openmath_recipe_supports_four_trainer_ranks_on_the_same_four_cards():
    config = _make_openmath16_config(
        resources=ColocatedGPUConfig(gpus=4, shared_gpu_memory_utilization=0.4),
    )

    # The real 4+4 recipe: four trainer ranks time-multiplex the same four
    # cards with the four vLLM replicas (pause -> hibernate -> train -> wake).
    assert config.resources.trainer_gpus == 4
    assert config.model.ep == 4
    assert config.model.dp_shard == -1
    assert config.model.tp == 1
    assert config.model.pp == 1
    assert config.model.cp == 1
    assert config.resources.generator_gpus == 4
    assert isinstance(config.resources, ColocatedGPUConfig)
    assert config.resources.shared_gpu_memory_utilization == 0.4
    assert config.resources.device_ids == ("0", "1", "2", "3")
    assert config.physical_schedule is ScheduleMode.COLOCATED_SLEEP
    assert config.generator_for_replica().enable_sleep_mode is True
    assert config.generator_for_replica().sleep_level == 1
    # Everything else about the bounded recipe is untouched: 16-sibling
    # batch, two prompts per update, 32 updates, 8 loss chunks.
    assert config.algorithm.group_size == 16
    assert config.algorithm.num_prompts_per_step == 2
    assert config.train.global_batch_size == 32
    assert config.train.steps == 32
    assert config.algorithm.num_loss_chunks == 8
    assert config.resources.max_concurrent_rollouts == 32


@pytest.mark.parametrize(
    "bad_value", [True, False, 0, 1, 3, 5, -2, 2.0, 4.0, "4", None]
)
def test_openmath_recipe_rejects_invalid_trainer_gpus(bad_value):
    with pytest.raises(ValueError, match="trainer_gpus"):
        _make_openmath16_config(resources=ColocatedGPUConfig(gpus=4, trainer_gpus=bad_value))


def test_openmath_recipe_requires_colocated_generators_for_four_trainer_cards():
    # Four trainer ranks occupy all four pinned cards, so the only phase-1
    # 4-trainer topology is 4+4 co-located; a disjoint 4+2 run would need six
    # cards and is rejected loudly instead of failing at mesh plan time.
    with pytest.raises(ValueError, match="OpenMath16 requires four GPUs"):
        _make_openmath16_config(resources=DisjointGPUConfig(trainer_gpus=4, generator_gpus=2))
