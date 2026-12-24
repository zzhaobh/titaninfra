"""GSM8K calculator-annotation data and its two-turn recipe contract."""

from __future__ import annotations

import copy

import pytest

from titaninfra.config import GSM8KToolDatasetConfig
from titaninfra.rl.types import Sample


def _row(question: str, solution: str, final: str) -> dict:
    return {"question": question, "answer": f"{solution}\n#### {final}"}


def _rows():
    return [
        _row("one third", "Use 1/3 = <<1/3=0.3333333333333333>>.", "0.3333333333333333"),
        _row("integer", "Use 2+2 = <<2+2=4>>.", "4"),
        _row("two steps", "2+2=<<2+2=4>> then 4+1=<<4+1=5>>", "5"),
        _row("mismatch", "2+2=<<2+2=4>>", "5"),
        _row("unsafe", "Call <<__import__('os')=x>>", "x"),
    ]


def _adapter_module():
    from titaninfra.rl.datasets import gsm8k_tool

    return gsm8k_tool


def test_gsm8k_tool_adapter_extracts_only_single_final_calculator_annotations(monkeypatch):
    module = _adapter_module()
    calls = []

    def fake_load(split, revision):
        calls.append((split, revision))
        return copy.deepcopy(_rows())

    monkeypatch.setattr(module, "load_gsm8k_rows", fake_load)
    samples = list(
        GSM8KToolDatasetConfig(split="train", max_samples=2).build()
    )

    assert len(samples) == 2
    assert {sample.metadata["expression"] for sample in samples} == {"1/3", "2+2"}
    fractional = next(sample for sample in samples if sample.metadata["expression"] == "1/3")
    assert fractional.metadata["annotation_result"] == "0.3333333333333333"
    assert fractional.metadata["answer"] == "0.3333333333333333"
    for sample in samples:
        assert sample.metadata["source"] == "openai/gsm8k"
        assert sample.metadata["split"] == "train"
        assert sample.metadata["revision"] == module.GSM8K_REVISION
    assert fractional.messages == ({"role": "user", "content": "one third"},)
    assert calls == [("train", module.GSM8K_REVISION)]


def test_gsm8k_tool_adapter_can_require_non_integer_results(monkeypatch):
    module = _adapter_module()
    monkeypatch.setattr(
        module,
        "load_gsm8k_rows",
        lambda split, revision: copy.deepcopy(_rows()),
    )

    sample = list(
        GSM8KToolDatasetConfig(
            split="train",
            max_samples=1,
            require_non_integer=True,
        ).build()
    )[0]

    assert sample.sample_id.startswith("gsm8k-")
    assert sample.metadata["expression"] == "1/3"


def test_gsm8k_annotation_target_does_not_confuse_intermediate_and_final_answers(monkeypatch):
    module = _adapter_module()
    monkeypatch.setattr(
        module,
        "load_gsm8k_rows",
        lambda split, revision: [
            _row(
                "intermediate",
                "1/3=<<1/3=0.3333333333333333>> then round <<0.3333333333333333=0>>",
                "0",
            )
        ],
    )

    sample = list(
        GSM8KToolDatasetConfig(
            split="train",
            max_samples=1,
            target="annotation",
            require_non_integer=True,
        ).build()
    )[0]

    assert sample.metadata["answer"] == "0.3333333333333333"
    assert sample.metadata["expected"] == "0.3333333333333333"
    assert sample.metadata["original_answer"] == "0"
    assert sample.metadata["target"] == "annotation"


def test_gsm8k_tool_adapter_fails_loud_when_not_enough_usable_rows(monkeypatch):
    module = _adapter_module()
    monkeypatch.setattr(module, "load_gsm8k_rows", lambda split, revision: [])
    with pytest.raises(RuntimeError, match="usable"):
        list(GSM8KToolDatasetConfig(split="train", max_samples=2).build())


def test_gsm8k_recipe_reuses_calculator_environment_and_wraps_downloaded_questions(
    monkeypatch,
):
    from examples.rl import kimi_gsm8k_tool, kimi_tool_math

    raw = Sample(
        sample_id="gsm8k-one-third",
        messages=({"role": "user", "content": "Compute 1/3."},),
        metadata={
            "answer": "0.3333333333333333",
            "expected": "0.3333333333333333",
            "expression": "1/3",
        },
    )

    def build(config):
        assert config.split == "train" and config.max_samples == 2
        assert config.seed == kimi_gsm8k_tool.TASK_PAIR.dataset_seed
        assert config.target == "annotation" and config.require_non_integer
        return iter([raw])

    monkeypatch.setattr(GSM8KToolDatasetConfig, "build", build)

    samples = list(kimi_gsm8k_tool.gsm8k_tool_dataset())
    assert len(samples) == 1
    expected_question = (
        "Compute 1/3.\n\nYour task is only to evaluate this annotated intermediate "
        "expression: 1/3. Do not answer the original question."
    )
    assert samples[0].messages == kimi_tool_math.tool_math_messages(expected_question)
    assert samples[0].metadata == raw.metadata

    config = kimi_gsm8k_tool.make_kimi_gsm8k_tool_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )
    assert config.environment.dataset == "examples.rl.kimi_gsm8k_tool:gsm8k_tool_dataset"
    assert config.environment.factory == "examples.rl.kimi_tool_math:make_environment"
    assert config.environment.dataset_mode == "fixed_batch"
    assert config.rubric.fn == "examples.rl.math_env:reward"
    assert config.algorithm.group_size == 8
    assert config.algorithm.num_prompts_per_step == 2
    assert config.train.global_batch_size == 16
    assert config.train.steps == 2
    assert config.algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True
