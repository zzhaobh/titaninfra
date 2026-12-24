"""Deterministic reward and data tests for the arithmetic dataset."""

from titaninfra.config import ArithmeticDatasetConfig
from titaninfra.rl.datasets.arithmetic import gsm8k_sample
from titaninfra.rl.types import Sample


def test_arithmetic_is_reproducible_and_exact():
    cfg = ArithmeticDatasetConfig(seed=7, num_samples=16, max_value=20, num_steps=2)
    a = list(cfg.build())
    b = list(cfg.build())
    assert a == b
    assert len(a) == 16
    assert all(sample.metadata["answer"] == sample.metadata["expected"] for sample in a)


def test_arithmetic_seed_changes_dataset():
    a = list(ArithmeticDatasetConfig(seed=1, num_samples=8, max_value=10, num_steps=2).build())
    b = list(ArithmeticDatasetConfig(seed=2, num_samples=8, max_value=10, num_steps=2).build())
    assert a != b


def test_arithmetic_uses_parenthesized_integer_expressions():
    cfg = ArithmeticDatasetConfig(seed=3, num_samples=32, max_value=30, num_steps=2)
    for sample in cfg.build():
        text = sample.messages[0]["content"]
        assert "(" in text and ")" in text
        expected = sample.metadata["expected"]
        assert expected.lstrip("-").isdigit()


def test_arithmetic_large_sample_has_unique_deterministic_prompts():
    config = ArithmeticDatasetConfig(seed=0, num_samples=128, max_value=20, num_steps=2)
    first = list(config.build())
    second = list(config.build())
    assert first == second
    assert len({sample.messages[0]["content"] for sample in first}) == 128


def test_arithmetic_fails_loud_when_the_prompt_space_is_exhausted():
    import pytest

    with pytest.raises(RuntimeError, match="unique"):
        list(ArithmeticDatasetConfig(seed=0, num_samples=8, max_value=1, num_steps=1).build())


def test_arithmetic_config_rejects_invalid_values():
    import pytest

    with pytest.raises(ValueError):
        ArithmeticDatasetConfig(seed=1, num_samples=0, max_value=10, num_steps=2)
    with pytest.raises(ValueError):
        ArithmeticDatasetConfig(seed=1, num_samples=4, max_value=0, num_steps=2)
    with pytest.raises(ValueError):
        ArithmeticDatasetConfig(seed=1, num_samples=4, max_value=10, num_steps=0)
    with pytest.raises(ValueError):
        ArithmeticDatasetConfig(seed=1, num_samples=4, max_value=10, num_steps=2, unknown=True)


def test_gsm8k_sample_is_pure_conversion():
    row = {
        "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether in April and May?",
        "answer": "Natalia sold 48/2 = <<24>>24 clips in May.\nNatalia sold 48+24 = <<72>>72 clips altogether.\n#### 72",
    }
    sample = gsm8k_sample(row)
    assert isinstance(sample, Sample)
    assert sample.sample_id
    assert sample.messages[0]["content"] == row["question"]
    assert sample.metadata["expected"] == "72"
    assert sample.metadata["answer"] == "72"
    assert row["answer"].endswith("#### 72")


def test_gsm8k_sample_strips_thousands_separators():
    row = {"question": "q", "answer": "work\n#### 1,200"}
    sample = gsm8k_sample(row)
    assert sample.metadata["expected"] == "1200"


def test_gsm8k_sample_ignores_trailing_prose_after_final_value():
    row = {"question": "q", "answer": "work\n#### 72 clips altogether"}
    sample = gsm8k_sample(row)
    assert sample.metadata["expected"] == "72"


def test_gsm8k_sample_requires_final_answer():
    import pytest

    with pytest.raises(ValueError, match="####"):
        gsm8k_sample({"question": "q", "answer": "no final marker"})
