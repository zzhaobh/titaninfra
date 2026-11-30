"""Offline contract for the real Kimi SQuAD recipe and its fixed smoke row."""

from __future__ import annotations

import pytest

from examples.rl import kimi_math
from titaninfra.rl.datasets import squad
from titaninfra.rl.datasets.squad import SQUAD_REVISION
from titaninfra.rl.types import Sample

_SAMPLE_ID = "56e7b45837bdd419002c43ad"
_DUMP_FOLDER = "./test_outputs/rl_kimi_qa"
_CKPT_SUBDIR = "test_checkpoints/rl_kimi_qa"


def _config(**overrides):
    from examples.rl.kimi_qa import make_kimi_qa_config

    kwargs = {"dump_folder": _DUMP_FOLDER, "ckpt_subdir": _CKPT_SUBDIR}
    kwargs.update(overrides)
    return make_kimi_qa_config(**kwargs)


def test_qa_recipe_changes_only_environment_and_rubric():
    config = _config(smoke_sample_id=_SAMPLE_ID)
    math = kimi_math.make_kimi_math_config(
        dump_folder=_DUMP_FOLDER,
        ckpt_subdir=_CKPT_SUBDIR,
        smoke_sample_id=kimi_math.SMOKE_SAMPLE_ID,
    )

    assert config.model == math.model
    assert config.train == math.train
    assert config.algorithm == math.algorithm
    assert config.rollout == math.rollout
    assert config.resources == math.resources
    assert config.generator == math.generator
    assert config.weights == math.weights
    assert config.schedule == math.schedule
    assert config.stability == math.stability
    assert config.environment.dataset == "examples.rl.kimi_qa:smoke_dataset"
    assert config.environment.rollout_fn == "examples.rl.qa_env:rollout"
    assert config.environment.dataset_kwargs == {"sample_id": _SAMPLE_ID, "repeat": 16}
    assert config.rubric.fn == "examples.rl.qa_env:reward"


def test_qa_recipe_default_uses_pinned_short_squad_train_config():
    environment = _config().environment

    assert environment.dataset == "titaninfra.rl.datasets.squad:SQuADDataset.Config"
    assert environment.dataset_kwargs == {
        "split": "train",
        "revision": SQUAD_REVISION,
        "seed": 0,
        "max_samples": 4,
        "max_prompt_chars": 512,
    }
    assert environment.rollout_fn == "examples.rl.qa_env:rollout"
    assert environment.max_turns == 1


def test_qa_recipe_rejects_invalid_smoke_sample_id():
    with pytest.raises(ValueError, match="smoke_sample_id"):
        _config(smoke_sample_id="")


def _row(sample_id: str = _SAMPLE_ID, answer: str = "ESPN") -> dict:
    return {
        "id": sample_id,
        "context": "ArenaBowl XXVII was broadcast on ESPN.",
        "question": "On what channel could one watch ArenaBowl XXVII live?",
        "answers": {"text": [answer]},
    }


def test_qa_smoke_dataset_uses_fixed_train_revision_and_fresh_copies(monkeypatch):
    from examples.rl import kimi_qa

    calls = []

    def fake_load_rows(split, revision):
        calls.append((split, revision))
        return [_row("other-row", "other"), _row()]

    monkeypatch.setattr(squad, "load_squad_rows", fake_load_rows)
    samples = list(kimi_qa.smoke_dataset(sample_id=_SAMPLE_ID, repeat=2))

    assert calls == [("train", SQUAD_REVISION)]
    assert len(samples) == 2
    assert len({id(sample) for sample in samples}) == 2
    for sample in samples:
        assert isinstance(sample, Sample)
        assert sample.sample_id == _SAMPLE_ID
        assert sample.metadata["references"] == ["ESPN"]
        assert sample.metadata["source"] == "rajpurkar/squad"
        assert sample.metadata["revision"] == SQUAD_REVISION
        assert sample.metadata["split"] == "train"


def test_qa_smoke_dataset_unknown_id_and_invalid_repeat_fail_loud(monkeypatch):
    from examples.rl import kimi_qa

    monkeypatch.setattr(squad, "load_squad_rows", lambda split, revision: [_row()])
    with pytest.raises(ValueError, match="smoke sample"):
        list(kimi_qa.smoke_dataset(sample_id="missing", repeat=1))
    with pytest.raises(ValueError, match="repeat"):
        list(kimi_qa.smoke_dataset(sample_id=_SAMPLE_ID, repeat=0))
    with pytest.raises(ValueError, match="repeat"):
        list(kimi_qa.smoke_dataset(sample_id=_SAMPLE_ID, repeat=True))
