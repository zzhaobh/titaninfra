"""RED tests for the pinned-revision GSM8K / SQuAD data loaders (plan Task 6).

These tests pin the production interface that
``titaninfra/rl/datasets/gsm8k.py`` and ``titaninfra/rl/datasets/squad.py``
must implement:

- ``GSM8K_REVISION`` / ``SQUAD_REVISION`` module constants hold the verified
  ``main`` branch HEAD of ``openai/gsm8k`` / ``rajpurkar/squad`` (evidence:
  queried 2026-11-28 through the HF Hub API; huggingface.co was unreachable
  from this host, so the identical mirror ``hf-mirror.com`` answered.
  ``/api/datasets/{id}`` ``sha`` agrees with ``/refs`` ``targetCommit`` for
  ``refs/heads/main`` — GSM8K also has a ``script`` branch and a
  ``refs/convert/parquet`` ref, neither of which may be pinned).
- ``load_gsm8k_rows(split, revision)`` / ``load_squad_rows(split, revision)``
  are the only network seams; tests monkeypatch them with offline rows and
  never assert on the network.
- ``GSM8KDataset.Config`` / ``SQuADDataset.Config`` mirror
  ``ArithmeticDataset.Config``: frozen Pydantic models with ``extra="forbid"``
  and a ``build() -> Iterator[Sample]``. Split is ``Literal["train",
  "validation"]`` — the GSM8K ``test`` split and SQuAD validation must never
  feed training (design §5.3 data rules 1-2).
- Row conversion reuses the pure ``gsm8k_sample`` / a new pure
  ``squad_sample``: the input mapping is never mutated, a GSM8K row without a
  ``####`` final answer and a SQuAD row without reference answers raise
  ``ValueError``, and SQuAD keeps every reference text. Overlong prompts are
  filtered out deterministically by ``max_prompt_chars``; the built samples
  carry ``source`` / ``revision`` / ``split`` provenance in metadata.
"""

from __future__ import annotations

import copy

import pytest

from titaninfra.rl.datasets import gsm8k, squad
from titaninfra.rl.datasets.arithmetic import gsm8k_sample
from titaninfra.rl.types import Sample

# Verified 2026-11-28 via the HF Hub API (hf-mirror.com mirror answering for
# huggingface.co; /api/datasets/{id} sha == /refs main targetCommit).
GSM8K_MAIN_SHA = "740312add88f781978c0658806c59bc2815b9866"
SQUAD_MAIN_SHA = "7b6d24c440a36b6815f21b70d25016731768db1f"


def _gsm8k_row(question: str, answer: str, row_id: str = "row-1") -> dict:
    return {"id": row_id, "question": question, "answer": answer}


def _gsm8k_rows(*rows: dict) -> list[dict]:
    return list(rows)


_GSM8K_TRAIN_ROWS = _gsm8k_rows(
    _gsm8k_row("Natalia sold 48 clips in April and half as many in May.", "48/2=24.\n#### 72", "gsm8k-train-1"),
    _gsm8k_row("A robe takes 2 bolts of fabric.", "2*3=6.\n#### 6", "gsm8k-train-2"),
    _gsm8k_row("Josh buys 3 houses.", "3*2=6.\n#### 6", "gsm8k-train-3"),
)

_GSM8K_VALIDATION_ROWS = _gsm8k_rows(
    _gsm8k_row("Validation only question.", "1+1=2.\n#### 2", "gsm8k-val-1"),
)


def _squad_row(context: str, question: str, texts: list[str], row_id: str = "sq-1") -> dict:
    return {
        "id": row_id,
        "context": context,
        "question": question,
        "answers": {"text": texts, "answer_start": [0 for _ in texts]},
    }


_SQUAD_TRAIN_ROWS = [
    _squad_row("Paris is the capital of France.", "What is the capital of France?", ["Paris", "City of Paris"], "squad-train-1"),
    _squad_row("The cat sat on the mat.", "Where did the cat sit?", ["on the mat", "the mat"], "squad-train-2"),
]

_SQUAD_VALIDATION_ROWS = [
    _squad_row("Validation context only.", "Validation question?", ["validation answer"], "squad-val-1"),
]


def _install_fake_rows(monkeypatch, module, loader_name: str, rows_by_split: dict[str, list[dict]]) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake_load_rows(split: str, revision: str) -> list[dict]:
        calls.append((split, revision))
        return copy.deepcopy(rows_by_split[split])

    monkeypatch.setattr(module, loader_name, fake_load_rows)
    return calls


# ---------------------------------------------------------------------------
# Pinned revisions and split isolation (GSM8K)
# ---------------------------------------------------------------------------


def test_gsm8k_revision_is_pinned_to_verified_main_head():
    assert gsm8k.GSM8K_DATASET == "openai/gsm8k"
    assert gsm8k.GSM8K_REVISION == GSM8K_MAIN_SHA
    assert len(gsm8k.GSM8K_REVISION) == 40


def test_gsm8k_config_defaults_to_pinned_revision_and_forbids_unknown_fields():
    cfg = gsm8k.GSM8KDataset.Config(split="train")
    assert cfg.revision == GSM8K_MAIN_SHA
    assert cfg.split == "train"
    with pytest.raises(ValueError):
        gsm8k.GSM8KDataset.Config(split="train", unknown=True)


def test_gsm8k_rejects_test_split():
    with pytest.raises(ValueError):
        gsm8k.GSM8KDataset.Config(split="test")


def test_gsm8k_build_loads_with_pinned_revision_and_records_provenance(monkeypatch):
    calls = _install_fake_rows(monkeypatch, gsm8k, "load_gsm8k_rows", {"train": _GSM8K_TRAIN_ROWS})
    samples = list(gsm8k.GSM8KDataset.Config(split="train").build())
    assert calls == [("train", GSM8K_MAIN_SHA)]
    assert [s.sample_id for s in samples] == ["gsm8k-train-1", "gsm8k-train-2", "gsm8k-train-3"]
    for sample in samples:
        assert sample.metadata["source"] == "openai/gsm8k"
        assert sample.metadata["revision"] == GSM8K_MAIN_SHA
        assert sample.metadata["split"] == "train"
        assert sample.metadata["expected"]
        assert sample.metadata["answer"] == sample.metadata["expected"]


def test_gsm8k_train_and_validation_builds_are_isolated(monkeypatch):
    _install_fake_rows(
        monkeypatch,
        gsm8k,
        "load_gsm8k_rows",
        {"train": _GSM8K_TRAIN_ROWS, "validation": _GSM8K_VALIDATION_ROWS},
    )
    train_ids = {s.sample_id for s in gsm8k.GSM8KDataset.Config(split="train").build()}
    val_ids = {s.sample_id for s in gsm8k.GSM8KDataset.Config(split="validation").build()}
    assert train_ids == {"gsm8k-train-1", "gsm8k-train-2", "gsm8k-train-3"}
    assert val_ids == {"gsm8k-val-1"}
    assert train_ids.isdisjoint(val_ids)


def test_gsm8k_custom_revision_is_forwarded_to_loader(monkeypatch):
    calls = _install_fake_rows(monkeypatch, gsm8k, "load_gsm8k_rows", {"train": _GSM8K_TRAIN_ROWS})
    list(gsm8k.GSM8KDataset.Config(split="train", revision="abc123").build())
    assert calls == [("train", "abc123")]


def test_gsm8k_missing_final_answer_raises(monkeypatch):
    bad_rows = [_gsm8k_row("no final marker here", "work without marker", "bad-1")]
    _install_fake_rows(monkeypatch, gsm8k, "load_gsm8k_rows", {"train": bad_rows})
    with pytest.raises(ValueError, match="####"):
        list(gsm8k.GSM8KDataset.Config(split="train").build())


def test_gsm8k_filters_overlong_questions(monkeypatch):
    rows = [
        _gsm8k_row("short", "1+1=2.\n#### 2", "ok-1"),
        _gsm8k_row("x" * 100, "2+2=4.\n#### 4", "long-1"),
    ]
    _install_fake_rows(monkeypatch, gsm8k, "load_gsm8k_rows", {"train": rows})
    samples = list(gsm8k.GSM8KDataset.Config(split="train", max_prompt_chars=10).build())
    assert [s.sample_id for s in samples] == ["ok-1"]


def test_gsm8k_seed_selects_deterministic_subset(monkeypatch):
    rows = [_gsm8k_row(f"q{i}", f"{i}+{i}={2*i}.\n#### {2*i}", f"id-{i}") for i in range(8)]
    _install_fake_rows(monkeypatch, gsm8k, "load_gsm8k_rows", {"train": rows})
    cfg = gsm8k.GSM8KDataset.Config(split="train", max_samples=3, seed=11)
    first = [s.sample_id for s in cfg.build()]
    second = [s.sample_id for s in cfg.build()]
    assert first == second
    assert len(first) == 3
    other = [s.sample_id for s in gsm8k.GSM8KDataset.Config(split="train", max_samples=3, seed=23).build()]
    assert other != first


def test_gsm8k_sample_does_not_mutate_input_row():
    row = _gsm8k_row("question text", "reasoning\n#### 42", "row-9")
    snapshot = copy.deepcopy(row)
    gsm8k_sample(row)
    assert row == snapshot


# ---------------------------------------------------------------------------
# Pinned revisions and split isolation (SQuAD)
# ---------------------------------------------------------------------------


def test_squad_revision_is_pinned_to_verified_main_head():
    assert squad.SQUAD_DATASET == "rajpurkar/squad"
    assert squad.SQUAD_REVISION == SQUAD_MAIN_SHA
    assert len(squad.SQUAD_REVISION) == 40


def test_squad_config_defaults_to_pinned_revision_and_forbids_unknown_fields():
    cfg = squad.SQuADDataset.Config(split="validation")
    assert cfg.revision == SQUAD_MAIN_SHA
    with pytest.raises(ValueError):
        squad.SQuADDataset.Config(split="validation", unknown=True)


def test_squad_rejects_test_split():
    with pytest.raises(ValueError):
        squad.SQuADDataset.Config(split="test")


@pytest.mark.parametrize(
    ("split", "rows"),
    [("train", _SQUAD_TRAIN_ROWS), ("validation", _SQUAD_VALIDATION_ROWS)],
)
def test_squad_loads_requested_split_from_pinned_offline_snapshot(tmp_path, monkeypatch, split, rows):
    datasets = pytest.importorskip("datasets")
    hub_constants = pytest.importorskip("huggingface_hub.constants")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_OFFLINE", True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "datasets")

    data_dir = tmp_path / "datasets--rajpurkar--squad" / "snapshots" / SQUAD_MAIN_SHA / "plain_text"
    data_dir.mkdir(parents=True)
    for index, row in reversed(list(enumerate(rows))):
        shard = data_dir / f"{split}-{index:05d}-of-{len(rows):05d}.parquet"
        parquet.write_table(arrow.Table.from_pylist([row]), shard)

    samples = list(squad.SQuADDataset.Config(split=split).build())
    assert [sample.sample_id for sample in samples] == [row["id"] for row in rows]
    assert [sample.metadata["references"] for sample in samples] == [row["answers"]["text"] for row in rows]
    assert all(
        sample.metadata["split"] == split and sample.metadata["revision"] == SQUAD_MAIN_SHA for sample in samples
    )


def test_squad_sample_builds_multi_reference_extractive_qa():
    row = _squad_row("Paris is the capital of France.", "What is the capital?", ["Paris", "City of Paris"], "sq-9")
    sample = squad.squad_sample(row)
    assert isinstance(sample, Sample)
    assert sample.messages[0]["role"] == "user"
    assert sample.messages[0]["content"] == "Paris is the capital of France.\n\nWhat is the capital?"
    assert sample.metadata["references"] == ["Paris", "City of Paris"]
    assert sample.sample_id == "sq-9"
    # Deterministic id when the row carries none.
    del row["id"]
    assert squad.squad_sample(row).sample_id == squad.squad_sample(row).sample_id


def test_squad_sample_requires_reference_answers():
    with pytest.raises(ValueError, match="reference"):
        squad.squad_sample(_squad_row("ctx", "q?", [], "sq-empty"))


def test_squad_build_is_split_isolated_and_filters_overlong_context(monkeypatch):
    rows = {
        "train": _SQUAD_TRAIN_ROWS + [_squad_row("y" * 100, "long?", ["long answer"], "squad-long-1")],
        "validation": _SQUAD_VALIDATION_ROWS,
    }
    _install_fake_rows(monkeypatch, squad, "load_squad_rows", rows)
    train = list(squad.SQuADDataset.Config(split="train", max_prompt_chars=70).build())
    val = list(squad.SQuADDataset.Config(split="validation", max_prompt_chars=70).build())
    assert {s.sample_id for s in train} == {"squad-train-1", "squad-train-2"}
    assert {s.sample_id for s in val} == {"squad-val-1"}
    assert all(s.metadata["split"] == "train" for s in train)
    assert all(s.metadata["revision"] == SQUAD_MAIN_SHA for s in train + val)


def test_squad_build_raises_on_row_without_references(monkeypatch):
    rows = {"train": [_squad_row("ctx", "q?", ["a"], "ok-1"), _squad_row("ctx2", "q2?", [], "bad-1")]}
    _install_fake_rows(monkeypatch, squad, "load_squad_rows", rows)
    with pytest.raises(ValueError, match="reference"):
        list(squad.SQuADDataset.Config(split="train").build())


def test_squad_sample_does_not_mutate_input_row():
    row = _squad_row("context text", "question?", ["answer one", "answer two"], "sq-11")
    snapshot = copy.deepcopy(row)
    squad.squad_sample(row)
    assert row == snapshot


def test_squad_untrusted_answer_text_is_inert_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "pwned"
    evil = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
    row = _squad_row("ctx", "q?", [evil], "sq-evil")
    sample = squad.squad_sample(row)
    assert sample.metadata["references"] == [evil]
    assert not marker.exists()
