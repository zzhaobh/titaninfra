"""Final weight exports follow a successful, complete Grain update."""

from types import SimpleNamespace

import pytest

from tests.conftest import make_test_train_config
from titaninfra.checkpointing.grain import Transaction
from titaninfra.data.grain_workers import Group


def test_model_only_dcp_round_trip_keeps_last_training_parent(tmp_path, monkeypatch):
    import sys
    from contextlib import ExitStack

    import torch
    import torch.distributed.checkpoint as dcp

    monkeypatch.setitem(sys.modules, "titaninfra.data.token_dataloader", None)
    from tests.grain_train_support import recipe
    from tests.test_grain_loader import config
    from tests.test_grain_migration import _advance, _trainer
    from tests.test_grain_plan import stream
    from tests.test_grain_resume import setup
    from titaninfra.checkpointing import grain

    root = tmp_path / "run"
    source = stream(tmp_path, [c * 897 for c in "abcdefg"], pack_strategy="no_pack")
    cfg = config(source.config, steps=2, global_batch_size=2, seed=9176)
    with ExitStack() as stack:
        trainer = _trainer(stack, root, cfg, model_only=True)
        manager = trainer.engine.checkpointer
        _advance(trainer)
        assert manager.save(1)
        periodic = root / "checkpoints/step-1"
        before = grain.verify(periodic, full=True)
        with pytest.raises(ValueError, match="horizon"):
            manager.save(1, last_step=True)
        assert not (periodic.parent / "exports").exists()
        final = _advance(trainer)
        assert manager.save(2, last_step=True)
        export = periodic.parent / "exports/step-2"
        assert grain.latest(periodic.parent) == periodic and grain.verify(periodic, full=True) == before
        assert trainer.transaction._commit_parent.path == periodic
        seed = grain.select(recipe(initial_load_model_only=True), setup(tmp_path / "init", export))
        assert seed.path == export and seed.model_only and seed.seed_seal and not seed.info
        seed.verify(export)
        keys = grain.extents(export)
        assert set(keys) == {"weight"} and keys["weight"].properties.dtype == torch.bfloat16
        weights = {"weight": torch.empty_like(final["weight"], dtype=torch.bfloat16)}
        dcp.load(weights, checkpoint_id=export, no_dist=True)
        assert torch.equal(weights["weight"], final["weight"].bfloat16())
        with pytest.raises(FileExistsError):
            manager.save(2, last_step=True)
        with next(export.glob("*.distcp")).open("ab") as f:
            f.write(b"corrupt")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            seed.verify(export)


def _train(tmp_path, **overrides):
    config = dict(
        dump_folder=str(tmp_path),
        initial_load_in_hf=True,
        initial_load_path=str(tmp_path / "base"),
        last_save_model_only=True,
        last_save_in_hf=True,
        export_dtype="bfloat16",
    )
    return make_test_train_config(**(config | overrides))


def test_export_replaces_only_terminal_grain_checkpoint(tmp_path):
    from tests.conftest import make_test_model_config
    from tests.training_controls import build_ordinary_config

    train = _train(tmp_path)
    assert train.uses_grain and train.logging.save_weights
    # TorchTitan rejects this export path for frozen weights. Grain's live
    # exporter runs only after the trainer verifies its terminal cursor.
    manager = build_ordinary_config(make_test_model_config(name="qwen3/0.6B"), train).checkpointer
    assert not manager.last_save_in_hf and not manager.last_save_model_only
    calls = []
    transaction = object.__new__(Transaction)
    transaction.manager = SimpleNamespace(_should_save=lambda step, last: last or step % 2 == 0)
    transaction.final_hf_export = train.last_save_in_hf
    transaction.group = Group()
    transaction._save_committed_step = calls.append
    transaction.save(1)
    transaction.save(2)
    transaction.save(4, last_step=True)
    assert calls == [2]
    transaction.final_hf_export = False
    transaction.save(4, last_step=True)
    assert calls == [2, 4]


@pytest.mark.parametrize(
    "overrides",
    [
        {"logging": {"save_weights": False}},
        {"logging": {"checkpoint": {"save_last": False}}},
        {"async_checkpoint": "async"},
        {"last_save_model_only": False},
    ],
)
def test_no_ambiguous_grain_export(tmp_path, overrides):
    with pytest.raises(ValueError):
        _train(tmp_path, **overrides)


@pytest.mark.parametrize("paired", [True, False])
def test_publish_only_after_paired_verification(tmp_path, monkeypatch, paired):
    from titaninfra.checkpointing import hf
    from titaninfra.engine.pretrain import _export_grain_model
    from titaninfra.speculative import checkpoint

    target = tmp_path / "export"
    source = tmp_path / "base"
    source.mkdir()
    draft = object()
    engine = SimpleNamespace(num_completed_steps=87, mini_draft=draft if paired else None)
    mtp = SimpleNamespace(detached=True) if paired else None
    train = SimpleNamespace(mtp=mtp, export_dtype="bfloat16")
    trainer = SimpleNamespace(engine=engine, dataloader=SimpleNamespace(group=Group()))
    calls = []

    def main(live, *, hf_path, source, dtype):
        assert live is engine and source == tmp_path / "base" and dtype == "bfloat16"
        assert not target.exists()
        hf_path.mkdir()
        (hf_path / "main").write_text("verified")
        calls.append("main")

    def private(path, supervised, *, hf_path, step):
        assert step == 87 and supervised is draft and not target.exists()
        assert (hf_path / "main").read_text() == "verified"
        path.mkdir()
        calls.append("draft")
        if len(calls) == 2:
            raise ValueError("incomplete replica")
        (path / "manifest.json").write_text("{}")
        return {}

    monkeypatch.setattr(hf, "export_live_hf", main)
    monkeypatch.setattr(checkpoint, "save_sft_draft_for_hf", private)
    if paired:
        with pytest.raises(ValueError, match="incomplete replica"):
            _export_grain_model(trainer, train, source=source, target=target)
        assert not target.exists() and set(tmp_path.iterdir()) == {source}
    _export_grain_model(trainer, train, source=source, target=target)
    assert (target / "hf/main").read_text() == "verified"
    assert (target / "draft/manifest.json").is_file() == paired
    with pytest.raises(FileExistsError):
        _export_grain_model(trainer, train, source=source, target=target)
    assert calls == (["main", "draft"] * 2 if paired else ["main"])
    assert not list(tmp_path.rglob("*.distcp"))


def test_only_the_frozen_source_or_an_exact_offline_resume_can_supply_the_target(tmp_path):
    from titaninfra.checkpointing.grain import Selection
    from titaninfra.engine.pretrain import _offline_draft_target

    source = tmp_path.resolve()
    fresh = Selection(path=source, hf=True, model_only=True)
    assert _offline_draft_target(fresh, source, None) == (source, None)
    for invalid in (Selection(), Selection(path=source), Selection(path=source.parent, hf=True, model_only=True)):
        with pytest.raises(ValueError, match="fresh HF target"):
            _offline_draft_target(invalid, source, None)
    pin = "a" * 64
    saved = Selection(info={"schedule": {"draft_target_sha256": pin}})
    assert _offline_draft_target(saved, source, None) == (source, pin)
    assert _offline_draft_target(saved, source, SimpleNamespace(draft_target_sha256=pin)) == (source, pin)
    with pytest.raises(ValueError, match="selected Grain"):
        _offline_draft_target(saved, source, SimpleNamespace(draft_target_sha256="b" * 64))
    with pytest.raises(ValueError, match="selected Grain"):
        _offline_draft_target(Selection(info={"schedule": {}}), source, None)


def test_private_export_leaves_original_target_in_place(tmp_path, monkeypatch):
    import json

    from tests.test_draft_only_handoff import _advance, _read_target, _supervised, _target
    from titaninfra.checkpointing import hf
    from titaninfra.engine.pretrain import _export_grain_model
    from titaninfra.speculative.checkpoint import hash_target_snapshot

    source, export = tmp_path / "base", tmp_path / "output"
    inventory = {}
    pin = _target(source, capture=inventory)
    target = _read_target(source)
    owner = _supervised(matrix=True)
    engine = SimpleNamespace(
        num_completed_steps=2,
        mini_draft=owner,
        draft_target_sha256=pin,
        draft_target_inventory=inventory,
        _frozen_draft_target=lambda: target,
    )
    trainer = SimpleNamespace(engine=engine, dataloader=SimpleNamespace(group=Group()))
    train = SimpleNamespace(mtp=owner.draft.config)
    monkeypatch.setattr(hf, "export_live_hf", lambda *a, **kw: pytest.fail("rewrote the frozen target"))
    with pytest.raises(ValueError, match="positive updates"):
        _export_grain_model(trainer, train, source=source, target=export)
    assert not export.exists() and not list(tmp_path.glob(".export-*"))
    _advance(owner.draft, target, [1, 4, 7, 2])
    _advance(owner.draft, target, [9])
    _export_grain_model(trainer, train, source=source, target=export)
    assert list(export.iterdir()) == [export / "draft"]
    manifest = json.loads((export / "draft" / "manifest.json").read_bytes())
    assert (manifest["policy_version"], manifest["draft_version"], manifest["consumed_steps"]) == (0, 1, 2)
    assert hash_target_snapshot(source) == pin == manifest["source"]["target_snapshot_sha256"]
