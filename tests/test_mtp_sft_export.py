"""The published SFT target and its optional decoder must be one verifiable pair."""

import hashlib
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file


def _assets(root: Path) -> None:
    root.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json"):
        (root / name).write_text("{}")


def _target(root: Path) -> None:
    _assets(root)
    mapping = {"weight": "part-1.safetensors", "bias": "part-2.safetensors"}
    for key, filename in mapping.items():
        save_file({key: torch.ones(2)}, root / filename)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


def _export_fixture(root: Path):
    from tests.test_mtp_checkpoint import _committed
    from titaninfra.speculative import checkpoint

    draft = _committed(torch.nn.Linear(2, 2))
    supervised = SimpleNamespace(draft=draft, receipt=draft.receipt)
    return checkpoint.save_sft_draft_for_hf(root / "draft", supervised, hf_path=root / "hf", step=2)


def _live_hf(root: Path):
    from titaninfra.checkpointing.hf import export_live_hf
    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "debugmodel")
    model = cfg.build()
    model.init_states()
    source = root / "base"
    _assets(source)
    adapter = model.state_dict_adapter_cls(cfg, None)
    save_file(adapter.to_hf(model.state_dict()), source / "model.safetensors")
    # Distinguish the live final value from a copy of the initial HF source.
    with torch.no_grad():
        model.message_query.fill_(0.375)
    hf = root / "hf"
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=adapter)
    export_live_hf(engine, hf_path=hf, source=source, dtype="bfloat16")
    key = "model.language_model.message_input.query"
    index = json.loads((hf / "model.safetensors.index.json").read_bytes())["weight_map"]
    assert torch.equal(load_file(hf / index[key])[key], model.message_query)


def test_pair_can_be_saved_without_serving_dependencies(tmp_path):
    from titaninfra.speculative import checkpoint

    # Keep the pinned TorchTitan import root when the runner stages a wheel
    # outside site-packages. The child still denies every serving import.
    subprocess.run([sys.executable, "-BP", __file__, str(tmp_path)], check=True, timeout=90)
    manifest = json.loads((tmp_path / "draft" / "manifest.json").read_text())
    assert manifest["source"]["target_snapshot_sha256"] == checkpoint.hash_target_snapshot(tmp_path / "hf")
    assert not list(tmp_path.rglob("*.distcp")) and not list(tmp_path.rglob(".metadata"))


@pytest.mark.parametrize("fault", ["missing", "index", "shard", "asset", "unindexed", "dcp", "alias"])
def test_partial_or_wrong_target_cannot_publish_a_draft(tmp_path, fault):
    root = tmp_path / "hf"
    _target(root)
    shard = root / "part-1.safetensors"
    if fault == "missing":
        shard.unlink()
    elif fault == "index":
        (root / "model.safetensors.index.json").unlink()
    elif fault == "shard":
        save_file({"bias": torch.ones(2)}, shard)
    elif fault == "asset":
        (root / "tokenizer_config.json").unlink()
    elif fault == "unindexed":
        save_file({"extras": torch.ones(2)}, root / "extra.safetensors")
    elif fault == "dcp":
        (root / "__0_0.distcp").write_bytes(b"stale state")
    else:
        shard.unlink()
        shard.symlink_to(root / "part-2.safetensors")
    with pytest.raises((ValueError, FileNotFoundError)):
        _export_fixture(tmp_path)
    assert not (tmp_path / "draft").exists()


def test_verified_target_reuses_only_same_index_and_physical_files(tmp_path, monkeypatch):
    from titaninfra.speculative import checkpoint
    from titaninfra.rl.inkling2_draft_export import hash_target_snapshot

    assert hash_target_snapshot is checkpoint.hash_target_snapshot
    root = tmp_path / "hf"
    _target(root)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    stamps = {p.name: list(checkpoint._stamp(p)) for p in root.iterdir()}
    expected = hash_target_snapshot(root)

    def verified():
        return checkpoint._verified_target_snapshot(root, verified_files=files, verified_stamps=stamps)

    def unexpected_hash(*args, **kwargs):
        pytest.fail("a verified serving inventory must not rehash the full model")

    monkeypatch.setattr(checkpoint, "_file_receipt", unexpected_hash)
    assert verified() == expected
    index = "model.safetensors.index.json"
    original = files[index]
    files[index] = "0" * 64
    with pytest.raises(ValueError, match="verified"):
        verified()
    files[index] = original
    shard = root / "part-2.safetensors"
    replacement = root / "new"
    replacement.write_bytes(shard.read_bytes())
    replacement.replace(shard)
    with pytest.raises(ValueError, match="verified"):
        verified()


def _worker(rank, rendezvous, root):
    from tests.rl.test_mtp_draft_replicas import _policy
    from tests.test_mtp_matrix import _config, _decoder
    from tests.test_mtp_native_optimizer_step import _rows
    from titaninfra.config import MTPConfig
    from titaninfra.engine.inkling2_mtp import SupervisedDraft
    from titaninfra.speculative import checkpoint
    from titaninfra.speculative.binding import bind_draft_optimizer
    from titaninfra.speculative.dspark import Inkling2DSparkDecoder

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=30))
    try:
        mtp = MTPConfig(raw_model_path="/fixture")
        private = bind_draft_optimizer(mtp, _config()).optimizer
        supervised = SupervisedDraft(mtp, grain=True, optimizer=private)
        # The tiny asset uses the native DSpark module, private optimizer and commit path.
        with patch.object(Inkling2DSparkDecoder, "from_raw", return_value=_decoder()):
            supervised.initialize(torch.device("cpu"))
        metrics = supervised.draft.update_rows(_policy(), lambda: [_rows()[rank]], expected_version=0)
        assert metrics["mtp/updated"] == 1
        assert supervised.commit(1) == 1
        output = root / "draft"
        hf = root / "hf"
        with pytest.raises(ValueError, match="committed"):
            checkpoint.save_sft_draft_for_hf(output, supervised, hf_path=hf, step=rank + 1)
        # A writer-side failure must also reach a non-writing peer.
        with pytest.raises((FileNotFoundError, ValueError)):
            checkpoint.save_sft_draft_for_hf(output, supervised, hf_path=root / "missing", step=1)
        assert not output.exists()
        dist.barrier()
        with (
            patch.object(checkpoint, "save_sft_draft", wraps=checkpoint.save_sft_draft) as writer,
            patch.object(supervised.draft.optimizer, "state_dict", side_effect=AssertionError("optimizer export")),
        ):
            result = checkpoint.save_sft_draft_for_hf(output, supervised, hf_path=hf, step=1)
        assert writer.call_count == int(rank == 0)
        assert result["manifest_sha256"] == hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest()
        assert result["recipe_sha256"] == supervised.draft.identity
        values = load_file(output / "decoder.safetensors")
        for name, tensor in supervised.draft.decoder.state_dict().items():
            assert torch.equal(tensor, values[f"decoder.{name}"])
        with pytest.raises((FileExistsError, ValueError)):
            checkpoint.save_sft_draft_for_hf(output, supervised, hf_path=hf, step=1)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_only_one_hf_handoff_for_two_replicas(tmp_path):
    from tests.rl.test_inkling2_draft_distributed import _run_gloo

    _target(tmp_path / "hf")
    _run_gloo(tmp_path, _worker, tmp_path)
    assert {path.name for path in (tmp_path / "draft").iterdir()} == {"decoder.safetensors", "manifest.json"}
    assert not list(tmp_path.rglob("*.distcp"))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.test_mtp_import_boundary import _NoRL

    blocker = _NoRL()
    sys.meta_path.insert(0, blocker)
    _live_hf(Path(sys.argv[1]))
    _export_fixture(Path(sys.argv[1]))
    assert not blocker.attempts
