"""Authenticate a Mini private checkpoint without importing any RL subsystem."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_legacy_imports_use_the_shared_checkpoint():
    from titaninfra.speculative import checkpoint
    from titaninfra.rl import inkling2_draft, inkling2_draft_export, inkling2_sft_draft_artifact

    for module, names in (
        (inkling2_draft, ("inspect_inkling2_draft", "draft_recipe_sha256", "_draft_shapes", "Inkling2DraftAssets")),
        (inkling2_draft_export, ("target_model_sha256", "_file_receipt", "_stamp", "_canonical_json")),
        (
            inkling2_sft_draft_artifact,
            ("save_sft_draft", "restore_sft_draft", "warm_start_sft_draft", "_verified_manifest"),
        ),
    ):
        for name in names:
            assert getattr(module, name) is getattr(checkpoint, name)


def test_legacy_transfer_without_rl(tmp_path):
    subprocess.run([sys.executable, "-I", __file__, str(tmp_path)], check=True)


def _runtime(lr):
    import torch

    from titaninfra.speculative import checkpoint as ck

    decoder = torch.nn.Linear(3, 2, bias=False)
    adam = torch.optim.AdamW(decoder.parameters(), lr=lr, foreach=False)
    weight = decoder.weight
    adam.state[weight] = {
        "step": torch.zeros(()),
        "exp_avg": torch.zeros_like(weight),
        "exp_avg_sq": torch.zeros_like(weight),
    }
    return SimpleNamespace(
        decoder=decoder,
        optimizer=adam,
        policy_version=0,
        version=0,
        receipt=lambda _: {"draft_version": 0, "asset_sha256": ck.MINI_DRAFT_SHA256, "recipe_sha256": "d" * 64},
    )


def _committed(decoder):
    # A decoder and its commit receipt are sufficient. Deliberately provide
    # neither an optimizer nor a state_dict for the training runtime.
    from titaninfra.speculative import checkpoint as ck

    return SimpleNamespace(
        decoder=decoder,
        policy_version=2,
        version=1,
        receipt=lambda step: {
            "policy_version": step,
            "draft_version": 1,
            "asset_sha256": ck.MINI_DRAFT_SHA256,
            "recipe_sha256": "d" * 64,
        },
    )


@pytest.mark.parametrize(
    "fault",
    ["pin", "target", "file", "version", "schema", "extra", "slot", "digest", "shape", "dtype", "nonfinite"],
)
def test_decoder_transfer_rejects_wrong_source_or_payload_before_mutating(tmp_path, fault):
    import torch
    from safetensors.torch import save_file

    from titaninfra.speculative import checkpoint as ck

    target = "a" * 64
    path = tmp_path / "draft"
    sft = _committed(torch.nn.Linear(3, 2, bias=False))
    saved = ck.save_sft_draft(path, sft, source={"target_snapshot_sha256": target}, step=2)
    pin = saved.pop("manifest_sha256")
    file = path / "decoder.safetensors"
    if fault == "pin":
        pin = "b" * 64
    elif fault == "target":
        target = "c" * 64
    elif fault == "file":
        file.write_bytes(file.read_bytes()[:-1])
    elif fault == "extra":
        (path / "training.safetensors").write_bytes(b"wrong format")
    else:
        # Pin a consistent outer envelope so these exercise inner validation.
        if fault == "version":
            saved["draft_version"] = saved["policy_version"] + 1
        elif fault == "schema":
            saved["schema_version"] = 1
        else:
            weight = sft.decoder.weight.detach().clone()
            values = {"decoder.weight": weight}
            if fault == "slot":
                values["adamw.0.step"] = torch.tensor(1.0)
            elif fault == "digest":
                weight.add_(1)
            elif fault == "shape":
                values["decoder.weight"] = weight.view(3, 2)
            elif fault == "dtype":
                values["decoder.weight"] = weight.bfloat16()
            elif fault == "nonfinite":
                weight.fill_(float("nan"))
            save_file(values, file)
            data = file.read_bytes()
            saved["weights"] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        manifest = json.dumps(saved, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        (path / "manifest.json").write_bytes(manifest)
        pin = hashlib.sha256(manifest).hexdigest()
    fresh = _runtime(0.02)
    before = fresh.decoder.weight.detach().clone()
    with pytest.raises(ValueError):
        ck.warm_start_sft_draft(path, fresh, manifest_sha256=pin, target_snapshot_sha256=target)
    assert torch.equal(fresh.decoder.weight, before)
    assert not getattr(fresh, "_sft_draft_warm_started", False)


def _transfer(root: Path):
    class NoServing:
        def find_spec(self, fullname, path=None, target=None):
            if fullname in {"titaninfra.rl", "vllm", "monarch"}:
                raise AssertionError(f"private checkpoint imported {fullname}")

    sys.meta_path.insert(0, NoServing())
    import torch

    from titaninfra.speculative import checkpoint as ck

    target = ck.target_model_sha256({"config.json": "a" * 64, "tokenizer.json": "b" * 64, "w.safetensors": "c" * 64})
    source = {
        "target_snapshot_sha256": target,
        "target_rank_state_sha256": {str(i): "f" * 64 for i in range(8)},
        "rollouts_sha256": "0" * 64,
        "verified_sft_record_sha256": "1" * 64,
        "request_id": "legacy-transfer",
    }
    trained = _runtime(0.01)
    trained.decoder(torch.ones(1, 3)).sum().backward()
    trained.optimizer.step()
    path = root / "draft"
    saved = ck.save_sft_draft(path, trained, source=source, step=1)
    pin = saved["manifest_sha256"]
    payload = (path / "manifest.json").read_bytes()
    assert pin == hashlib.sha256(payload).hexdigest()
    assert json.loads(payload) | {"manifest_sha256": pin} == saved
    assert saved["schema_version"] == 1
    assert saved["weights"]["sha256"] == hashlib.sha256((path / "training.safetensors").read_bytes()).hexdigest()

    resumed = _runtime(0.01)
    assert ck.restore_sft_draft(path, resumed, source=source, manifest_sha256=pin) == saved
    assert torch.equal(resumed.decoder.weight, trained.decoder.weight)
    for slot, value in trained.optimizer.state[trained.decoder.weight].items():
        assert torch.equal(resumed.optimizer.state[resumed.decoder.weight][slot], value)

    fresh = _runtime(0.02)
    original = fresh.decoder.weight.detach().clone()
    try:
        ck.warm_start_sft_draft(path, fresh, manifest_sha256=pin, target_snapshot_sha256="e" * 64)
    except ValueError as exc:
        assert "target snapshot differs" in str(exc)
    else:
        raise AssertionError("accepted the wrong target identity")
    assert torch.equal(original, fresh.decoder.weight)
    assert (
        ck.warm_start_sft_draft(path, fresh, manifest_sha256=pin, target_snapshot_sha256=target, audit_readback=True)
        == saved
    )
    assert torch.equal(fresh.decoder.weight, trained.decoder.weight)
    assert fresh.optimizer.param_groups[0]["lr"] == 0.02
    assert fresh.version == fresh.policy_version == 0
    assert (
        fresh.sft_warm_start_readback["decoder"]["weight"]["sha256"]
        == hashlib.sha256(trained.decoder.weight.detach().numpy().tobytes()).hexdigest()
    )
    for slot, tensor in fresh.optimizer.state[fresh.decoder.weight].items():
        witness = fresh.sft_warm_start_readback["optimizer"][f"adamw.0.{slot}"]
        assert witness["sha256"] == hashlib.sha256(bytes(tensor.numel() * tensor.element_size())).hexdigest()

    exported = root / "decoder"
    saved = ck.save_sft_draft(exported, _committed(trained.decoder), source={"target_snapshot_sha256": target}, step=2)
    fresh = _runtime(0.02)
    assert (
        ck.warm_start_sft_draft(
            exported, fresh, manifest_sha256=saved["manifest_sha256"], target_snapshot_sha256=target
        )
        == saved
    )
    assert torch.equal(fresh.decoder.weight, trained.decoder.weight)
    assert fresh.version == fresh.policy_version == 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    _transfer(Path(sys.argv[1]))
