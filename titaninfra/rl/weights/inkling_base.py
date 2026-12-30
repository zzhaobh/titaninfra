"""Bind a local BF16/FP32 Mini Base SFT export to an isolated vLLM sidecar."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from titaninfra.data.inkling2_base import ASSETS, FLOAT_CONFIG, PROFILE, TIKTOKEN, TOKENIZER_MODEL
from titaninfra.rl.weights.inkling import serving_names
from titaninfra.rl.weights.inkling_hf import compact_digest, tensor_digest, vision_storage_name
from titaninfra.rl.weights.inkling_readback import _index, _sha_file

if TYPE_CHECKING:
    from titaninfra.rl.services.fixed_actions import FixedActions

PLAN_ENV = "TITANINFRA_MINI_BASE_PLAN"
SHA_ENV = "TITANINFRA_MINI_BASE_PLAN_SHA256"
LOADER = "titaninfra_mini_base"
WORKER = "titaninfra.rl.backends.vllm.inkling_base.MiniBaseWorker"
INDEX = "model.safetensors.index.json"
RAW_CONFIG = "cd497f62c2e3f94a5a4ae325f6bb2bce538e5649b868301a75d803693644a17a"
REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
_DTYPE = {"BF16": "torch.bfloat16", "F32": "torch.float32"}
_VISION = "model.vision_tower."
_QUERY = "model.language_model.layers.1.attention_input.query"
# The v1 joint SFT receipt binds the frozen 87-step selection and Base storage,
# independently of how the trainer partitioned its HF shards.
_JOINT = "mini-base-geometry3k-joint-b-v1"
_JOINT_V2 = "mini-base-geometry3k-joint-b-v2"
_FORMAL_FORMATS = (_JOINT, _JOINT_V2)
# One frozen traversal, irrespective of batch size or how many times it was used.
_SUBSET = 1392
_SUPERVISED = 1_953_415
_INPUTS = 2_113_826
_ORDERED_IDS = "f118cf2c40c861b11096d42a7c9e13ca2883ceddb8bff73c74efcd0685667254"
_LAYOUT = "5e8c4d8f4913c3fa4c5037d497c1fefbcfc89f37e92d93ae456d4138eb889179"
_FROZEN = "00daa852a1e762c1d4668c4f660209a3fd4f6727eca38a2664eb988c766ac47e"


def environment() -> dict[str, str]:
    """Only the controller's immutable plan reference crosses the Monarch process boundary."""
    path, pin = os.getenv(PLAN_ENV), os.getenv(SHA_ENV)
    if not path and not pin:
        return {}
    if not path or not pin:
        raise ValueError("Incomplete Mini Base serving plan identity")
    return {PLAN_ENV: path, SHA_ENV: pin}


def _read(path: Path, pin: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symlinked Mini Base asset {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f"Wrong Mini Base digest for {path.name}")
    return json.loads(data)


def _write(path: Path, obj: dict) -> str:
    data = (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def _stamp(path: Path) -> list[int]:
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _stamps(root: Path) -> dict[str, list[int]]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular Mini Base snapshot directory")
    stamps = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path == root / "tiktoken" and path.is_dir()):
            raise ValueError(f"Unexpected Mini Base snapshot entry {path.name}")
        if path.is_file():
            stamps[path.relative_to(root).as_posix()] = _stamp(path)
    return stamps


def _sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _receipt(root: Path, pin: str) -> dict:
    """Validate the pinned SFT handoff without loading a training checkpoint."""
    b = _read(root.parent / "receipt.json", pin)
    if not (
        isinstance(b, dict)
        and b.get("student_revision") == REVISION
        and b.get("format") == PROFILE
        and b.get("supervision_format") == "inkling2-base/geometry3k-shared-v3"
        and b.get("optimizer") == "DistMuon"
        and b.get("approved") is True
        and b.get("full_epoch") is True
        and isinstance(b.get("identity"), dict)
        and b["identity"].get("tail_smoke") is False
        and type(b.get("examples")) is int
        and type(b.get("paired_rows")) is int
        and b["examples"] == b.get("paired_rows") > 0
        and type(b.get("step")) is int
        and type(b.get("steps")) is int
        and b["step"] == b.get("steps") > 0
        and (b.get("frozen_vision"), b.get("frozen_biases"), b.get("shared_gates")) == (422, 24, 144)
        and b.get("serving_assets") == ASSETS
        and _sha256(b.get("inventory_sha256"))
    ):
        raise ValueError("Expected the verified full-epoch Mini Base DistMuon SFT export")
    # A live export certifies the HF files. Only legacy exports attest
    # exhaustive comparisons to the training checkpoint's master values.
    if b.get("export_kind") == "live_hf":
        if not (
            b.get("checkpoint_policy") == "none"
            and b.get("pilot", False) is False
            and b.get("hf_weights_verified") is True
            and b.get("all_export_values_checked") is False
            and _sha256(b.get("fit_sha256"))
            and _sha256(b.get("fixed_plan_sha256"))
            and "checkpoints" not in b
            and "resume" not in b
        ):
            raise ValueError("Invalid Mini Base live HF export evidence")
    elif (
        b.get("all_export_values_checked") is not True
        or "export_kind" in b
        or "hf_weights_verified" in b
        or "checkpoint_policy" in b
    ):
        raise ValueError("Expected a fully verified legacy Mini Base export")
    return b


def _development_receipt(folder: Path, pin: str) -> dict:
    """An explicitly pinned short-run pair never qualifies as a full-epoch export."""
    if folder.is_symlink():
        raise ValueError("Expected a regular Mini Base development evidence directory")
    receipt = _read(folder / "receipt.json", pin)
    if not (
        isinstance(receipt, dict)
        and receipt.get("export_kind") == "development_pair"
        and receipt.get("student_revision") == REVISION
        and receipt.get("approved") is False
        and receipt.get("full_epoch") is False
        and receipt.get("pilot") is True
        and all(type(receipt.get(k)) is int and receipt[k] > 0 for k in ("steps", "examples"))
        and all(_sha256(receipt.get(k)) for k in ("inventory_sha256", "audit_sha256"))
    ):
        raise ValueError("Expected a pinned Mini Base development pair")
    return receipt


def _formal_receipt(folder: Path, pin: str) -> dict:
    if folder.is_symlink():
        raise ValueError("Expected a regular formal Mini Base evidence directory")
    pair = _read(folder / "pair.json", pin)
    if not (
        isinstance(pair, dict)
        and pair.get("format") in _FORMAL_FORMATS
        and pair.get("base_revision") == REVISION
        and pair.get("scope") == "subset1392"
        and all(type(pair.get(k)) is int and pair[k] > 0 for k in ("steps", "examples"))
        and pair["examples"] % _SUBSET == 0
        and _sha256(pair.get("ordered_ids_sha256"))
        and (
            pair["format"] == _JOINT_V2
            or (pair["steps"], pair["examples"], pair["ordered_ids_sha256"]) == (87, _SUBSET, _ORDERED_IDS)
        )
        and not {"export_kind", "pilot", "approved", "full_epoch", "audit_sha256"} & pair.keys()
        and all(_sha256(pair.get(k)) for k in ("input_sha256", "fit_sha256", "inventory_sha256"))
    ):
        raise ValueError("Expected a pinned formal Mini Base joint SFT pair")
    return pair


def _formal_folder(root: Path) -> Path | None:
    if root.parts[-3:] == ("run", "export", "hf") and len(root.parents) >= 4:
        return root.parents[3] / "formal-pair"
    return None


def _evidence(root: Path, directory: Path, pin: str) -> tuple[dict, Path | None]:
    # Never fall back to a pilot after an invalid or symlinked production receipt.
    legacy = root.parent / "receipt.json"
    if legacy.exists() or legacy.is_symlink():
        return _receipt(root, pin), None
    formal = _formal_folder(root)
    if formal and (formal.exists() or formal.is_symlink()):
        return _formal_receipt(formal, pin), formal
    development = directory.parent / "development-pair"
    return _development_receipt(development, pin), development


def _inventory(root: Path, receipt: dict, *, development: Path | None = None) -> tuple[dict, dict]:
    if (development is not None) != (receipt.get("export_kind") == "development_pair"):
        raise ValueError("Mini Base development and full-epoch evidence cannot be mixed")
    paired = development
    if receipt.get("format") in _FORMAL_FORMATS:
        paired = _formal_folder(root)
        if not paired or development:
            raise ValueError("Invalid Mini Base joint SFT evidence")
    inventory = _read((paired or root.parent) / "inventory.json", receipt["inventory_sha256"])
    if not isinstance(inventory, dict) or not all(isinstance(inventory.get(k), dict) for k in ("files", "tensors")):
        raise ValueError("Expected Mini Base file and tensor inventories")
    files, tensors = inventory["files"], inventory["tensors"]
    if receipt.get("export_kind") == "live_hf" and "files" in receipt and receipt["files"] != files:
        raise ValueError("Mini Base live HF receipt and inventory disagree on file digests")
    index, pin = _index(root)
    small = {**ASSETS, "config.json": FLOAT_CONFIG, TIKTOKEN: TOKENIZER_MODEL, INDEX: pin}
    if (
        set(files) != small.keys() | set(index.values())
        or not all(_sha256(value) for value in files.values())
        or any(files[name] != expected for name, expected in small.items())
        or len(index) != 1115
        or index.keys() != tensors.keys()
        or _QUERY not in tensors
    ):
        raise ValueError("Mini Base export must cover all assets and all 1115 HF tensors")
    vision = {n for n in index if n.startswith(_VISION)}
    biases = {n for n in index if n.endswith(".e_score_correction_bias")}
    gates = [n for n in index if "_message_gate." in n]
    language = [name for key in index.keys() - vision for name in serving_names(key)]
    if (
        len({vision_storage_name(n) for n in vision}) != len(vision)
        or (len(vision), len(biases), len(gates)) != (422, 24, 144)
        or len(language) != 694
        or len(set(language)) != 694
    ):
        raise ValueError("Incomplete Mini Base vision, language or recurrent updates")
    for key, item in tensors.items():
        frozen = key in vision or key in biases
        if (
            not isinstance(item, dict)
            or item.get("frozen") is not frozen
            or not _sha256(item.get("sha256"))
            or not isinstance(item.get("shape"), list)
            or any(type(size) is not int or size < 1 for size in item["shape"])
            or item.get("dtype") not in _DTYPE.values()
            or (key == _QUERY and item["dtype"] != "torch.float32")
            or (".experts." in key and item["dtype"] != "torch.bfloat16")
        ):
            raise ValueError(f"Invalid Mini Base tensor inventory entry for {key}")
        if paired is not None:
            # Native HF exports attest changes on probes, never unobserved master values.
            if item.keys() != {"sha256", "shape", "dtype", "frozen"}:
                raise ValueError("Invalid Mini Base paired tensor evidence")
            continue
        if (
            type(item.get("changed_master")) is not bool
            or type(item.get("changed_export")) is not bool
            or (frozen and item["changed_master"])
            or (item["changed_export"] and not item["changed_master"])
        ):
            raise ValueError(f"Invalid Mini Base tensor inventory entry for {key}")
    if paired is None and (
        not any(t["changed_export"] for t in tensors.values()) or not any(tensors[k]["changed_master"] for k in gates)
    ):
        raise ValueError("Incomplete Mini Base language or recurrent updates")
    return inventory, index


def _input_audit(inventory: dict) -> dict:
    tensors = inventory["tensors"]
    return {
        "index_sha256": inventory["files"][INDEX],
        "input_tensors": len(tensors),
        "input_sha256": compact_digest({n: [v["dtype"], v["shape"], v["sha256"]] for n, v in tensors.items()}),
    }


def _verify_development_pair(root: Path, folder: Path, receipt: dict, inventory: dict, stamps: dict) -> dict:
    """Verify the independently sealed pilot before sharing the native transfer checks."""
    audit = _read(folder / "audit.json", receipt["audit_sha256"])
    try:
        source = _read(folder / "source.json", audit["input_sha256"])
        fit = _read(folder / "fit.json", audit["receipt_sha256"])
        target = audit["target"]
        if not (
            audit["format"] == "mini-base-sft-draft-audit-v1"
            and audit["scope"] == "short SFT, decoder transfer only"
            and audit["status"] == "verified"
            and audit["missing"] == audit["invalid"] == []
            and source["format"] == "mini-base-sft-dev-v1"
            and fit["format"] == "mini-base-sft-dev-return-v1"
            and source["scope"] == fit["scope"]
            and fit["input_sha256"] == audit["input_sha256"]
            and target["message_recipe"] == PROFILE
            and target["serving_tokenizer_config_sha256"] == ASSETS["tokenizer_config.json"]
            and target["tensors"] == len(inventory["tensors"])
            and target["changed_probes"] == len(target["probes"]) > 0
        ):
            raise ValueError("Invalid Mini Base development training evidence")
        return _verify_pair(root, receipt, inventory, stamps, source, fit, audit=audit)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete Mini Base development evidence") from exc


def _verify_joint_optimizers(source: dict, history: dict) -> None:
    """Check the audited group rates against the native binding, without replaying the scheduler."""
    from titaninfra.config import DistMuonConfig, DSparkConfig
    from titaninfra.speculative.binding import bind_draft_optimizer

    train = source["train"]
    policy = DistMuonConfig.model_validate(train["optimizer"])
    draft = DSparkConfig.model_validate(train["speculative"])
    bound = bind_draft_optimizer(draft, policy)
    observed = history["draft"]["optimizer"]
    if (
        draft.warm_start_path is not None
        or bound.recipe_sha256 != source["draft_recipe_sha256"]
        or bound.optimizer.model_dump(mode="json") != source["draft_optimizer"]
        or observed["mtp/optimizer/muon/base_lr"] != bound.optimizer.muon_lr
        or observed["mtp/optimizer/adamw/lr"] != bound.optimizer.lr
    ):
        raise ValueError("Invalid Mini Base formal draft optimizer evidence")

    # Compare the applied group rates in the journal with the sealed schedule.
    # The target uses the same Loop multipliers for both parameter families.
    scales = sorted({1.0, *(policy.layer_lr_overrides or {}).values()}, reverse=True)
    groups = {
        f"lr/{label}/{i}": rate * scale
        for label, rate in (("Inkling2DistMuon", policy.muon_lr), ("AdamW", policy.lr))
        for i, scale in enumerate(scales)
    }
    rates = source["rates"]
    if len(rates) != source["steps"]:
        raise ValueError("Missing Mini Base formal target rates")
    for expected, update in zip(rates, history["updates"], strict=True):
        row = update["rates"]
        if not (
            row.keys() == expected.keys() == groups.keys()
            and all(
                type(row[k]) in (float, int)
                and math.isfinite(row[k])
                and row[k] >= 0
                and math.isclose(row[k], expected[k], rel_tol=1e-10)
                for k in groups
            )
        ):
            raise ValueError("Inconsistent Mini Base formal target rates")
    if not all(math.isclose(max(row[k] for row in rates), peak, rel_tol=1e-10) for k, peak in groups.items()):
        raise ValueError("Inconsistent Mini Base formal target optimizer groups")


def _verify_joint_epochs(source: dict, fit: dict, receipt: dict) -> None:
    """Verify v2 exposure order even when an update straddles two traversals."""
    train, stream, model = source["train"], source["stream"], source["model"]
    # The v2 audit reconstructs anchors from independent records in each
    # rank's original microbatch. Totals alone cannot certify a new packing.
    if stream["pack_strategy"] != "no_pack" or train["speculative"].get("anchors_per_document") is not None:
        raise ValueError("Mini Base formal v2 requires the original no_pack records and microbatch anchor selection")
    examples, steps = receipt["examples"], receipt["steps"]
    repeats = examples // _SUBSET
    ranks = len(fit["rank_sha256"])
    history = receipt["history"]
    batch_size, local = train["global_batch_size"], train["local_batch_size"]
    if not (
        all(fit[k] == receipt[k] for k in ("scope", "examples", "ordered_ids_sha256"))
        and type(stream["repeat"]) in (int, float)
        and stream["repeat"] == repeats
        and "steps" not in train
        and train["shuffle"] is False
        and train["initial_load_model_only"] is True
        and not train.get("exclude_from_loading")
        and all(type(n) is int and n > 0 for n in (batch_size, local, model["dp_shard"], model["dp_replicate"]))
        and ranks == model["dp_shard"] * model["dp_replicate"]
        and batch_size % (local * ranks) == 0
        and steps == len(history["updates"]) == (examples + batch_size - 1) // batch_size
    ):
        raise ValueError("Invalid Mini Base formal batch or cold start")

    inputs, labels = [], []
    updates = history["updates"]
    # If a segment breakdown is present, it must agree at every update,
    # including crossings. Never infer missing masks from per-example counts.
    segmented = any("segment_counts" in row for rows in (source["batches"], updates) for row in rows)
    for i, (batch, update) in enumerate(zip(source["batches"], updates, strict=True)):
        size = min(batch_size, examples - i * batch_size)
        lengths, counts = batch["input_per_sample"], batch["supervised_per_sample"]
        if not (
            batch["step"] == update["step"] == i + 1
            and batch["sample_ids"] == update["sample_ids"]
            and len(batch["sample_ids"]) == len(lengths) == len(counts) == size
            and all(
                type(n) is type(y) is int and 0 < y <= n <= train["seq_len"]
                for n, y in zip(lengths, counts, strict=True)
            )
            and sum(lengths) == batch["input"] == update["input"]
            and sum(counts) == batch["supervised"] == update["supervised"]
            and type(update["loss"]) in (int, float)
            and math.isfinite(update["loss"])
        ):
            raise ValueError("Invalid Mini Base formal batch counts")
        if segmented:
            segments = batch["segment_counts"]
            if not (
                segments == update["segment_counts"]
                and segments.keys() == {"thinking", "answer", "stop"}
                and all(type(count) is int and count >= 0 for count in segments.values())
                and segments["stop"] == size
                and sum(segments.values()) == batch["supervised"]
            ):
                raise ValueError("Inconsistent Mini Base formal segment supervision")
        inputs.extend(lengths)
        labels.extend(counts)
    if not (inputs == inputs[:_SUBSET] * repeats and labels == labels[:_SUBSET] * repeats):
        raise ValueError("Inconsistent Mini Base formal supervision across epochs")
    weighted = math.fsum(row["loss"] * row["supervised"] for row in updates) / history["loss_tokens"]
    if not math.isclose(weighted, history["weighted_loss"], rel_tol=1e-10):
        raise ValueError("Inconsistent Mini Base formal token-weighted loss")
    _verify_joint_optimizers(source, history)


def _verify_formal_pair(root: Path, receipt: dict, inventory: dict, stamps: dict) -> dict:
    """Account for the ordered joint run, including the native decoder readback."""
    try:
        trial = root.parents[2]
        source = _read(trial / "input.json", receipt["input_sha256"])
        fit = _read(trial / "receipt.json", receipt["fit_sha256"])
        train, batches = source["train"], source["batches"]
        history, decoder = receipt["history"], receipt["draft"]
        tensors = inventory["tensors"]
        ids = [name for batch in batches for name in batch["sample_ids"]]
        changed = Counter(t["group"] for t in decoder["tensors"].values() if t["changed"] > 0)
        repeats = receipt["examples"] // _SUBSET
        ranks = len(fit["rank_sha256"])
        if not (
            source["format"] == fit["format"] == receipt["format"]
            and source["scope"] == receipt["scope"]
            and source["ordered_ids_sha256"] == compact_digest(ids) == receipt["ordered_ids_sha256"]
            and len(ids) == receipt["examples"]
            and len(set(ids[:_SUBSET])) == _SUBSET
            and compact_digest(ids[:_SUBSET]) == _ORDERED_IDS
            and ids == ids[:_SUBSET] * repeats
            and fit["input_sha256"] == receipt["input_sha256"]
            and len(set(fit["rank_sha256"])) == ranks
            and all(_sha256(pin) for pin in fit["rank_sha256"])
            and train["initial_load_path"] == source["base"]
            and train["initial_load_in_hf"] is True
            and not train.get("resume_from")
            and train["freeze_params"] == ["vision_encoder"]
            and not train["speculative"].get("draft_only")
            and train["speculative"]["raw_model_path"] == source["draft"]
            and len(batches) == len(history["draft"]["steps"]) == receipt["steps"]
            and all(
                batch["supervised"] == row["supervised"]
                for batch, row in zip(batches, history["draft"]["steps"], strict=True)
            )
            and sum(b["supervised"] for b in batches) == history["loss_tokens"] == _SUPERVISED * repeats
            and sum(b["input"] for b in batches) == history["input_tokens"] == _INPUTS * repeats
            and math.isfinite(history["weighted_loss"])
            and receipt["model_sha256"] == compact_digest(inventory["files"])
            and receipt["input_audit"] == _input_audit(inventory)
            and compact_digest({k: [t["dtype"], t["shape"], t["frozen"]] for k, t in tensors.items()}) == _LAYOUT
            and compact_digest({k: t["sha256"] for k, t in tensors.items() if t["frozen"]}) == _FROZEN
            and changed.keys() == {"muon", "adamw"}
            and changed == decoder["changed_by_group"]
            and receipt["draft_reload"]["tensors"] == len(decoder["tensors"]) == 55
        ):
            raise ValueError("Invalid Mini Base formal training evidence")
        if receipt["format"] == _JOINT_V2:
            _verify_joint_epochs(source, fit, receipt)
        elif not (
            ranks == 8
            and all(len(batch["sample_ids"]) == 16 for batch in batches)
            and train["optimizer"]["muon_lr"] == train["optimizer"]["lr"] == 5e-6
            and source["draft_optimizer"]["muon_lr"] == source["draft_optimizer"]["lr"] == 1e-5
        ):
            raise ValueError("Invalid Mini Base formal training evidence")
        return _verify_pair(root, receipt, inventory, stamps, source, fit)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete Mini Base formal evidence") from exc


def _verify_pair(
    root: Path,
    receipt: dict,
    inventory: dict,
    stamps: dict,
    source: dict,
    fit: dict,
    *,
    audit: dict | None = None,
) -> dict:
    """Bind actual HF and FP32 decoder bytes to one committed training history."""
    import torch

    from titaninfra.speculative import checkpoint

    if audit is None:
        kind = "formal"
        decoder, supervision = receipt["draft"], receipt["history"]["draft"]
        target, snapshot = receipt["target_probes"], receipt["target_snapshot_sha256"]
    else:
        kind = "development"
        decoder, supervision = audit["draft"], audit["supervision"]
        target, snapshot = audit["target"], audit["target"]["snapshot_sha256"]
    draft = root.parent / "draft"
    before = _stamps(draft)
    steps = receipt["steps"]
    probes = target["probes"]
    if not (
        source["base_revision"] == REVISION
        and source["examples"] == receipt["examples"]
        and source["train"]["optimizer"]["name"] == source["draft_optimizer"]["name"] == "DistMuon"
        and fit["hf_index_sha256"] == inventory["files"][INDEX]
        and fit["draft_manifest_sha256"] == decoder["manifest_sha256"]
        and steps == source["steps"] == fit["steps"] == supervision["updates"] == len(supervision["steps"])
        and all(
            row["step"] == i and row["updated"] is True and row["supervised"] > 0
            for i, row in enumerate(supervision["steps"], 1)
        )
        and target["changed_probes"] == sum(p["changed"] > 0 for p in probes.values())
        and any("_message_gate." in k and p["changed"] > 0 for k, p in probes.items())
        and all(
            type(p["changed"]) is int
            and 0 <= p["changed"] <= math.prod(p["shape"])
            and p["shape"] == inventory["tensors"][k]["shape"]
            and p["export_dtype"] == inventory["tensors"][k]["dtype"]
            and not inventory["tensors"][k]["frozen"]
            for k, p in probes.items()
        )
        and snapshot
        == decoder["target_snapshot_sha256"]
        == checkpoint._verified_target_snapshot(root, verified_files=inventory["files"], verified_stamps=stamps)
    ):
        raise ValueError(f"Invalid Mini Base {kind} training evidence")
    pin = decoder["manifest_sha256"]
    manifest, files = checkpoint._verified_manifest(draft, pin, allow_transfer=True)
    if not (
        manifest["schema_version"] == 2
        and manifest["source"]["target_snapshot_sha256"] == snapshot
        and manifest["policy_version"] == decoder["policy_version"] == steps
        and manifest["draft_version"] == decoder["draft_version"] == steps
        and manifest["recipe_sha256"] == decoder["recipe_sha256"] == source["draft_recipe_sha256"]
        and decoder["tensors"]
    ):
        raise ValueError(f"Mini Base {kind} draft does not match the trained pair")
    expected = {
        key: torch.empty(witness["shape"], device="meta", dtype=torch.float32)
        for key, witness in manifest["tensors"].items()
    }
    if {f"decoder.{name}" for name in decoder["tensors"]} != expected.keys() or any(
        item["elements"] != expected[f"decoder.{name}"].numel() for name, item in decoder["tensors"].items()
    ):
        raise ValueError(f"Mini Base {kind} draft inventory differs")
    if kind == "formal" and receipt["draft_reload"]["sha256"] != compact_digest(
        {name.removeprefix("decoder."): value for name, value in manifest["tensors"].items()}
    ):
        raise ValueError("Formal Mini Base decoder readback differs from the paired export")
    checkpoint._validated_payload(draft, manifest, files, expected, decoder_only=True)
    if _stamps(draft) != before:
        raise ValueError(f"Mini Base {kind} draft changed during verification")
    return {"manifest_sha256": pin, "target_snapshot_sha256": snapshot, "stamps": before}


def _verify_shard(path: Path, digest: str, expected: dict) -> None:
    """Hash the file and each tensor from the same mapping. No tensor is copied to a device."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as shard:
        if set(shard.keys()) != expected.keys():
            raise ValueError(f"Wrong Mini Base shard members in {path.name}")
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = int.from_bytes(data[:8], "little") + 8
        header = json.loads(data[8:start])
        header.pop("__metadata__", None)
        if header.keys() != expected.keys():
            raise ValueError(f"Wrong Mini Base shard header in {path.name}")
        whole = hashlib.sha256(data[:start])
        offset = 0
        for name, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            left, right = info["data_offsets"]
            tensor = expected[name]
            if left != offset or _DTYPE.get(info["dtype"]) != tensor["dtype"] or info["shape"] != tensor["shape"]:
                raise ValueError(f"Mini Base tensor shape or dtype changed for {name}")
            with memoryview(data)[start + left : start + right] as view:
                whole.update(view)
                if hashlib.sha256(view).hexdigest() != tensor["sha256"]:
                    raise ValueError(f"Mini Base tensor digest mismatch for {name}")
            offset = right
        if start + offset != len(data) or whole.hexdigest() != digest:
            raise ValueError(f"Wrong Mini Base shard digest for {path.name}")


def _scaled_query_digest(path: Path) -> str:
    """vLLM scales the FP32 residual query in place. A BF16 detour changes its resident digest."""
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as shard:
        query = shard.get_tensor(_QUERY)
        if query.dtype != torch.float32 or query.ndim != 1 or not query.numel() or not torch.isfinite(query).all():
            raise ValueError("Expected a finite FP32 Mini Base residual query vector")
        return tensor_digest(query * query.numel() ** -0.5)


def _server_config(root: Path, raw_config: Path) -> dict:
    # The pinned original config has the vLLM names, the converted config the HF names.
    cfg = _read(raw_config, RAW_CONFIG)
    model = _read(root / "config.json", FLOAT_CONFIG)
    gen = _read(root / "generation_config.json", ASSETS["generation_config.json"])
    tok = _read(root / "tokenizer_config.json", ASSETS["tokenizer_config.json"])
    if (
        tok.get("message_recipe") != PROFILE
        or tok.get("chat_template")
        or any(
            (c.get("eos_token_id"), c.get("pad_token_id")) != (199999, 199998)
            for c in (model, model["text_config"], gen)
        )
        or any(
            c.get("model_type") != "inkling2_loop" or c.get("architectures") != ["Inkling2LoopForConditionalGeneration"]
            for c in (cfg, model)
        )
        or any(k in model for k in ("quantization_config", "mtp_config", "auto_map"))
    ):
        raise ValueError("Mini Base requires a floating VLM with the original EOS and distinct PAD")
    for key in ("quantization_config", "mtp_config", "auto_map"):
        cfg.pop(key, None)
    for section in (cfg, cfg["text_config"]):
        section.update(eos_token_id=199999, pad_token_id=199998)
    return cfg


def _fixed_stamp(path: Path) -> list[int]:
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("Fixed v0 actions require an immutable regular file")
    return _stamp(path)


def _fixed_reference(binding: FixedActions | None, receipt_sha256: str) -> dict | None:
    if binding is None:
        return None
    from titaninfra.rl.services.fixed_actions import FixedActions

    if type(binding) is not FixedActions or binding.receipt_sha256 != receipt_sha256:
        raise ValueError("Fixed v0 actions must originate from this Mini Base B export")
    path = Path(binding.path)
    stamp = _fixed_stamp(path)
    if _sha_file(path) != binding.sha256 or _fixed_stamp(path) != stamp:
        raise ValueError("Fixed v0 actions require an immutable file and its exact digest")
    return {"path": str(path), "sha256": binding.sha256, "receipt_sha256": receipt_sha256, "stamp": stamp}


def prepare(
    hf_ckpt_path: str | Path,
    *,
    receipt_sha256: str,
    raw_config: str | Path,
    directory: str | Path,
    fixed_actions: FixedActions | None = None,
) -> dict[str, str]:
    """Authenticate the selected B exactly once, before allocating trainer or generator workers."""
    root = Path(hf_ckpt_path)
    if root.is_symlink():
        raise ValueError("Mini Base requires a real HF export")
    root = root.resolve(strict=True)
    directory = Path(directory).resolve()
    if directory.exists() or directory.is_relative_to(root):
        raise ValueError("Use a new Mini Base serving directory outside the checkpoint")
    receipt, evidence = _evidence(root, directory, receipt_sha256)
    formal = receipt.get("format") in _FORMAL_FORMATS
    fixed = _fixed_reference(fixed_actions, receipt_sha256)
    before = _stamps(root)
    inventory, index = _inventory(root, receipt, development=None if formal else evidence)
    files, tensors = inventory["files"], inventory["tensors"]
    if before.keys() != files.keys():
        raise ValueError("Unexpected or missing Mini Base files")
    cfg = _server_config(root, Path(raw_config))
    shards = defaultdict(dict)
    for name, shard in index.items():
        shards[shard][name] = tensors[name]
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = [pool.submit(_verify_shard, root / name, files[name], group) for name, group in shards.items()]
        for check in checks:
            check.result()
    pair = None
    if formal:
        pair = _verify_formal_pair(root, receipt, inventory, before)
    elif evidence:
        pair = _verify_development_pair(root, evidence, receipt, inventory, before)
    scaled_query = _scaled_query_digest(root / index[_QUERY])
    directory.mkdir(mode=0o700, parents=True)
    side = directory / "config"
    side.mkdir(mode=0o700)
    server_pin = _write(side / "config.json", cfg)
    for name in ASSETS:
        shutil.copyfile(root / name, side / name)
    plan = {
        "fixed_actions": fixed,
        "source": str(root),
        "sidecar": str(side),
        "receipt_sha256": receipt_sha256,
        "inventory_sha256": receipt["inventory_sha256"],
        "policy_sha256": compact_digest(files),
        "stamps": before,
        "server_config_sha256": server_pin,
        "raw_config_sha256": RAW_CONFIG,
        "scaled_query_sha256": scaled_query,
        "input_audit": _input_audit(inventory),
    }
    if pair:
        plan["formal_pair" if formal else "development_pair"] = {**pair, "evidence": str(evidence)}
    _verify_local(plan, root, files)
    path = directory / "load-plan.json"
    return {PLAN_ENV: str(path), SHA_ENV: _write(path, plan)}


@contextmanager
def activate(
    hf_ckpt_path: str | Path,
    *,
    receipt_sha256: str,
    raw_config: str | Path,
    directory: str | Path,
    fixed_actions: FixedActions | None = None,
) -> Iterator[dict[str, str]]:
    """Online by default. A pinned v0 comparison permits one draw with no resume."""
    env = prepare(
        hf_ckpt_path,
        receipt_sha256=receipt_sha256,
        raw_config=raw_config,
        directory=directory,
        fixed_actions=fixed_actions,
    )
    previous = {key: os.environ.get(key) for key in env}
    try:
        os.environ.update(env)
        yield env
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _verify_local(plan: dict, root: Path, files: dict[str, str]) -> None:
    side = Path(plan["sidecar"])
    before = _stamps(root)
    if before != plan["stamps"] or before.keys() != files.keys() or compact_digest(files) != plan["policy_sha256"]:
        raise ValueError("Mini Base snapshot was replaced after controller verification")
    for name in (*ASSETS, TIKTOKEN, "config.json", INDEX):
        if _sha_file(root / name) != files[name]:
            raise ValueError(f"Changed Mini Base asset {name}")
    expected = {**ASSETS, "config.json": plan["server_config_sha256"]}
    if _stamps(side).keys() != expected.keys() or any(_sha_file(side / k) != v for k, v in expected.items()):
        raise ValueError("Changed Mini Base tokenizer or sidecar configuration")
    if _stamps(root) != before:
        raise ValueError("Mini Base snapshot changed during verification")


def _verified_plan(hf_ckpt_path: str | Path | None) -> dict:
    env = environment()
    if not env:
        raise ValueError("Mini Base image GRPO requires an activated B serving plan")
    plan = _read(Path(env[PLAN_ENV]), env[SHA_ENV])
    root = Path(plan["source"])
    if hf_ckpt_path is not None and Path(hf_ckpt_path).resolve(strict=True) != root:
        raise ValueError("Mini Base serving plan refers to a different HF checkpoint")
    receipt, evidence = _evidence(root, Path(plan["sidecar"]).parent, plan["receipt_sha256"])
    kind = "formal" if receipt.get("format") in _FORMAL_FORMATS else "development"
    pair = plan.get(f"{kind}_pair")
    if evidence is not None:
        if not pair or pair["evidence"] != str(evidence) or {"formal_pair", "development_pair"} <= plan.keys():
            raise ValueError("Mini Base evidence changed after controller verification")
        if _stamps(root.parent / "draft") != pair["stamps"]:
            raise ValueError(f"Mini Base {kind} draft changed after controller verification")
    elif "formal_pair" in plan or "development_pair" in plan:
        raise ValueError("Mini Base evidence changed after controller verification")
    if receipt["inventory_sha256"] != plan["inventory_sha256"]:
        raise ValueError("Mini Base inventory identity mismatch")
    return plan


def verified_export(hf_ckpt_path: str | Path | None = None) -> tuple[dict, dict]:
    plan = _verified_plan(hf_ckpt_path)
    root = Path(plan["source"])
    pair = plan.get("formal_pair") or plan.get("development_pair")
    folder = Path(pair["evidence"]) if pair else root.parent
    inventory = _read(folder / "inventory.json", plan["inventory_sha256"])
    _verify_local(plan, root, inventory["files"])
    return plan, inventory


def verified_assets(hf_ckpt_path: str | Path) -> dict[str, str]:
    """Return all HF assets after stat identity and small-file verification on this worker."""
    return verified_export(hf_ckpt_path)[1]["files"]


def verified_receipt_sha256(hf_ckpt_path: str | Path) -> str:
    return _verified_plan(hf_ckpt_path)["receipt_sha256"]


def verified_fixed_actions(hf_ckpt_path: str | Path) -> FixedActions | None:
    """Expose the pinned capture identity separately from online checkpoint lineage."""
    plan = _verified_plan(hf_ckpt_path)
    if plan["fixed_actions"] is None:
        return None
    from titaninfra.rl.services.fixed_actions import FixedActions

    # Only the controller and consuming workers hash the capture itself. All other actors
    # verify the file identity sealed by the controller before deriving the task digest.
    fixed = plan["fixed_actions"]
    if fixed["receipt_sha256"] != plan["receipt_sha256"] or _fixed_stamp(Path(fixed["path"])) != fixed["stamp"]:
        raise ValueError("Fixed v0 actions must remain immutable and bound to this B export")
    return FixedActions(path=fixed["path"], sha256=fixed["sha256"], receipt_sha256=fixed["receipt_sha256"])


def verify_trainer_origin(engine: Any, hf_ckpt_path: str, *, loaded: bool) -> None:
    """Check the read selected by TorchTitan, including step-zero DCP precedence."""
    if loaded is not True:
        raise ValueError("Mini Base trainer did not load its initial policy")
    if engine.num_completed_steps > 0:
        # The mirrored RL state and sidecar own continuation checks.
        return
    manager = engine.checkpointer
    path = getattr(manager, "loaded_hf_path", None)
    if not path or not manager.initial_load_model_only or Path(path).resolve() != Path(hf_ckpt_path).resolve():
        raise ValueError("Mini Base policy version zero must load the activated HF export")
    verified_assets(hf_ckpt_path)


def launch_spec(
    config: Any, generator: Any, hf_ckpt_path: str
) -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Validate the image route before worker spawn. The source never points at the packed model."""
    from titaninfra.rl.weights.inkling_hf import CONFIG_ENV, SOURCE_ENV

    if (
        config.model.name != "inkling2_loop/Mini"
        or not generator.image_inputs
        or generator.inkling2_dspark is not None
        or generator.inkling2_single_decode_split
        or not generator.enforce_eager
        or generator.async_scheduling
        or not generator.enable_prefix_caching
        or not generator.inkling2_r3_cache_isolation
        or not config.algorithm.expert_replay.enabled
        or generator.stop_token_ids != (199999,)
        or config.weights.backend != "nccl"
        or not config.weights.match_inkling2_hf_export_dtypes
        or config.weights.verification_mode != "full"
        or not generator.enable_sleep_mode
        or generator.sleep_level != 1
        or generator.sleep_preserve_parameter_names != ["visual.*"]
    ):
        raise ValueError("Mini Base image GRPO requires eager TP1, isolated ordered R3 and mixed-precision NCCL")
    plan, _ = verified_export(hf_ckpt_path)
    if pair := plan.get("formal_pair") or plan.get("development_pair"):
        draft = config.mtp
        if "formal_pair" in plan and draft is None:
            raise ValueError("Formal Mini Base image GRPO requires the paired SFT draft")
        if config.train.optimizer.name != "DistMuon" or (
            draft is not None
            and (
                draft.warm_start_manifest_sha256 != pair["manifest_sha256"]
                or not draft.warm_start_path
                or Path(draft.warm_start_path).is_symlink()
                or Path(draft.warm_start_path).resolve() != Path(plan["source"]).parent / "draft"
            )
        ):
            raise ValueError("Mini Base requires native DistMuon and the paired SFT draft when enabled")
    initial = config.train.initial_load_path
    if (
        (
            initial is not None
            and (not config.train.initial_load_in_hf or Path(initial).resolve() != Path(plan["source"]))
        )
        or config.train.initial_load_model_only is False
        or config.train.exclude_from_loading
    ):
        raise ValueError("Mini Base requires the complete activated HF policy. Omit train.initial_load_path.")
    if plan["fixed_actions"] is not None and (
        config.train.steps != 1
        or config.train.resume_from
        or config.resources.rollout_workers != 4
        or (config.algorithm.num_prompts_per_step, config.algorithm.group_size) != (4, 4)
    ):
        raise ValueError("Fixed Mini Base v0 actions require one fresh draw with four workers and no resume")
    side = plan["sidecar"]
    args = (
        "--tokenizer",
        side,
        "--hf-config-path",
        side,
        "--generation-config",
        side,
        "--load-format",
        LOADER,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--limit-mm-per-prompt",
        '{"image":1}',
    )
    env = {**environment(), CONFIG_ENV: "", SOURCE_ENV: "", "VLLM_USE_V2_MODEL_RUNNER": "1"}
    return side, args, tuple(env.items())
