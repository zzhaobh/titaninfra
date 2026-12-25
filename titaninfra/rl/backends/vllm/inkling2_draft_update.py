"""Paused TP1 factory-layout draft installation for pinned vLLM workers."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.http import raise_for_api_error
from titaninfra.rl.backends.vllm.inkling2_dspark import (
    MTP_SHA256,
    _file_stamp,
    _fold_readback,
    _is_sha256,
    verify_production_worker,
)
from titaninfra.rl.inkling2_draft import is_full_mini_draft_count
from titaninfra.rl.inkling2_draft_publication import (
    WARM_BOOTSTRAP_ENV,
    WARM_TARGET_PAIR_ENV,
    warm_target_pair_sha256,
)

DRAFT_ROOT_ENV = "TITANINFRA_INKLING2_DRAFT_ROOT"
_FIELDS = ("basename", "draft_receipt", "model_sha256", "manifest_sha256", "target_inventory_sha256")
_RECEIPT_FIELDS = ("policy_version", "draft_version", "asset_sha256", "recipe_sha256")
# Mirrors Inkling2DSparkModel._stacked. Its order is also the TP1 row
# order in each packed resident parameter and is checked before use.
_STACKED = (
    (".q_proj.", ".qkv_proj.", "q"),
    (".k_proj.", ".qkv_proj.", "k"),
    (".v_proj.", ".qkv_proj.", "v"),
    (".k_proj_ctx.", ".kv_proj_ctx.", 0),
    (".v_proj_ctx.", ".kv_proj_ctx.", 1),
    (".gate_proj.", ".gate_up_proj.", 0),
    (".up_proj.", ".gate_up_proj.", 1),
)
_COMPARE_BYTES = 4 << 20


def _request(data, *, joint=False, bootstrap=False):
    # In joint mode the worker computes and binds the target inventory in this RPC.
    fields = _FIELDS[:-1] if joint else _FIELDS
    if bootstrap:
        fields = (*fields, "warm_start_manifest_sha256")
    if not isinstance(data, dict) or set(data) != set(fields):
        raise ValueError("Invalid Inkling online draft request fields")
    receipt = data["draft_receipt"]
    if not isinstance(receipt, dict) or set(receipt) != set(_RECEIPT_FIELDS):
        raise ValueError("Invalid committed trainer draft receipt")
    policy, draft = receipt["policy_version"], receipt["draft_version"]
    if (
        type(policy) is not int
        or (policy != 0 if bootstrap else policy < 1)
        or type(draft) is not int
        or not 0 <= draft <= policy
    ):
        raise ValueError("Invalid Inkling online draft versions")
    basename = f"policy-{policy}-draft-{draft}"
    if data["basename"] != basename or receipt["asset_sha256"] != MTP_SHA256:
        raise ValueError("Draft directory or original factory source does not match the committed receipt")
    if not all(_is_sha256(data[key]) for key in fields[2:]) or not _is_sha256(receipt["recipe_sha256"]):
        raise ValueError("Invalid Inkling online draft digests")
    return data


def _artifact_dir(basename):
    value = os.environ.get(DRAFT_ROOT_ENV)
    if not value or not Path(value).is_absolute():
        raise ValueError("Inkling online draft installation is disabled without an absolute draft root")
    root = Path(value).resolve(strict=True)
    directory = root / basename
    if root == root.parent or not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected an immutable published draft directory under the configured draft root")
    for name in ("config.json", "manifest.json", "mtp.safetensors"):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular published draft file for {name}")
    return directory


def _check_progress(previous, request):
    if previous is None:
        return
    before = previous["draft_receipt"]
    after = request["draft_receipt"]
    if (
        request["model_sha256"] != previous["model_sha256"]
        or after["recipe_sha256"] != before["recipe_sha256"]
        or after["policy_version"] < before["policy_version"]
        or after["draft_version"] < before["draft_version"]
        or after["draft_version"] - before["draft_version"] > after["policy_version"] - before["policy_version"]
        or (after["policy_version"] == before["policy_version"] and request != previous)
    ):
        raise ValueError("Stale or conflicting Inkling draft publication")


def _inventory_sha256(values):
    if (
        not isinstance(values, dict)
        or not values
        or not all(isinstance(name, str) and name and _is_sha256(digest) for name, digest in values.items())
    ):
        raise ValueError("Expected the complete native target checksum inventory")
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _layout(draft, target, metadata):
    import torch

    if draft._stacked != _STACKED:
        raise ValueError("Unsupported vLLM Inkling draft layout")
    target_storages = {parameter.untyped_storage().data_ptr() for parameter in target.parameters()}
    resident = {
        name: tensor
        for name, tensor in draft.named_parameters()
        if tensor.untyped_storage().data_ptr() not in target_storages
    }
    by_dest = {}
    for name, data in metadata.items():
        destination = f"model.{name}"
        order = -1
        for shard_index, (original, packed, _) in enumerate(_STACKED):
            if original in destination:
                destination = destination.replace(original, packed)
                order = shard_index
                break
        if destination not in resident or data["dtype"] != "BF16":
            raise ValueError(f"Draft input is not a private BF16 parameter: {name}")
        by_dest.setdefault(destination, []).append((order, name, tuple(data["shape"])))
    if by_dest.keys() != resident.keys():
        raise ValueError("Published draft tensor inventory does not cover every private resident parameter")

    layout = {}
    for destination, items in by_dest.items():
        parameter = resident[destination]
        if parameter.dtype != torch.bfloat16 or not parameter.is_contiguous():
            raise ValueError(f"Unsupported resident BF16 parameter layout: {destination}")
        if items[0][0] == -1 and len(items) != 1:
            raise ValueError(f"Ambiguous nonpacked draft parameter: {destination}")
        if items[0][0] != -1:
            expected = [idx for idx, (_, packed, _) in enumerate(_STACKED) if packed in destination]
            if sorted(order for order, _, _ in items) != expected:
                raise ValueError(f"Incomplete packed draft parameter: {destination}")
        offset = 0
        for _, name, shape in sorted(items):
            if not shape or shape[1:] != tuple(parameter.shape[1:]) or shape[0] <= 0:
                raise ValueError(f"Incompatible published tensor shape: {name}")
            layout[name] = (parameter, offset, shape)
            offset += shape[0]
        if offset != parameter.shape[0]:
            raise ValueError(f"Incomplete resident parameter coverage: {destination}")
    return layout, set(resident)


def _chunks(source, layout):
    for name, (tensor, offset, shape) in sorted(layout.items()):
        sliced = source.get_slice(name)
        row_bytes = tensor[0].numel() * tensor.element_size()
        rows = max(1, _COMPARE_BYTES // row_bytes)
        for start in range(0, shape[0], rows):
            stop = min(start + rows, shape[0])
            yield name, sliced[start:stop], tensor.detach()[offset + start : offset + stop]


def _check_source(source, layout):
    import torch

    if set(source.keys()) != set(layout):
        raise ValueError("Draft file tensor keys changed after export verification")
    for name, wire, _ in _chunks(source, layout):
        if wire.dtype != torch.bfloat16 or not bool(torch.isfinite(wire).all()):
            raise ValueError(f"Invalid BF16 draft input values: {name}")


def _compare_resident(source, layout):
    import torch

    digests = {}
    for name, wire, resident in _chunks(source, layout):
        expected = wire.contiguous().view(torch.uint8)
        actual = resident.cpu().contiguous().view(torch.uint8)
        if not torch.equal(expected, actual):
            raise ValueError(f"Online draft resident values differ from the safetensors export: {name}")
        if name not in digests:
            digests[name] = hashlib.sha256()
        digests[name].update(actual.numpy())
    return _inventory_sha256({name: digest.hexdigest() for name, digest in digests.items()})


def run_online_draft_update(
    worker, manifest_json: str, *, install: bool, joint: bool = False, bootstrap: bool = False
) -> dict:
    """Install an immutable published draft while the controller holds its pause barrier."""
    if not isinstance(manifest_json, str) or len(manifest_json) > 8192:
        raise ValueError("Expected bounded serialized Inkling draft request metadata")
    if joint and not install:
        raise ValueError("Joint target verification is only valid during draft installation")
    request = _request(json.loads(manifest_json), joint=joint, bootstrap=bootstrap)
    if bootstrap and request["warm_start_manifest_sha256"] != os.environ.get(WARM_BOOTSTRAP_ENV):
        raise ValueError("SFT draft bootstrap is not enabled for this worker and manifest")
    expected_pair = os.environ.get(WARM_TARGET_PAIR_ENV) if joint and bootstrap else None
    if joint and bootstrap and not _is_sha256(expected_pair):
        raise ValueError("Joint SFT bootstrap requires an independently calibrated target pair")
    directory = _artifact_dir(request["basename"])
    if worker._weight_update_active or worker._incomplete_weight_updates:
        raise ValueError("A vLLM weight update is currently active or incomplete")
    previous = getattr(worker, "_titaninfra_online_draft", None)
    if bootstrap and install and previous is not None:
        raise ValueError("SFT draft bootstrap was already installed")
    if not joint:
        _check_progress(previous["request"] if previous is not None else None, request)
        if not install and (previous is None or request != previous["request"]):
            raise ValueError("Requested Inkling draft has not been installed on this worker")

    runner = worker.model_runner
    draft = runner.get_draft_model()
    target = runner.get_model()
    if (
        type(draft).__name__ != "Inkling2DSparkModel"
        or type(target).__name__ != "Inkling2LoopForRL"
        or worker.parallel_config.world_size != 1
        or not worker.model_config.enforce_eager
    ):
        raise ValueError("Online draft installation requires the eager TP1 native Inkling Mini pair")
    raw = Path(worker.model_config.model).resolve(strict=True)
    configured_draft = Path(runner.speculative_config.draft_model_config.model).resolve(strict=True)
    if configured_draft != raw:
        raise ValueError("Online draft installation requires the original packed target/drafter source")
    language = target.get_language_model()
    if (
        draft.lm_head.weight.data_ptr() != language.lm_head.weight.data_ptr()
        or draft.model.embed_tokens.weight.data_ptr() != language.model.embed_tokens.weight.data_ptr()
        or draft.model.embed_norm.weight.data_ptr() != language.model.embed_norm.weight.data_ptr()
    ):
        raise ValueError("Missing the original target aliases for the resident Inkling draft")

    start = time.monotonic()
    from safetensors import safe_open

    from titaninfra.rl.inkling2_draft_export import verify_draft_export

    path = directory / "mtp.safetensors"
    stamp = _file_stamp(path)
    manifest = verify_draft_export(
        directory,
        expected_receipt=request["draft_receipt"],
        model_sha256=request["model_sha256"],
        expected_manifest_sha256=request["manifest_sha256"],
    )
    digest = manifest["files"]["mtp.safetensors"]["sha256"]
    if (
        previous is not None
        and request["draft_receipt"]["draft_version"] == previous["request"]["draft_receipt"]["draft_version"]
        and digest != previous["draft_sha256"]
    ):
        raise ValueError("Draft weights changed without advancing the draft version")
    layout, destinations = _layout(draft, target, manifest["tensors"])
    if not is_full_mini_draft_count(len(layout)):
        raise ValueError("Unexpected Inkling Mini draft source tensor count")
    target_start = time.monotonic()
    # The normal checksum middleware is bypassed by the joint collective RPC.
    # Joint publication scans once. Both staged modes drain before any draft write.
    # The independent draft path keeps its second, stock target check.
    mode = "stock"
    if joint:
        from titaninfra.rl.backends.vllm.digest_extension import FULL_CHECKSUM_MODE_ENV

        mode = os.environ.get(FULL_CHECKSUM_MODE_ENV, "stock")
    if mode != "stock":
        from titaninfra.rl.backends.vllm.full_checksum import _is_readback_mode

        if not _is_readback_mode(mode):
            raise ValueError(f"Unknown joint Inkling target checksum mode: {mode!r}")
        checksums = worker.titaninfra_full_checksum(f"joint-{request['basename']}")
    else:
        checksums = worker.compute_weight_checksums()
    actual_target = _inventory_sha256(checksums)
    target_seconds = time.monotonic() - target_start
    if expected_pair is not None and warm_target_pair_sha256(request["model_sha256"], actual_target) != expected_pair:
        raise ValueError("SFT draft bootstrap target does not match the independently calibrated target pair")
    if joint:
        request = {**request, "target_inventory_sha256": actual_target}
        _check_progress(previous["request"] if previous is not None else None, request)
    if actual_target != request["target_inventory_sha256"]:
        raise ValueError("Online draft target checksum does not match the published target")
    write = install and (previous is None or digest != previous["draft_sha256"])
    with safe_open(path, framework="pt", device="cpu") as tensors:
        if _file_stamp(path) != stamp:
            raise ValueError("Online draft file changed during publication")
        if write:
            _check_source(tensors, layout)
        # An incomplete load or failed resident verification fences sampling.
        # A healthy idempotent recheck changes no model parameter.
        worker._incomplete_weight_updates.add(True)
        if write:
            loaded = draft.load_weights((name, tensors.get_tensor(name)) for name in sorted(layout))
            if loaded != destinations:
                raise ValueError("Native Inkling draft loader did not report the complete private parameter inventory")
            draft.refresh_derived_weights()
        resident_sha = _compare_resident(tensors, layout)
        if _file_stamp(path) != stamp:
            raise ValueError("Online draft file changed during verification")

    # The full resident draft comparison above is authoritative for every
    # native input key, while this preserves the existing topology/alias proof.
    receipt = worker.titaninfra_benchmark_dspark()
    placement = worker.titaninfra_weight_channel()
    if receipt.get("pid") != placement["pid"]:
        raise ValueError("Inkling draft and target placement receipts came from different workers")
    receipt.update(
        host=placement["host"],
        gpu_uuid=placement["gpu_uuid"],
        shared_embedding_norm=draft.model.embed_norm.weight.data_ptr() == language.model.embed_norm.weight.data_ptr(),
        fold=_fold_readback(draft, language.lm_head.weight),
    )
    verify_production_worker(receipt, raw, manifest)
    worker._incomplete_weight_updates.discard(True)
    if install and (previous is None or request != previous["request"]):
        worker._titaninfra_online_draft = {"request": request, "draft_sha256": digest}
    return {
        **request,
        "draft_sha256": digest,
        "resident_draft_sha256": resident_sha,
        "verified_tensors": len(layout),
        "installed_weights": write,
        "target_checksum_seconds": target_seconds,
        **({"target_checksums": checksums} if joint else {}),
        "draft_load_verify_seconds": time.monotonic() - start - target_seconds,
        "worker": receipt,
    }


async def _worker_rpc(weight_client, request, method, *, joint=False, bootstrap=False):
    _request(request, joint=joint, bootstrap=bootstrap)
    timeout = weight_client._config.weight_request_timeout_seconds or weight_client._config.control_timeout_seconds
    payload = await weight_client._post(
        "/collective_rpc",
        {"method": method, "args": [json.dumps(request, sort_keys=True)], "timeout": timeout},
        transport=weight_client._weight_transport,
    )
    raise_for_api_error(payload)
    rows = payload.get("results") if isinstance(payload, dict) else None
    if (
        not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], dict)
        or any(rows[0].get(key) != value for key, value in request.items())
        or not _is_sha256(rows[0].get("resident_draft_sha256"))
        or not _is_sha256(rows[0].get("draft_sha256"))
        or not is_full_mini_draft_count(rows[0].get("verified_tensors"))
    ):
        raise VLLMResponseError("Invalid single-worker Inkling online draft verification receipt")
    placement = rows[0].get("worker")
    if (
        not isinstance(placement, dict)
        or type(placement.get("pid")) is not int
        or placement["pid"] <= 0
        or any(not isinstance(placement.get(name), str) or not placement[name] for name in ("host", "gpu_uuid"))
    ):
        raise VLLMResponseError("Invalid worker placement in the Inkling online draft verification receipt")
    if joint:
        try:
            digest = _inventory_sha256(rows[0].get("target_checksums"))
        except ValueError as exc:
            raise VLLMResponseError("Missing or malformed joint target inventory") from exc
        if digest != rows[0].get("target_inventory_sha256"):
            raise VLLMResponseError("Joint target inventory does not match the worker's draft receipt")
    return rows[0]


async def verify_target_and_install_draft(weight_client, export):
    """Return all native target checksums from the same RPC that installed the draft."""
    return await _worker_rpc(weight_client, export, "titaninfra_verify_target_and_install_inkling2_dspark", joint=True)


async def install_online_draft(weight_client, request):
    """Install and verify one complete draft against the paused target."""
    return await _worker_rpc(weight_client, request, "titaninfra_install_inkling2_dspark")


async def verify_online_draft(weight_client, request):
    """Read-only recheck of the same installed target and draft pair."""
    return await _worker_rpc(weight_client, request, "titaninfra_verify_inkling2_dspark")


async def install_warm_bootstrap_draft(weight_client, request):
    """Install the pinned SFT draft exactly once at startup."""
    return await _worker_rpc(weight_client, request, "titaninfra_install_inkling2_warm_bootstrap", bootstrap=True)


async def verify_target_and_install_warm_bootstrap(weight_client, request):
    """Use one complete target scan for the born and warm draft proofs."""
    return await _worker_rpc(
        weight_client,
        request,
        "titaninfra_verify_target_and_install_inkling2_warm_bootstrap",
        joint=True,
        bootstrap=True,
    )


async def verify_warm_bootstrap_draft(weight_client, request):
    """Read back the same installed startup draft while paused."""
    return await _worker_rpc(weight_client, request, "titaninfra_verify_inkling2_warm_bootstrap", bootstrap=True)
