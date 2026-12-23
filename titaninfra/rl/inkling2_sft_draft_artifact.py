"""Immutable FP32 Mini SFT draft and private AdamW checkpoint."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from titaninfra.rl.inkling2_draft import MINI_CONFIG_SHA256, MINI_DRAFT_SHA256
from titaninfra.rl.inkling2_draft_export import _canonical_json, _file_receipt, _fsync, _sha256, _stamp

_WEIGHTS = "training.safetensors"
_MANIFEST = "manifest.json"
WARM_START_READBACK_NAME = "mtp-sft-warm-start-v0.json"
_SLOTS = {"step", "exp_avg", "exp_avg_sq"}
_FACTORY = {"mtp_sha256": MINI_DRAFT_SHA256, "config_sha256": MINI_CONFIG_SHA256}


def _layout(runtime):
    receipt = runtime.receipt(0)
    if receipt["draft_version"] != 0 or receipt["asset_sha256"] != MINI_DRAFT_SHA256:
        raise ValueError("offline draft artifact requires an independent Mini runtime at the factory policy version")
    recipe = _sha256(receipt["recipe_sha256"])
    decoder = runtime.decoder.state_dict()
    optimizer = runtime.optimizer.state_dict()
    slots = optimizer["state"]
    expected_ids = [index for group in optimizer["param_groups"] for index in group["params"]]
    if len(expected_ids) != len(set(expected_ids)) or set(slots) != set(expected_ids):
        raise ValueError("incomplete private AdamW state")
    tensors = {f"decoder.{name}": tensor for name, tensor in decoder.items()}
    for index, state in slots.items():
        if set(state) != _SLOTS:
            raise ValueError("unexpected private AdamW tensor slots")
        tensors.update({f"adamw.{index}.{name}": tensor for name, tensor in state.items()})
    if not tensors or any(t.dtype != torch.float32 or t.layout != torch.strided for t in tensors.values()):
        raise ValueError("offline SFT draft requires FP32 dense decoder and AdamW tensors")
    return decoder, optimizer, tensors, recipe


def _validated_tensor(name, tensor, reference, step):
    if tensor.shape != reference.shape or tensor.dtype != reference.dtype or not torch.isfinite(tensor).all():
        raise ValueError(f"invalid SFT draft tensor layout or values: {name}")
    if name.startswith("adamw.") and name.endswith(".step") and (tensor.ndim or tensor.item() != step):
        raise ValueError(f"private AdamW step differs: {name}")
    if name.startswith("adamw.") and name.endswith(".exp_avg_sq") and (tensor < 0).any():
        raise ValueError(f"negative AdamW second moment: {name}")


def save_sft_draft(path: Path, runtime, *, source: dict, step: int) -> dict:
    """Save private weights and moments atomically without publishing an RL version."""
    if type(step) is not int or step < 1 or not isinstance(source, dict) or not source:
        raise ValueError("expected a positive private optimizer step and nonempty source identity")
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    _, optimizer, tensors, recipe = _layout(runtime)
    values = {}
    for name, tensor in tensors.items():
        value = tensor.detach().to(device="cpu", copy=True).contiguous()
        _validated_tensor(name, value, tensor, step)
        values[name] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-draft-", dir=path.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        save_file(values, stage / _WEIGHTS)
        manifest = {
            "schema_version": 1,
            "factory_assets": _FACTORY,
            "recipe_sha256": recipe,
            "source": source,
            "optimizer_step": step,
            "adamw_param_groups": optimizer["param_groups"],
            "weights": _file_receipt(stage / _WEIGHTS),
        }
        data = _canonical_json(manifest)
        (stage / _MANIFEST).write_bytes(data)
        for name in (_WEIGHTS, _MANIFEST):
            _fsync(stage / name)
        _fsync(stage, directory=True)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)
        _fsync(path.parent, directory=True)
    return json.loads(data) | {"manifest_sha256": hashlib.sha256(data).hexdigest()}


def _verified_manifest(path, manifest_sha256):
    if path.is_symlink() or not path.is_dir() or {file.name for file in path.iterdir()} != {_WEIGHTS, _MANIFEST}:
        raise ValueError("unexpected SFT draft artifact inventory")
    stamps = {name: _stamp(path / name) for name in (_MANIFEST, _WEIGHTS)}
    data = (path / _MANIFEST).read_bytes()
    if hashlib.sha256(data).hexdigest() != _sha256(manifest_sha256):
        raise ValueError("SFT draft manifest SHA-256 differs")
    manifest = json.loads(data)
    step = manifest.get("optimizer_step")
    if (
        data != _canonical_json(manifest)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("factory_assets") != _FACTORY
        or type(step) is not int
        or step < 1
    ):
        raise ValueError("SFT draft schema, factory or step differs")
    _sha256(manifest.get("recipe_sha256"))
    if _file_receipt(path / _WEIGHTS, expected_stamp=stamps[_WEIGHTS]) != manifest.get("weights"):
        raise ValueError("SFT draft training weights SHA-256 differs")
    return manifest, stamps


def _validated_payload(path, manifest, stamps, expected, *, decoder_only=False):
    values = {}
    with safe_open(path / _WEIGHTS, framework="pt", device="cpu") as file:
        if set(file.keys()) != expected.keys():
            raise ValueError("SFT draft decoder or optimizer tensor inventory differs")
        for name, reference in expected.items():
            value = file.get_tensor(name)
            _validated_tensor(name, value, reference, manifest["optimizer_step"])
            if not decoder_only or name.startswith("decoder."):
                values[name] = value
        if any(_stamp(path / name) != stamp for name, stamp in stamps.items()):
            raise ValueError("SFT draft artifact changed during verification")
    return values


def restore_sft_draft(path: Path, runtime, *, source: dict, manifest_sha256: str) -> dict:
    """Verify and load a fresh isolated decoder and its private AdamW state."""
    path = Path(path)
    decoder, optimizer, expected, recipe = _layout(runtime)
    if any(state["step"].item() != 0 for state in optimizer["state"].values()):
        raise ValueError("SFT draft restore requires a fresh private AdamW")
    manifest, stamps = _verified_manifest(path, manifest_sha256)
    if (
        manifest["recipe_sha256"] != recipe
        or _canonical_json(manifest.get("source")) != _canonical_json(source)
        or _canonical_json(manifest.get("adamw_param_groups")) != _canonical_json(optimizer["param_groups"])
    ):
        raise ValueError("SFT draft source, recipe or optimizer differs")
    values = _validated_payload(path, manifest, stamps, expected)
    runtime.decoder.load_state_dict({name: values[f"decoder.{name}"] for name in decoder}, strict=True)
    runtime.optimizer.load_state_dict(
        {
            "param_groups": optimizer["param_groups"],
            "state": {
                index: {name: values[f"adamw.{index}.{name}"].clone() for name in _SLOTS}
                for index in optimizer["state"]
            },
        }
    )
    return manifest | {"manifest_sha256": manifest_sha256}


def _warm_start_source(source, target_snapshot_sha256):
    if not isinstance(source, dict) or source.get("target_snapshot_sha256") != _sha256(target_snapshot_sha256):
        raise ValueError("SFT draft target snapshot differs from the fresh RL target")
    ranks = source.get("target_rank_state_sha256")
    request = source.get("request_id")
    if (
        not isinstance(ranks, dict)
        or set(ranks) != {str(rank) for rank in range(8)}
        or not isinstance(request, str)
        or not request.strip()
    ):
        raise ValueError("SFT draft source lacks complete rank or request evidence")
    for value in (*ranks.values(), source.get("rollouts_sha256"), source.get("verified_sft_record_sha256")):
        _sha256(value)


def _tensor_witness(tensor):
    from titaninfra.rl.weights.inkling_hf import tensor_digest

    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": tensor_digest(tensor)}


def _zero_digest(nbytes):
    digest = hashlib.sha256()
    block = bytes(min(nbytes, 8 << 20))
    remaining = nbytes
    while remaining:
        size = min(remaining, len(block))
        digest.update(block[:size])
        remaining -= size
    return digest.hexdigest()


def _warm_start_readback(runtime, expected, optimizer_before, *, manifest_sha256, target_snapshot_sha256):
    """Read the installed FP32 decoder and pristine RL AdamW directly after load."""
    decoder, optimizer, tensors, recipe = _layout(runtime)
    if _canonical_json(optimizer_before["param_groups"]) != _canonical_json(optimizer["param_groups"]):
        raise ValueError("warm-start changed the private RL AdamW parameter groups")
    decoder_witness = {name: _tensor_witness(value) for name, value in decoder.items()}
    if set(expected) != {f"decoder.{name}" for name in decoder_witness} or any(
        witness != _tensor_witness(expected[f"decoder.{name}"]) for name, witness in decoder_witness.items()
    ):
        raise ValueError("warm-start readback differs from the verified SFT decoder")

    parameters = {id(parameter): name for name, parameter in runtime.decoder.named_parameters()}
    optimizer_parameter_names = {}
    for live, saved in zip(runtime.optimizer.param_groups, optimizer["param_groups"], strict=True):
        for parameter, index in zip(live["params"], saved["params"], strict=True):
            if id(parameter) not in parameters or str(index) in optimizer_parameter_names:
                raise ValueError("warm-start AdamW parameter does not belong uniquely to the draft")
            optimizer_parameter_names[str(index)] = parameters[id(parameter)]
    if (
        len(optimizer_parameter_names) != len(parameters)
        or set(optimizer_parameter_names.values()) != set(parameters.values())
        or set(decoder_witness) != set(parameters.values())
    ):
        raise ValueError("warm-start AdamW parameter inventory differs from the decoder")

    optimizer_witness = {}
    zero_digests = {}
    for index, name in optimizer_parameter_names.items():
        for slot in sorted(_SLOTS):
            key = f"adamw.{index}.{slot}"
            tensor = tensors[key]
            expected_shape = [] if slot == "step" else decoder_witness[name]["shape"]
            if list(tensor.shape) != expected_shape:
                raise ValueError(f"warm-start AdamW slot layout differs at {key}")
            witness = _tensor_witness(tensor)
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes not in zero_digests:
                zero_digests[nbytes] = _zero_digest(nbytes)
            if witness["sha256"] != zero_digests[nbytes]:
                raise ValueError(f"warm-start AdamW slot is not bitwise zero at {key}")
            optimizer_witness[key] = witness
    return {
        "schema_version": 1,
        "policy_version": 0,
        "draft_version": 0,
        "manifest_sha256": manifest_sha256,
        "target_snapshot_sha256": target_snapshot_sha256,
        "recipe_sha256": recipe,
        "decoder": decoder_witness,
        "optimizer": optimizer_witness,
        "optimizer_step": 0,
        "adamw_param_groups": optimizer["param_groups"],
        "optimizer_parameter_names": optimizer_parameter_names,
    }


def write_warm_start_readback(readback, output, *, rank):
    """Bind a worker-local v0 readback to its actual fresh training attempt."""
    if type(rank) is not int or rank < 0 or readback is None:
        raise ValueError("SFT warm-start readback requires a valid trainer rank and v0 witness")
    state = getattr(output, "state", None)
    if state is not None and (state.get("role") != "trainer" or state.get("rank") != rank):
        raise ValueError("SFT warm-start readback worker identity differs from the trainer rank")
    identity = output.identity
    path = Path(output.directory) / WARM_START_READBACK_NAME
    payload = readback | {
        "rank": rank,
        "run_id": identity.run_id,
        "attempt": identity.attempt,
        "config_digest": identity.config_digest,
    }
    with path.open("xb") as stream:
        stream.write(_canonical_json(payload))
    _fsync(path)
    _fsync(path.parent, directory=True)


def warm_start_sft_draft(
    path: Path, runtime, *, manifest_sha256: str, target_snapshot_sha256: str, audit_readback: bool = False
) -> dict:
    """Load only an authenticated SFT decoder into an unmodified RL v0 draft."""
    if getattr(runtime, "_sft_draft_warm_started", False):
        raise ValueError("SFT draft warm start already applied")
    if runtime.policy_version != 0 or runtime.version != 0:
        raise ValueError("SFT draft warm start requires fresh RL v0")
    decoder, optimizer, _, _ = _layout(runtime)
    if any(
        state["step"].item() != 0 or state["exp_avg"].any() or state["exp_avg_sq"].any()
        for state in optimizer["state"].values()
    ):
        raise ValueError("SFT draft warm start requires pristine private AdamW")
    path = Path(path)
    manifest, stamps = _verified_manifest(path, manifest_sha256)
    _warm_start_source(manifest.get("source"), target_snapshot_sha256)

    # The artifact's optimizer belongs to the SFT run. Validate its complete
    # layout against decoder parameters without reading RL optimizer settings.
    groups = manifest.get("adamw_param_groups")
    if (
        not isinstance(groups, list)
        or not groups
        or any(not isinstance(group, dict) or not isinstance(group.get("params"), list) for group in groups)
    ):
        raise ValueError("missing SFT AdamW parameter inventory")
    saved_ids = [index for group in groups for index in group["params"]]
    parameters = tuple(runtime.decoder.parameters())
    if (
        len(saved_ids) != len(parameters)
        or any(type(index) is not int or index < 0 for index in saved_ids)
        or len(set(saved_ids)) != len(saved_ids)
    ):
        raise ValueError("invalid SFT AdamW parameter inventory")
    expected = {f"decoder.{name}": value for name, value in decoder.items()}
    step = torch.empty((), dtype=torch.float32)
    for index, parameter in zip(saved_ids, parameters, strict=True):
        expected.update(
            {
                f"adamw.{index}.step": step,
                f"adamw.{index}.exp_avg": parameter,
                f"adamw.{index}.exp_avg_sq": parameter,
            }
        )
    values = _validated_payload(path, manifest, stamps, expected, decoder_only=True)
    runtime.decoder.load_state_dict({name: values[f"decoder.{name}"] for name in decoder}, strict=True)
    if audit_readback:
        runtime.sft_warm_start_readback = _warm_start_readback(
            runtime,
            values,
            optimizer,
            manifest_sha256=manifest_sha256,
            target_snapshot_sha256=target_snapshot_sha256,
        )
    runtime._sft_draft_warm_started = True
    return manifest | {"manifest_sha256": manifest_sha256}
