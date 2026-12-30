"""Bind TorchTitan's native two-source restore to one base and adapter recipe."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
from titaninfra.config import LoRAConfig
from titaninfra.lora import audit_lora_parameters
from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

_KEY = "titaninfra_lora"
_REQUIRED = {"optimizer", "lr_scheduler", "train_state", "dataloader"}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_lora_identity(keys: Mapping, expected_sha256: str) -> None:
    """The identity is in the DCP plan itself. Reject stale, extra or missing identities."""
    key = f"{_KEY}.{expected_sha256}"
    tags = {name for name in keys if name == _KEY or name.startswith(_KEY + ".")}
    if (
        not re.fullmatch("[0-9a-f]{64}", expected_sha256)
        or tags != {key}
        or not isinstance(keys[key], dcp.BytesStorageMetadata)
    ):
        raise ValueError("LoRA checkpoint has a different or unverifiable base or adapter recipe")


def _snapshot(path: Path, from_hf: bool) -> dict[str, tuple[int, ...]]:
    """Identify the actual local reader inputs, including HF cache symlink targets."""
    if from_hf:
        weights = sorted(path.glob("*.safetensors"))
        index = path / "model.safetensors.index.json"
        if index.exists():
            names = set(json.loads(index.read_bytes())["weight_map"].values())
            if not names or names != {weight.name for weight in weights}:
                raise ValueError("LoRA HF base weight map and shards disagree")
            weights.append(index)
        elif [p.name for p in weights] != ["model.safetensors"]:
            raise ValueError("LoRA HF base needs one model.safetensors or a complete shard index")
        weights.append(path / "config.json")
    else:
        weights = sorted(path.glob("*.distcp"))
        if not weights:
            raise ValueError("LoRA base requires a complete local DCP")
        weights.append(path / ".metadata")
    result = {}
    for file in weights:
        info = file.stat()
        result[file.name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return result


def _metadata(path: Path):
    """Require a complete native shard inventory before copying any base tensor."""
    files = _snapshot(path, False)
    metadata = dcp.FileSystemReader(path).read_metadata()
    for record in metadata.storage_data.values():
        shard = record.relative_path
        if (
            shard not in files
            or not shard.endswith(".distcp")
            or record.offset < 0
            or record.length <= 0
            or record.offset + record.length > files[shard][2]
        ):
            raise ValueError("LoRA DCP references a missing or truncated shard")
    return metadata.state_dict_metadata


def _check_views(manager, lora):
    """Require exact native views including aliases and persistent buffers."""
    step = manager.states["model"]
    if len(step.model) != 1:
        raise ValueError("LoRA checkpoint ownership needs a complete unpartitioned model hierarchy")
    (model,) = step.model
    report = audit_lora_parameters(model, lora)
    params = set(dict(model.named_parameters(remove_duplicate=False)))
    state = model.state_dict()
    buffers = state.keys() - params
    if not params <= state.keys() or not buffers <= dict(model.named_buffers(remove_duplicate=False)).keys():
        raise ValueError("LoRA checkpoint requires identifiable parameter and buffer paths")
    trainable = set(report["trainable_paths"])
    factors = {
        (path + "." if path else "") + name + ".weight" for path, names in report["factors"].items() for name in names
    }
    if (
        set(step.state_dict()) != trainable | buffers
        or set(manager._resume_base_model_view.state_dict()) != (params - trainable) | buffers
        or set(manager._fresh_start_model_view.state_dict()) != state.keys() - factors
        or any(key.split(".", 1)[0] in manager.states.keys() | {_KEY} for key in state)
    ):
        raise ValueError("LoRA checkpoint views disagree with physical adapter and base ownership")
    schema = {name: (tuple(t.shape), str(t.dtype)) for name, t in state.items()}
    return report, schema


@dataclass(frozen=True, slots=True)
class LoRABinding:
    """Only content, logical tensor schema and ownership contribute to the portable identity."""

    path: Path
    from_hf: bool
    base_sha256: str
    sha256: str
    trainable_paths: tuple[str, ...]
    _files: dict[str, tuple[int, ...]]

    @classmethod
    def create(cls, manager, lora: LoRAConfig) -> LoRABinding:
        report, schema = _check_views(manager, lora)
        root = Path(manager.initial_load_path).resolve(strict=True)
        hf = manager.initial_load_in_hf
        files = _snapshot(root, hf)
        if not hf:
            keys = _metadata(root)
            if any(name.startswith(_KEY + ".") for name in keys):
                raise ValueError("An adapter checkpoint cannot supply a LoRA base")
            for name, tensor in manager._fresh_start_model_view.state_dict().items():
                if getattr(keys.get(name), "size", None) != tensor.shape:
                    raise ValueError(f"LoRA base DCP is missing or incompatible at {name}")
        source = {
            key: read_checkpoint_hash((root / key).resolve(strict=True), nonempty=not key.endswith(".distcp"))
            for key in files
        }
        base = _digest({"hf": hf, "files": source})
        trainable = tuple(sorted(report["trainable_paths"]))
        request = lora.model_dump(mode="json")
        for key in ("target_modules", "trainable_modules"):
            if request.get(key):
                request[key] = sorted(request[key])
        identity = _digest(
            {
                "version": 1,
                "base": base,
                "lora": request,
                "trainable": trainable,
                "aliases": report["aliases"],
                "schema": schema,
            }
        )
        binding = cls(root, hf, base, identity, trainable, files)
        binding.verify()
        return binding

    def verify(self) -> None:
        if _snapshot(self.path, self.from_hf) != self._files:
            raise ValueError("LoRA base files changed after verification")

    def check_base_read(self, manager, states, checkpoint_id, *, from_hf, from_quantized, resume: bool) -> None:
        view = manager._resume_base_model_view if resume else manager._fresh_start_model_view
        if (
            set(states) != {"model"}
            or states["model"] is not view
            or view is None
            or Path(checkpoint_id).resolve(strict=True) != self.path
            or from_hf is not self.from_hf
            or from_quantized
        ):
            raise ValueError("LoRA restore did not request the verified native base view")
        self.verify()


def _agree(check):
    """Propagate local failures before any rank enters the next native DCP collective."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return check()
    try:
        result = (True, check())
    except Exception as exc:
        result = (False, str(exc))
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, result)
    for valid, value in results:
        if not valid:
            raise ValueError(f"LoRA checkpoint verification failed: {value}")
    if any(other != result for other in results):
        raise ValueError("LoRA base, adapter recipe or selected checkpoint differs across ranks")
    return result[1]


class LoRACheckpointManager(TitanInfraCheckpointManager):
    """Keep native model views, DCP, optimizer and loader handling. Verify the two reads in order."""

    @dataclass(kw_only=True, slots=True)
    class Config(TitanInfraCheckpointManager.Config):
        lora: LoRAConfig

        def __post_init__(self):
            TitanInfraCheckpointManager.Config.__post_init__(self)
            if (
                not self.initial_load_path
                or not self.initial_load_model_only
                or not self.model_param_checkpoint_type_map
            ):
                raise ValueError("LoRA needs a base, native views and initial_load_model_only=True")
            if self.exclude_from_loading or self.last_save_model_only or self.last_save_in_hf:
                raise ValueError("LoRA needs complete training checkpoints and restore without exclusions")
            if self.initial_load_in_hf_quantized or "://" in self.initial_load_path or "://" in self.folder:
                raise ValueError("LoRA needs a local unquantized base and local DCP output")

    def __init__(self, config: Config, **kwargs):
        super().__init__(config=config, **kwargs)

        def bind():
            if _KEY in self.states or not _REQUIRED <= self.states.keys():
                raise ValueError("LoRA checkpoint requires the native training states and a reserved identity key")
            self.lora_binding = LoRABinding.create(self, config.lora)
            return self.lora_binding.sha256

        try:
            _agree(bind)
        except BaseException:
            self.close()
            raise
        self.states[_KEY] = {self.lora_binding.sha256: True}
        self._phase = "unloaded"
        self._resume: Path | None = None

    def _check_step(self, path):
        keys = _metadata(path)
        check_lora_identity(keys, self.lora_binding.sha256)
        roots = {name.split(".", 1)[0] for name in keys}
        model = self.states["model"].state_dict()
        extras = self.states.keys() - {"model"}
        if not _REQUIRED <= roots or {name for name in keys if name.split(".", 1)[0] not in extras} != model.keys():
            raise ValueError("LoRA training checkpoint has missing states or unexpected model keys")
        for name, tensor in model.items():
            field = keys[name]
            if getattr(field, "size", None) != tensor.shape or field.properties.dtype != tensor.dtype:
                raise ValueError(f"LoRA checkpoint tensor is incompatible at {name}")

    def load(self, step: int = -1) -> bool:
        # Check the actual selected step before even the frozen base can be copied.
        # Grain may defer both reads until it has compared the requests on every rank.
        def plan():
            self.lora_binding.verify()
            selected = self._find_load_step() if step == -1 else step
            if selected == 0:
                raise ValueError("LoRA cannot resume from a step-0 seed in the output folder")
            self._resume = Path(self._create_checkpoint_id(selected)).resolve() if selected > 0 else None
            if self._resume is not None:
                self._check_step(self._resume)
            return selected

        self._phase = "base"
        return super().load(step=_agree(plan))

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        def check():
            if self._phase == "base":
                self.lora_binding.check_base_read(
                    self,
                    states,
                    checkpoint_id,
                    from_hf=from_hf,
                    from_quantized=from_quantized,
                    resume=self._resume is not None,
                )
            elif (
                self._phase != "step"
                or self._resume != Path(checkpoint_id).resolve()
                or from_hf
                or from_quantized
                or set(states) != set(self.states)
                or any(states[name] is not value for name, value in self.states.items())
            ):
                raise ValueError("LoRA restore must read the selected training step after the base")
            else:
                self._check_step(self._resume)
            return self._phase

        _agree(check)
        reader = super()._load_checkpoint
        if self._phase == "step":
            reader(states, checkpoint_id, from_hf=False, from_quantized=False)
            self._phase = "ready"
            return

        def read_base():
            # TorchTitan's ModelWrapper uses strict=False for partial views.
            # An HF adapter that drops a key must never leave an initialized
            # parameter in place of the original frozen weight.
            view = states["model"]
            expected = {name: tensor.shape for name, tensor in view.state_dict().items()}
            seen = False

            def check_native(module, tensors, prefix, *_):
                nonlocal seen
                if (
                    seen
                    or prefix
                    or tensors.keys() != expected.keys()
                    or any(getattr(tensors[key], "shape", None) != size for key, size in expected.items())
                ):
                    raise ValueError("LoRA base reader returned an incomplete or incompatible native view")
                seen = True

            with view.model[0].register_load_state_dict_pre_hook(check_native):
                reader(states, checkpoint_id, from_hf=from_hf, from_quantized=False)
            if not seen:
                raise ValueError("LoRA base reader did not apply the native model view")
            self.lora_binding.verify()

        _agree(read_base)
        self._phase = "step" if self._resume is not None else "ready"

    def _flattened_model_states_sd(self, state_dict=None):
        if state_dict is None and (self._phase != "ready" or self.states.get(_KEY) != {self.lora_binding.sha256: True}):
            raise ValueError("LoRA checkpoint save requires a verified base and completed native restore")
        return super()._flattened_model_states_sd(state_dict)
