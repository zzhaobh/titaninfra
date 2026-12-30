"""Synchronous, shared POSIX DCP transactions for Grain."""

import hashlib
import json
import logging
import math
import os
import pickle
import random
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp

from titaninfra.config._dist_muon import (
    KIMI_VL_DIST_MUON_LAYOUT,
    kimi_vl_dist_muon_recipe,
    mini_dist_muon_layout,
    resolve_dist_muon,
    saved_matrix_layout,
    validate_shard_local_muon_resume,
)
from titaninfra.config._dist_muon import muon_recipe as _muon_recipe
from titaninfra.config._execution import Execution, grain_graph_schedule, uses_grain_graph
from titaninfra.config._grain_schedule import execution_settings, layer_rates, text_input_binding
from titaninfra.config._grain_schedule import schedule_recipe as _schedule_recipe
from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS, matrix_dist_muon_recipe
from titaninfra.data.grain_packing import digest
from titaninfra.monitoring.loss_spike import LossSpike, PendingSpike, PretrainingLoss
from titaninfra.profiling import grain_nsys
from titaninfra.recipes.action.assets import MANIFEST, copy_override, read_override
from titaninfra.utils.checkpoint_hash import _fingerprint, read_checkpoint_hash, tensor_digest

from ._generation import WriterGeneration, admit_writer, check_writer
from ._writer import BoundedFileSystemWriter

_DEFAULT_HASH_WORKERS = 4


def capture():
    cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    return pickle.dumps((random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda))


def restore(streams, rank):
    if rank < len(streams):
        py, np_state, cpu, cuda = pickle.loads(streams[rank])
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda)
    else:
        seed = int.from_bytes(hashlib.sha256(streams[0] + rank.to_bytes(8, "big")).digest()[:8], "big")
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _CommitParent:
    path: Path | None
    receipt: str | None = None

    def check(self, root: Path) -> None:
        if latest(root) != self.path:
            raise ValueError("Grain checkpoint parent changed. Reload the latest committed checkpoint.")
        if self.path is not None and self.receipt is not None:
            # Compare the already verified seal, without scanning the shards in the critical section.
            if digest(json.loads((self.path / "READY").read_text())) != self.receipt:
                raise ValueError("Grain checkpoint parent receipt changed. Recheck the selected checkpoint.")


@contextmanager
def _publication_lock(root: Path):
    """Keep one lock inode across attempts. The shared filesystem must support advisory locking."""
    import fcntl

    fd = os.open(root / ".grain-commit.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("The Grain commit lock must be a regular file.")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def publish(
    target, write, group=None, *, parent: _CommitParent | None = None, writer: WriterGeneration | None = None,
    training_root: Path | None = None,
):
    """Stage outside the lock. Recheck the parent before committing via the DCP metadata name."""
    root = target.parent
    # A model-only export lives outside resume discovery but shares the
    # training run's writer generation, serialization lock and active parent.
    owner = training_root if training_root is not None else root

    def staged():
        root.mkdir(parents=True, exist_ok=True)
        # A previous failed mkdir/fsync pair can leave any ancestor visible.
        for ancestor in reversed(root.resolve().parents):
            sync(ancestor)
        expected = parent if parent is not None else _CommitParent(latest(owner))
        return Path(tempfile.mkdtemp(prefix=".grain-", dir=root)), expected

    def finish():
        (tmp / ".metadata").rename(tmp / ".pending")
        for file in tmp.iterdir():
            sync(file)
        sync(tmp)
        with _publication_lock(owner):
            check_writer(owner, writer)
            expected.check(owner)
            if target.exists():
                if (target / ".metadata").exists():
                    raise FileExistsError(target)
                target.rename(root / (tmp.name + "-interrupted"))
            tmp.rename(target)
            sync(root)
            pending = target / ".pending"
            marker = target / ".metadata"
            staged_marker = pending.stat()
            try:
                pending.rename(marker)
                sync(target)
            except BaseException:
                # A failed rename can have an ambiguous result. Never remove another writer's marker.
                if marker.exists() and os.path.samestat(staged_marker, marker.lstat()):
                    marker.unlink()
                    sync(target)
                raise

    leader = group.leader if group else lambda fn: fn()
    tmp, expected = leader(staged)
    result = write(tmp)
    leader(finish)
    return result


def require(ok):
    if not ok:
        raise ValueError("inconsistent Grain FULL checkpoint or lineage")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extents(path):
    meta = dcp.FileSystemReader(path).read_metadata()
    chunks = set()
    for idx, item in meta.storage_data.items():
        file = path / item.relative_path
        require(
            file.parent == path
            and item.offset >= 0
            and item.length > 0
            and file.stat().st_size >= item.offset + item.length
        )
        chunks.add((idx.fqn, idx.offset))
    for name, v in meta.state_dict_metadata.items():
        if isinstance(v, dcp.TensorStorageMetadata):
            require(sum(math.prod(c.sizes) for c in v.chunks) == math.prod(v.size))
            for i, c in enumerate(v.chunks):
                require(
                    (name, c.offsets) in chunks
                    and all(0 <= a <= a + b <= n for a, b, n in zip(c.offsets, c.sizes, v.size, strict=True))
                )
                for other in v.chunks[:i]:
                    require(
                        any(
                            x + w <= y or y + h <= x
                            for x, w, y, h in zip(c.offsets, c.sizes, other.offsets, other.sizes, strict=True)
                        )
                    )
        else:
            require((name, None) in chunks)
    return meta.state_dict_metadata


def validate_rng(states, world_size, cuda):
    require(type(world_size) is int and world_size > 0 and isinstance(states, dict) and len(states) == world_size)
    require(all(type(rank) is int and 0 <= rank < world_size for rank in states))
    for raw in states.values():
        try:
            py, numpy, cpu, gpu = pickle.loads(raw)
            random.Random().setstate(py)
            np.random.RandomState(0).set_state(numpy)
            torch.Generator().set_state(cpu)
            if cuda:
                require(
                    isinstance(gpu, torch.Tensor)
                    and gpu.dtype == torch.uint8
                    and gpu.ndim == 1
                    and gpu.device.type == "cpu"
                    and gpu.numel() == 16
                    and int.from_bytes(bytes(gpu[8:]), "little") % 4 == 0
                )
                if torch.cuda.is_available():
                    torch.Generator(device="cuda").set_state(gpu)
            else:
                require(gpu is None)
        except Exception as exc:
            raise ValueError("invalid Grain RNG coordinate") from exc


def _source_mesh(trainer, loader):
    """Return a resolved physical-DP hint when the live trainer exposes it."""
    parallelism = getattr(getattr(trainer, "config", None), "parallelism", None)
    dp_size = getattr(loader, "dp_size", None)
    if parallelism is None or dp_size is None:
        return None
    names = (
        "data_parallel_shard_degree",
        "data_parallel_replicate_degree",
        "expert_parallel_degree",
    )
    if any(not hasattr(parallelism, name) for name in names):
        return None

    shard, replicate, ep = (getattr(parallelism, name) for name in names)
    require(type(dp_size) is int and dp_size > 0)
    require(type(shard) is int and (shard == -1 or shard > 0))
    require(type(replicate) is int and replicate > 0 and type(ep) is int and ep > 0)
    if shard == -1:
        require(dp_size % replicate == 0)
        shard = dp_size // replicate
    require(shard * replicate == dp_size)
    return {"dp_shard": shard, "dp_replicate": replicate, "ep": ep}


def _expert_schedule(trainer, loader, model_config):
    """Record EP independently of the loader's fixed-row MoE accounting."""
    if model_config is None:
        # Older callers only supplied the loader's accounting profile.
        if not getattr(loader.cfg, "moe", False):
            return {}
    else:
        from titaninfra.config._grain_inputs import grain_inputs

        # Match planning.recovery._source_dp. Loop seals use their original
        # mesh and optional Mini optimizer header without this generic key.
        if grain_inputs(model_config).loop_shape is not None:
            return {}
    ep = trainer.config.parallelism.expert_parallel_degree
    require(type(ep) is int and ep > 0 and (model_config is None or ep == model_config.ep))
    return {"expert_parallel_degree": ep} if ep > 1 else {}


def _mini_dist_muon_layout(mesh):
    require(isinstance(mesh, dict) and mesh.keys() == {"dp_replicate", "dp_shard", "ep"})
    layout = mini_dist_muon_layout(**mesh)
    require(layout is not None)
    return layout


def _validate_source_mesh(info):
    """Validate an optional source-mesh hint without constraining legacy seals."""
    schedule = info.get("schedule", {})
    require(isinstance(schedule, dict))
    if "hash_routes" in schedule:
        if "model_parallel" in schedule:
            require("source_mesh" in info and "world_size" in info)
            require(type(info.get("dp")) is int and info["world_size"] == 2 * info["dp"])
        else:
            require(info.get("world_size", info.get("dp")) == info.get("dp"))
    if _draft_target(schedule):
        require("source_mesh" in info and info.get("world_size", info.get("dp")) == info.get("dp"))
    if "matrix_dist_muon" in schedule:
        matrix = schedule["matrix_dist_muon"]
        require(
            "source_mesh" in info
            and info.get("world_size", info.get("dp")) == info.get("dp")
            and "model_parallel" not in schedule
            and "mini_dist_muon" not in schedule
            and "kimi_vl_dist_muon" not in schedule
            and isinstance(matrix, dict)
            and isinstance(matrix.get("layout"), str)
            and matrix["layout"] in MATRIX_DIST_MUON_KEYS
            and type(matrix.get("compile_ns")) is bool
            and isinstance(matrix.get("ns_backend"), str)
            and isinstance(matrix.get("implementation"), str)
            and isinstance(matrix.get("muon"), dict)
        )
    if "kimi_vl_dist_muon" in schedule:
        kimi = schedule["kimi_vl_dist_muon"]
        require(
            "mini_dist_muon" not in schedule
            and isinstance(kimi, dict)
            and kimi.keys() == {"layout", "compile_ns", "muon"}
            and kimi["layout"] == KIMI_VL_DIST_MUON_LAYOUT
            and kimi["compile_ns"] is False
            and isinstance(kimi["muon"], dict)
            and kimi["muon"].get("muon_ns_dtype") == "bf16"
            and info.get("dp") == info.get("world_size", 4) == 4
            and info.get("source_mesh") == {"dp_shard": 2, "dp_replicate": 2, "ep": 2}
            and schedule.get("expert_parallel_degree") == 2
        )
    mini = schedule.get("mini_dist_muon")
    if "mini_dist_muon" in schedule:
        require(isinstance(mini, dict))
        if "compile_ns" in mini:
            require(type(mini["compile_ns"]) is bool)
        # Both Mini FULL layouts use eight ranks and TP=CP=PP=1, even
        # when the older EP4 seal has no physical mesh.
        require(info.get("dp") == 8 and info.get("world_size", 8) == 8)
        if "ns_backend" in mini:
            require(
                mini["ns_backend"] == "torchtitan"
                and mini.get("compile_ns") is False
                and isinstance(mini.get("muon"), dict)
                and mini["muon"].get("muon_ns_dtype") == "bf16"
                and "source_mesh" in info
            )
    if "source_mesh" not in info:
        # Only the original EP4 layout predates source_mesh.
        require(mini is None or mini.get("layout") == mini_dist_muon_layout(2, 4, 4))
        return None
    mesh = info["source_mesh"]
    require(isinstance(mesh, dict) and mesh.keys() == {"dp_shard", "dp_replicate", "ep"})
    require(all(type(mesh[name]) is int and mesh[name] > 0 for name in mesh))
    require(type(info.get("dp")) is int and mesh["dp_shard"] * mesh["dp_replicate"] == info["dp"])
    if "expert_parallel_degree" in schedule:
        ep = schedule["expert_parallel_degree"]
        require(type(ep) is int and ep == mesh["ep"])
    if "hash_routes" in schedule and "model_parallel" in schedule:
        require((mesh["dp_shard"] * 2) % mesh["ep"] == 0)
    if "matrix_dist_muon" in schedule:
        require(mesh["ep"] == schedule.get("expert_parallel_degree", 1))
        matrix = schedule["matrix_dist_muon"]
        if matrix["layout"] == "v4_hybrid":
            from titaninfra.config._decoder import v4_routes_match

            muon = matrix["muon"]
            require(
                mesh["dp_replicate"] == 1 and mesh["dp_shard"] == 2 and mesh["ep"] in (1, 2)
                and matrix.get("ns_schedule") == "hybrid-8+2" and matrix.get("momentum_rule") == "raw-sum"
                and matrix["ns_backend"] == "titaninfra" and not matrix["compile_ns"]
                and v4_routes_match(matrix.get("hash_routes"))
                and type(muon.get("muon_ns_steps")) is int and muon["muon_ns_steps"] == 10
                and type(muon.get("muon_min_ndim_size")) is int and muon["muon_min_ndim_size"] == 1
                and muon.get("muon_nesterov") is True and muon.get("muon_gather_mode") is True
                and muon.get("muon_include_router") is True and muon.get("muon_scale_factor") == 0.18
                and muon.get("muon_ns_dtype") == "bf16"
            )
        else:
            require({"ns_schedule", "momentum_rule", "hash_routes"}.isdisjoint(matrix))
            if matrix["layout"] == "mla_kda":
                muon = matrix["muon"]
                require(
                    mesh["dp_shard"] % mesh["ep"] == 0 and not matrix["compile_ns"]
                    and matrix["ns_backend"] in ("titaninfra", "torchtitan")
                    and matrix.get("adjust_lr_fn") == "match_rms_adamw"
                    and "muon_min_ndim_size" not in muon and muon.get("muon_gather_mode") is False
                    and muon.get("muon_include_router") is True and muon.get("muon_scale_factor") == 0.2
                    and muon.get("muon_ns_dtype") == "bf16"
                )
            else:
                require("adjust_lr_fn" not in matrix)
    if mini is not None:
        require(mini.get("layout") == _mini_dist_muon_layout(mesh))
    return mesh


def _checkpoint_name_transform(schedule):
    """Match the ownership resolver's DCP names while preserving historical keys."""
    canonical = {"draft_target_sha256", "dense_freeze", "frozen_layer_scalar", "hash_routes", *_FLEX_SCHEDULES.values()}
    if schedule and not canonical.isdisjoint(schedule):
        from torchtitan.components.checkpointer.utils import canonical_fqn

        return canonical_fqn
    return str


def _bias_buffers(model, schedule=None):
    if isinstance(model, (tuple, list)):
        for part in model:
            yield from _bias_buffers(part, schedule)
        return
    normalize = _checkpoint_name_transform(schedule)
    for path, module in model.named_modules():
        bias = module._buffers.get("expert_bias_E")
        if bias is not None and "expert_bias_E" not in module._non_persistent_buffers_set:
            yield normalize(f"{path}.expert_bias_E"), module, bias


def _bias_schedule(model, train, end, *, checkpoint_schedule=None):
    from titaninfra.models.moe_balance import resolve_gamma_at

    schedule = train.moe_bias_schedule
    calibration = getattr(schedule, "calibration_steps", 0)
    freeze = getattr(schedule, "freeze_after", None)
    result = {}
    for key, module, _ in _bias_buffers(model, checkpoint_schedule):
        require(key not in result)
        # The engine applies resolve_balance to the layer config before construction.
        gamma = module.load_balance_coeff
        if module.freeze_expert_bias or not gamma:
            result[key] = ()
            continue
        changes = []
        for step in sorted({1, calibration + 1, (freeze if freeze is not None else end) + 1}):
            if step > end:
                break
            value = resolve_gamma_at(
                step,
                gamma,
                calibration_steps=calibration,
                calibration_multiplier=getattr(schedule, "calibration_multiplier", 1.0),
                freeze_after=freeze,
            )
            if not changes or changes[-1][1] != value:
                changes.append((step, value))
        result[key] = tuple(changes)
    return result


# Position 8 of the original Grain schedule identifies the moment precision.
_MOMENT_DTYPE_INDEX = 8


def _mini_dist_muon_recipe(train, mesh, *, resolved=None):
    optimizer = train.optimizer
    compile_ns = resolved.compile_ns if resolved is not None else optimizer.dist_muon_compile_ns
    backend = resolved.ns_backend if resolved is not None else optimizer.dist_muon_ns_backend
    recipe = {
        "layout": _mini_dist_muon_layout(mesh),
        "compile_ns": False if compile_ns is None else compile_ns,
        "muon": _muon_recipe(train),
    }
    # Keep v1 Grain headers unchanged for the original quintic implementation.
    if backend not in (None, "titaninfra"):
        require(backend == "torchtitan" and recipe["compile_ns"] is False and optimizer.muon_ns_dtype == "bf16")
        recipe["ns_backend"] = backend
    return recipe


def _dist_muon_schedule(trainer, loader, train, *, model_config=None, selection=None):
    """Keep the v1 wire formats and check the bound layout against the training recipe."""
    require(train.uses_grain and train.optimizer.name == "DistMuon")
    container = trainer.engine.optim.optimizers
    bound = getattr(container, "dist_muon_layout", None)
    mesh = _source_mesh(trainer, loader)
    require(mesh is not None)
    # Legacy callers may only have the bound container. An untagged container
    # is never sufficient to select a layout without a model configuration.
    resolved = None
    if model_config is not None:
        resolved = resolve_dist_muon(
            train,
            model_config,
            dp_shard=mesh["dp_shard"],
            saved_matrix_layout=saved_matrix_layout(selection.info if selection is not None else None),
        )
    layout = resolved.layout if resolved is not None else bound
    require(bound is None or bound == layout)
    if selection is not None and selection.info:
        saved = selection.optimizer_digest
        if not saved or saved != getattr(container, "_checkpoint_digest", None):
            raise ValueError(
                "Grain DistMuon checkpoint groups, frozen parameters or optimizer recipe changed. "
                "Load weights only in a new run to change optimizers."
            )
    if layout in MATRIX_DIST_MUON_KEYS:
        # No pre-existing matrix seal lacks the model layout, source mesh
        # or group marker. Check all three before DCP can mutate live state.
        if resolved is None or bound != resolved.layout:
            raise ValueError("Grain matrix DistMuon requires a paired model and a matching bound layout")
        key = MATRIX_DIST_MUON_KEYS[layout]
        require(getattr(container, "_checkpoint_key", None) == key)
        require((mesh["dp_replicate"], mesh["ep"]) == (model_config.dp_replicate, model_config.ep))
        recipe = matrix_dist_muon_recipe(train, resolved, model_config)
        fields = {"matrix_dist_muon": recipe}
        _flex_digest({key: getattr(container, "_checkpoint_digest", None)}, fields)
        if mesh["ep"] > 1:
            fields["expert_parallel_degree"] = mesh["ep"]
        if selection is not None and selection.info:
            previous = selection.info
            saved_recipe = previous.get("schedule", {}).get("matrix_dist_muon")
            if previous.get("source_mesh") != mesh or digest(saved_recipe) != digest(recipe):
                raise ValueError("Grain matrix DistMuon requires the saved source_mesh, layout and optimizer settings")
    elif layout == "kimi_vl":
        recipe = kimi_vl_dist_muon_recipe(train)
        fields = {"expert_parallel_degree": mesh["ep"], "kimi_vl_dist_muon": recipe}
    elif layout == "loop":
        recipe = _mini_dist_muon_recipe(train, mesh, resolved=resolved)
        fields = {"mini_dist_muon": recipe}
    else:
        raise ValueError(f"Unsupported Grain DistMuon layout {layout!r}")
    if resolved is not None:
        require(
            recipe["compile_ns"] is resolved.compile_ns
            and recipe.get("ns_backend", "titaninfra") == resolved.ns_backend
            and recipe["muon"]["muon_include_router"] is resolved.include_router
        )
    _validate_source_mesh({"dp": loader.dp_size, "source_mesh": mesh, "schedule": fields})
    return fields


def _moment_dtype(dtype, schedule):
    if schedule is None:
        return dtype
    recipe = schedule["recipe"]
    require(len(recipe) > _MOMENT_DTYPE_INDEX)
    precision = recipe[_MOMENT_DTYPE_INDEX]
    require(precision in ("fp32", "bf16"))
    if precision == "bf16":
        require(dtype == torch.float32)
        return torch.bfloat16
    return dtype


def _text_encoders(model, loader, schedule=None):
    if isinstance(model, (tuple, list)):
        return set().union(*(_text_encoders(part, loader, schedule) for part in model))
    if getattr(loader, "mm", True):
        return set()
    prefixes = tuple(f"{name}." for name in getattr(model, "multimodal_encoder_fqns", ()))
    normalize = _checkpoint_name_transform(schedule)
    names = (normalize(name) for name, _ in model.named_parameters())
    return {name for name in names if name.startswith(prefixes)}


def _inactive_owners(model, loader, schedule=None):
    """Reuse the idle-encoder DCP slots for structurally inactive AdamW modules.

    Keep all parameters in the optimizer. The contract still requires no
    gradients and either absent or pristine step-zero state on idle owners.
    """
    if "hash_routes" not in (schedule or {}):
        return _text_encoders(model, loader, schedule)
    if isinstance(model, (list, tuple)):
        (model,) = model
    modules = getattr(model, "inactive_optimizer_modules", None)
    if modules is None:
        return set()
    candidates = {p for module in modules() for p in module.parameters()}
    entries = _named_parameters(model, remove_duplicate=False, schedule=schedule)
    owners = {key for key, param in entries if param in candidates}
    # A parameter shared with a live branch or registered twice is ambiguous.
    require(len(owners) == len(candidates) and candidates <= {p for _, p in entries})
    return owners


_FLEX_MUON = "Inkling2DistMuon"
_FLEX_SCHEDULES = {
    _FLEX_MUON: "mini_dist_muon",
    "KimiVLDistMuon": "kimi_vl_dist_muon",
    "DistMuon": "matrix_dist_muon",
}
_FLEX_DIGEST_KEYS = {
    "mini_dist_muon": "inkling2_dist_muon_container_recipe_sha256",
    "kimi_vl_dist_muon": "kimi_vl_dist_muon_container_recipe_sha256",
}
_FLEX_MARKERS = frozenset((*_FLEX_DIGEST_KEYS.values(), *MATRIX_DIST_MUON_KEYS.values()))
_MUON_TYPES = ("Muon", *_FLEX_SCHEDULES)


def _optimizer_kind(optimizer):
    """Foreach shares Loop's v1 momentum format but has a separate LR metric."""
    from titaninfra.optimizers._dist_muon_state import optimizer_label

    layout = getattr(optimizer, "dist_muon_layout", None)
    require(layout in (None, "loop", "kimi_vl", *MATRIX_DIST_MUON_KEYS))
    kind = optimizer_label(optimizer)
    if kind == "_ForeachInkling2DistMuon":
        kind = _FLEX_MUON
    require((kind in _FLEX_SCHEDULES) == (layout is not None))
    require((kind == "DistMuon") == (layout in MATRIX_DIST_MUON_KEYS))
    return kind


def _check_flex_binding(optimizer, kind, schedule):
    """Verify the kernel choice before loading state and again at save."""
    recipe = (schedule or {}).get(_FLEX_SCHEDULES[kind])
    require(
        isinstance(recipe, dict)
        and type(recipe.get("compile_ns")) is bool
        and getattr(optimizer, "compile_ns", None) is recipe["compile_ns"]
        and getattr(optimizer, "ns_backend", None) == recipe.get("ns_backend", "titaninfra")
    )
    if kind == "DistMuon":
        require(optimizer.dist_muon_layout == recipe.get("layout"))
    precision = recipe.get("muon", {}).get("muon_ns_dtype")
    if precision is not None:
        dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
        require(precision in dtypes and getattr(optimizer, "ns_dtype", None) == dtypes[precision])


def _flex_digest(optimizer, schedule):
    """Check exactly one layout-specific marker without creating live optimizer state."""
    expected = {key for name, key in _FLEX_DIGEST_KEYS.items() if name in (schedule or {})}
    if "matrix_dist_muon" in (schedule or {}):
        matrix = schedule["matrix_dist_muon"]
        require(isinstance(matrix, dict) and isinstance(matrix.get("layout"), str))
        require(matrix["layout"] in MATRIX_DIST_MUON_KEYS)
        expected.add(MATRIX_DIST_MUON_KEYS[matrix["layout"]])
    require(len(expected) <= 1 and optimizer.keys() & _FLEX_MARKERS == expected)
    if not expected:
        return None
    (key,) = expected
    value = optimizer[key]
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value))
    return value


def _moments(kind):
    return ("momentum_buffer",) if kind in _MUON_TYPES else ("exp_avg", "exp_avg_sq")


def _flex_members(groups, schedule):
    """Each family owns a distinct momentum-only format, including at step zero."""
    active = {kind for kind, key in _FLEX_SCHEDULES.items() if key in (schedule or {})}
    members = {name: kind for name, (kind, _) in groups.items() if kind in _FLEX_SCHEDULES}
    require(len(active) <= 1 and set(members.values()) == active)
    return set(members)


def _validate_flex_state(state, param, schedule, kind):
    # FlexShard stores no Adam-style per-parameter step. The training cursor
    # and each scheduler epoch are independently checked on save and resume.
    require(schedule is not None and _FLEX_SCHEDULES[kind] in schedule)
    require(set(state) == {"momentum_buffer"})
    momentum = state["momentum_buffer"]
    require(torch.is_tensor(momentum) and momentum.shape == param.shape and momentum.dtype == param.dtype)


_ROUTER_GATE = re.compile(r"layers\.\d+\.feed_forward\.router\.gate\.weight")


def _lora_schedule(manager, choice):
    """Only a verified native manager may omit base parameters from a Grain step."""
    binding = getattr(manager, "lora_binding", None)
    saved = (choice.info or {}).get("schedule") or {}
    if binding is None:
        if "lora" in saved:
            raise ValueError("Grain LoRA resume requires the verified base and adapter configuration")
        return None
    from .lora import LoRABinding, LoRACheckpointManager

    if not isinstance(manager, LoRACheckpointManager) or not isinstance(binding, LoRABinding):
        raise ValueError("Grain LoRA requires a verified checkpoint binding")
    binding.verify()
    require(manager.states["titaninfra_lora"] == {binding.sha256: True})
    if not choice.info:
        require(choice.model_only and not choice.folder)
        require(choice.path == binding.path and choice.hf == binding.from_hf)
    else:
        require(not choice.model_only and not choice.hf and choice.path != binding.path and choice.info["step"] > 0)
    trainable = tuple(sorted(binding.trainable_paths))
    step_keys = set(manager.states["model"].state_dict())
    require(trainable and set(trainable) <= step_keys)
    spec = dict(
        sha256=binding.sha256,
        base_sha256=binding.base_sha256,
        trainable_paths=trainable,
        buffer_paths=tuple(sorted(step_keys - set(trainable))),
    )
    if choice.info and saved.get("lora") != spec:
        raise ValueError("Grain LoRA base, adapter or trainable layout changed across resume")
    return spec


def _check_lora_contract(layout, groups, frozen, spec):
    """The contract covers the whole model. Only trainable aliases and buffers reach DCP."""
    require(isinstance(spec, dict) and spec.keys() == {"sha256", "base_sha256", "trainable_paths", "buffer_paths"})
    for name in ("sha256", "base_sha256"):
        require(isinstance(spec[name], str) and re.fullmatch("[0-9a-f]{64}", spec[name]))
    owners = {owner for owner, _, _ in layout.values() if owner is not None}
    buffers = {key for key, entry in layout.items() if entry[0] is None}
    trainable = {key for key, entry in layout.items() if entry[0] in groups}
    require(groups and set(groups) == owners - frozen and frozen == owners - set(groups))
    require(spec["trainable_paths"] == tuple(sorted(trainable)) and spec["buffer_paths"] == tuple(sorted(buffers)))
    for owner, shape, dtype in layout.values():
        if owner is not None:
            require(layout.get(owner) == (owner, shape, dtype))
    return trainable | buffers


_DRAFT_STATES = {"model", "train_state", "dataloader", "grain", "inkling2_mtp"}


def _draft_target(schedule):
    """A separate offline contract. Missing optimizer keys alone never authorize it."""
    if not schedule or "draft_target_sha256" not in schedule:
        return None
    from titaninfra.planning.recovery import draft_target_pin

    return draft_target_pin(schedule)


def _check_layer_scalars(layout, frozen, declaration):
    """Only declared, independent scalar owners may omit optimizer state."""
    require(layout and isinstance(declaration, dict) and declaration.keys() == {"name", "layers", "tied"})
    name, count, tied = declaration["name"], declaration["layers"], declaration["tied"]
    require(isinstance(name, str) and name.isidentifier() and type(count) is int and 0 < count <= len(layout))
    require(type(tied) is bool)
    indices = {key.split(".", 2)[1] for key in layout if key.startswith("layers.")}
    require(indices == {str(i) for i in range(count)})
    require(frozen == {f"layers.{i}.{name}" for i in indices})
    for key in frozen:
        require(key in layout and layout[key][:2] == (key, (1,)))
        dtype = layout[key][2]
        require(isinstance(dtype, torch.dtype) and dtype.is_floating_point)
    require(all(owner not in frozen or key == owner for key, (owner, _, _) in layout.items()))
    embedding, head = "tok_embeddings.weight", "lm_head.weight"
    require(embedding in layout and head in layout)
    require(layout[embedding][0] == embedding and len(layout[embedding][1]) == 2)
    if tied:
        require(layout[embedding] == layout[head])
    else:
        require(layout[head][0] == head)


def _check_frozen(names, frozen, inactive, schedule, *, layout=None):
    """Check physical owners against model declarations and explicit freeze rules."""
    if "frozen_layer_scalar" in (schedule or {}):
        require({
            "dense_freeze", "vision_training", "frozen_vision", "freeze_router",
            "draft_target_sha256", "inkling2_mtp", "lora", *_FLEX_SCHEDULES.values(),
        }.isdisjoint(schedule))
        _check_layer_scalars(layout, frozen, schedule["frozen_layer_scalar"])
        return
    if "dense_freeze" in (schedule or {}):
        from titaninfra.planning.ownership import resolve_ownership_metadata

        require(layout and {
            "vision_training", "frozen_vision", "freeze_router", "draft_target_sha256",
            "inkling2_mtp", "lora", *_FLEX_SCHEDULES.values(),
        }.isdisjoint(schedule))
        rules = schedule["dense_freeze"]
        require(isinstance(rules, list) and rules and all(isinstance(rule, str) and rule for rule in rules))
        ownership = resolve_ownership_metadata(
            {name: shape for name, (owner, shape, _) in layout.items() if name == owner},
            aliases=((name, owner) for name, (owner, _, _) in layout.items() if owner is not None and name != owner),
            freeze_params=rules,
        )
        require(set(ownership.frozen) == frozen)
        return
    if _draft_target(schedule):
        require(frozen and frozen == set(names))
        return
    if "kimi_vl_dist_muon" in (schedule or {}):
        vision = {name for name in names if name.startswith("vision_encoder.")}
        require(
            vision and frozen == vision and not schedule.get("freeze_router") and "vision_training" not in schedule
        )
        return
    gates = set()
    if (schedule or {}).get("freeze_router"):
        gates = {name for name in names if _ROUTER_GATE.fullmatch(name)}
        require(gates)
    if "vision_training" in (schedule or {}):
        from titaninfra.config import VisionTrainingConfig
        from titaninfra.models.vision_training import VisionParameterLayout, resolve_vision_training

        require("frozen_vision" not in schedule)
        spec = schedule["vision_training"]
        require(isinstance(spec, dict) and set(spec) == {"layout", "config"})
        plan = resolve_vision_training(
            VisionTrainingConfig.model_validate(spec["config"]),
            layout=VisionParameterLayout(**spec["layout"]),
            named_parameters=((name, object()) for name in names),
            stage="sft",
        )
        require(plan is not None)
        require(frozen == gates | {name for group in plan.groups if group.frozen for name in group.parameter_names})
        return
    if "frozen_vision" in (schedule or {}):
        from titaninfra.models.vision_training import VisionParameterLayout

        # Image activity does not change membership of explicitly frozen modules.
        layout = schedule["frozen_vision"]
        require(isinstance(layout, dict) and set(layout) == {"backbone", "connector"})
        backbone, connector = VisionParameterLayout(**layout).partition(names)
        require(frozen == gates | backbone | connector)
        return
    vision = {name for name in inactive if name.startswith("vision_encoder.")}
    require(frozen == gates or (vision and frozen == gates | vision))


def _layer_schedule(model_config, train):
    """Bind optimizer group order and freezing only for recipes using them."""
    additions = layer_rates(train)
    layers = getattr(model_config, "layers", ())
    # Read the transformed block declaration independently of live gradient
    # flags. A missing AdamW moment must never be interpreted as a freeze.
    scalars = [getattr(getattr(layer, "_owner", None), "frozen_layer_scalar", None) for layer in layers]
    if any(name is not None for name in scalars):
        require(all(name == scalars[0] for name in scalars) and isinstance(scalars[0], str))
        additions["frozen_layer_scalar"] = dict(
            name=scalars[0], layers=len(layers), tied=model_config.enable_weight_tying
        )
    flags = [
        getattr(getattr(getattr(getattr(layer, "feed_forward", None), "router", None), "gate", None),
                "freeze_router", False)
        for layer in layers
    ]
    if any(flags):
        require(all(flags))
        additions["freeze_router"] = True
    vision = getattr(getattr(model_config, "_owner", None), "vision_parameter_layout", None)
    controls = getattr(train, "vision_training", None)
    if controls is not None:
        require(vision is not None and not getattr(train, "freeze_params", None))
        additions["vision_training"] = {"layout": asdict(vision), "config": controls.model_dump(mode="json")}
    # A frozen-only spec need not support separate vision optimizers. Kimi-VL
    # DistMuon already seals this boundary in its original optimizer header.
    if vision is None and getattr(getattr(train, "optimizer", None), "name", None) == "AdamW":
        vision = getattr(model_config, "frozen_vision_layout", None)
    if vision is not None and getattr(train, "freeze_params", None):
        require(tuple(train.freeze_params) == vision.roots)
        additions["frozen_vision"] = asdict(vision)
    return additions


def _named_parameters(model, *, remove_duplicate=True, schedule=None):
    """Keep DCP names across local stages and reject collisions after wrapper removal."""
    normalize = _checkpoint_name_transform(schedule)
    if normalize is str and not isinstance(model, (tuple, list)):
        return list(model.named_parameters(remove_duplicate=remove_duplicate))
    result = []
    seen_names, seen_params = set(), set()
    parts = model if isinstance(model, (tuple, list)) else (model,)
    for part in parts:
        entries = [(normalize(key), param) for key, param in part.named_parameters(remove_duplicate=remove_duplicate)]
        names = {name for name, _ in entries}
        params = {p for _, p in entries}
        if len(names) != len(entries):
            raise ValueError("Duplicate Grain checkpoint parameter name after canonicalization")
        require(seen_names.isdisjoint(names) and seen_params.isdisjoint(params))
        seen_names.update(names)
        seen_params.update(params)
        result.extend(entries)
    return result


def _adamw_hash_routes(parts):
    """Derive physical table owners independently of the buffers present at load time."""
    layers = []
    dimensions = None
    for part in parts:
        blocks = getattr(getattr(part, "config", None), "layers", None)
        if not isinstance(blocks, (tuple, list)):
            continue
        for index, layer in enumerate(blocks):
            block = getattr(layer, "feed_forward", None)
            router = getattr(block, "router", None)
            count = getattr(router, "n_hash_layers", 0)
            if not count:
                continue
            require(type(count) is int and count > 0 and type(router.layer_id) is int)
            if router.layer_id >= count:
                require(len(layers) == count)
                continue
            # Router IDs count MoE blocks. A dense prefix shifts the DCP keys only.
            require(len(parts) == 1 and router.layer_id == len(layers))
            shape = (count, router.vocab_size, block.num_experts, router.top_k)
            require(dimensions is None or dimensions == shape)
            dimensions = shape
            layers.append(index)
    if dimensions is None:
        return {}
    count, vocab, experts, top_k = dimensions
    require(len(layers) == count)
    return {"hash_routes": dict(layers=tuple(layers), vocab=vocab, experts=experts, top_k=top_k)}


def _v4_hash_contract(schedule):
    """Bind every table to its physical layer. Preserve the original hybrid recipe."""
    schedule = schedule or {}
    recipe = schedule.get("matrix_dist_muon")
    if "hash_routes" in schedule:
        require({"lora", "draft_target_sha256", *_FLEX_SCHEDULES.values()}.isdisjoint(schedule))
        routes = schedule["hash_routes"]
        require(isinstance(routes, dict) and routes.keys() == {"layers", "vocab", "experts", "top_k"})
        layers = routes["layers"]
        require(isinstance(layers, tuple) and layers and all(type(i) is int and i >= 0 for i in layers))
        require(tuple(sorted(set(layers))) == layers)
        require(all(type(routes[k]) is int and routes[k] > 0 for k in ("vocab", "experts", "top_k")))
        require(routes["top_k"] <= routes["experts"])
    elif recipe and recipe.get("layout") == "v4_hybrid":
        from titaninfra.config._decoder import v4_routes_match

        routes = recipe.get("hash_routes")
        require(v4_routes_match(routes))
        layers = range(routes["layers"])
    else:
        return {}
    tables = {
        f"layers.{index}.feed_forward.router.tid2eid": (None, (routes["vocab"], routes["top_k"]), torch.int64)
        for index in layers
    }
    if "model_parallel" in schedule:
        # The verified TP adapter replicates complete tables on one decoder
        # part. Every replica must also agree on the ordered table digest.
        parallel = schedule["model_parallel"]
        ep = schedule.get("expert_parallel_degree")
        require(isinstance(parallel, dict) and "hash_routes" in schedule)
        require((parallel.get("tp"), parallel.get("cp"), parallel.get("pp")) == (2, 1, 1))
        require(type(ep) is int and ep >= 2 and routes["experts"] % ep == 0)
        stages = parallel.get("stages")
        require(isinstance(stages, tuple) and len(stages) == 1)
        require(isinstance(stages[0], tuple) and len(stages[0]) == 1)
        require(isinstance(stages[0][0], tuple) and tables.keys() <= set(stages[0][0]))
    return tables


def _hash_tables(model, schedule, *, check_values):
    expected = _v4_hash_contract(schedule)
    if not expected:
        return
    from titaninfra.models.deepseek_v4._released_weights import validate_hash_table

    if isinstance(model, (tuple, list)):
        (model,) = model
    normalize = _checkpoint_name_transform(schedule)
    adamw = "hash_routes" in schedule
    routes = schedule["hash_routes"] if adamw else schedule["matrix_dist_muon"]["hash_routes"]
    ordinal = {key: i for i, key in enumerate(expected)}
    for path, module in model.named_modules(remove_duplicate=False):
        table = module._buffers.get("tid2eid")
        if table is None:
            continue
        key = normalize(f"{path}.tid2eid")
        require(key in ordinal and "tid2eid" not in module._non_persistent_buffers_set)
        require((None, tuple(table.shape), table.dtype) == expected[key])
        index = int(key.split(".", 2)[1])
        block = model.config.layers[index].feed_forward
        layer_id = ordinal.pop(key)
        require(
            block.num_experts == routes["experts"] and block.router.n_hash_layers == len(expected)
            and block.router.layer_id == layer_id and block.router.vocab_size == routes["vocab"]
            and block.router.top_k == routes["top_k"]
        )
        if adamw:
            require(
                module.hash is True and module.layer_id == layer_id and module.n_hash_layers == len(expected)
                and module.vocab_size == routes["vocab"] and module.num_experts == routes["experts"]
                and module.top_k == routes["top_k"]
            )
            # Only whole, replicated tables have a locally verifiable row order.
            require(all(p.is_replicate() for p in getattr(table, "placements", ())))
        if check_values:
            validate_hash_table(table, block, key)
        yield key, table
    require(not ordinal)


def _v4_hash_buffers(model, schedule, *, check_values=False):
    return {
        key: (None, tuple(table.shape), table.dtype)
        for key, table in _hash_tables(model, schedule, check_values=check_values)
    }


def _hash_routes_digest(model, schedule):
    """Compare replica contents and expert order without putting table data in the Grain header."""
    values = {}
    for key, table in _hash_tables(model, schedule, check_values=True):
        local = table.to_local() if hasattr(table, "to_local") else table
        require(not local.is_meta and local.shape == table.shape)
        values[key] = tensor_digest(local)
    require(values)
    return digest(values)


def contract(model, optimizers, step, schedule=None, inactive=()):
    offline = bool(_draft_target(schedule))
    if offline:
        require(not optimizers and not inactive)
    if "hash_routes" in (schedule or {}):
        eligible = _inactive_owners(model, None, schedule)
        require(set(inactive) <= eligible)
        inactive = eligible
    names = {p: n for n, p in _named_parameters(model, schedule=schedule)}
    aliases = _named_parameters(model, remove_duplicate=False, schedule=schedule)
    layout = {n: (names[p], tuple(p.shape), p.dtype) for n, p in aliases}
    for key, _, bias in _bias_buffers(model, schedule):
        require(key not in layout)
        layout[key] = (None, tuple(bias.shape), bias.dtype)
    hashes = _v4_hash_buffers(model, schedule)
    require(layout.keys().isdisjoint(hashes))
    layout.update(hashes)
    if "lora" in (schedule or {}):
        if isinstance(model, (tuple, list)):
            (model,) = model
        buffers = dict(model.named_buffers(remove_duplicate=False))
        for key in schedule["lora"]["buffer_paths"]:
            require(key in buffers)
            layout[key] = (None, tuple(buffers[key].shape), buffers[key].dtype)
    matrix = "matrix_dist_muon" in (schedule or {})
    groups = {}
    for opt in optimizers:
        kind = _optimizer_kind(opt)
        if "hash_routes" in (schedule or {}):
            require(kind == "AdamW")
        if kind in _FLEX_SCHEDULES:
            _check_flex_binding(opt, kind, schedule)
        members = set()
        for group in opt.param_groups:
            if matrix or (kind in _FLEX_SCHEDULES and "param_names" in group):
                require(tuple(group.get("param_names", ())) == tuple(names.get(p) for p in group["params"]))
            settings = {k: v for k, v in group.items() if k not in ("params", "lr", "param_names")}
            for p in group["params"]:
                require(p in names and names[p] not in groups)
                groups[names[p]] = (kind, settings)
                members.add(p)
                moment_dtype = p.dtype if kind in _MUON_TYPES else _moment_dtype(p.dtype, schedule)
                if step:
                    state = opt.state.get(p, {})
                    if kind in _FLEX_SCHEDULES:
                        require(names[p] not in inactive)
                        _validate_flex_state(state, p, schedule, kind)
                        continue
                    idle = names[p] in inactive and p.grad is None
                    if "hash_routes" in (schedule or {}) and names[p] in inactive:
                        # A bypassed prediction block or no-grad indexer can
                        # never have taken a step, even on an earlier batch.
                        require(idle and (p not in opt.state or float(state.get("step", -1)) == 0))
                    if idle and p not in opt.state:
                        members.remove(p)
                        continue
                    require(set(state) == {"step", *_moments(kind)})
                    if kind == "Muon":
                        require(type(state["step"]) is int)
                    require(float(state["step"]) == step or (idle and float(state["step"]) == 0))
                    for key in _moments(kind):
                        v = state[key]
                        require(torch.is_tensor(v) and v.shape == p.shape and v.dtype == moment_dtype)
                        if idle and float(state["step"]) == 0:
                            local = v.to_local() if hasattr(v, "to_local") else v
                            require(not local.count_nonzero().item())
        if step:
            require(set(opt.state) == members)
        elif "frozen_layer_scalar" in (schedule or {}):
            require(set(opt.state) <= members)
    frozen = {name for param, name in names.items() if not param.requires_grad}
    _flex_members(groups, schedule)
    lora = "lora" in (schedule or {})
    if lora:
        require({"dense_freeze", "frozen_layer_scalar"}.isdisjoint(schedule))
        _check_lora_contract(layout, groups, frozen, schedule["lora"])
    else:
        _check_frozen(names.values(), frozen, inactive, schedule, layout=layout)
    if frozen:
        require(groups or offline)
        for name, param in aliases:
            owner = names[param] if lora or matrix or offline or "dense_freeze" in (schedule or {}) else name
            require((owner in frozen) == (not param.requires_grad))
            require(param.requires_grad or param.grad is None)
    require(set(groups) == set(names.values()) - frozen)
    return layout, groups


def live(t, step, schedule=None):
    model = t.engine.model_parts
    if _draft_target(schedule):
        return contract(model, (), step, schedule)
    return contract(
        model,
        [s.optimizer for s in t.engine.optim.lr_schedulers.schedulers],
        step,
        schedule,
        _text_encoders(model, t.dataloader, schedule),
    )


def _disjoint_maps(parts):
    result = {}
    for part in parts:
        require(result.keys().isdisjoint(part))
        result.update(part)
    return result


def _pipeline_values(group, pp, rank, local):
    """Elect a single copy of each PP rank after comparing every DP/TP/CP replica."""
    if pp == 1:
        return [group.agree(local)]
    values = group.collect(lambda: (rank, local()))
    owners, counts = {}, [0] * pp
    for owner, value in values:
        require(type(owner) is int and 0 <= owner < pp)
        require(owners.setdefault(owner, value) == value)
        counts[owner] += 1
    require(group.size % pp == 0 and counts == [group.size // pp] * pp)
    return [owners[i] for i in range(pp)]


def _check_model_parallel(mesh, *, dp, world_size, layout):
    """Source DP/EP remains a separate hint with its existing, restricted schema."""
    fields = {
        "tp", "pp", "cp", "num_pp_microbatches", "pipeline_parallel_schedule", "enable_sequence_parallel", "stages"
    }
    require(isinstance(mesh, dict) and mesh.keys() == fields)
    require(all(type(mesh[key]) is int and mesh[key] > 0 for key in ("tp", "pp", "cp", "num_pp_microbatches")))
    require(type(mesh["enable_sequence_parallel"]) is bool)
    require(isinstance(mesh["pipeline_parallel_schedule"], str) and mesh["pipeline_parallel_schedule"])
    pp = mesh["pp"]
    require(pp * mesh["tp"] > 1 and dp * mesh["cp"] * mesh["tp"] * pp == world_size)
    require(pp > 1 or mesh["num_pp_microbatches"] == 1)
    stages = mesh["stages"]
    require(isinstance(stages, tuple) and len(stages) == pp)
    names = set()
    for local in stages:
        require(isinstance(local, tuple) and local and len(local) == len(stages[0]))
        for part in local:
            require(isinstance(part, tuple) and part and all(isinstance(key, str) and key for key in part))
            require(part == tuple(sorted(set(part))) and names.isdisjoint(part))
            local_keys = set(part)
            require(all(key in layout and (layout[key][0] is None or layout[key][0] in local_keys) for key in part))
            names.update(part)
    require(names == layout.keys())


def _parallel_config(trainer, loader):
    parallelism = getattr(trainer.config, "parallelism", None)
    tp = getattr(parallelism, "tensor_parallel_degree", 1)
    pp = getattr(parallelism, "pipeline_parallel_degree", 1)
    cfg = getattr(loader, "cfg", None)
    require((tp, pp) == (getattr(cfg, "tp", 1), getattr(cfg, "pp", 1)))
    if tp == pp == 1:
        return None
    ctx = trainer.engine.parallelism_context
    require((tp, pp, parallelism.context_parallel_degree) == (ctx.tp, ctx.pp, ctx.cp))
    require(ctx.enable_sequence_parallel is parallelism.enable_sequence_parallel)
    require(ctx.dp_replicate * ctx.dp_shard == loader.dp_size)
    require(_source_mesh(trainer, loader) == dict(dp_shard=ctx.dp_shard, dp_replicate=ctx.dp_replicate, ep=ctx.ep))
    require(parallelism.num_pp_microbatches == loader.pipeline_width)
    return dict(
        tp=tp,
        pp=pp,
        cp=ctx.cp,
        num_pp_microbatches=loader.pipeline_width,
        pipeline_parallel_schedule=parallelism.pipeline_parallel_schedule,
        enable_sequence_parallel=parallelism.enable_sequence_parallel,
    )


def _stage_names(parts, schedule=None):
    routes = schedule if "hash_routes" in (schedule or {}) else None
    result = []
    for part in parts:
        keys = [name for name, _ in _named_parameters(part, remove_duplicate=False, schedule=routes)]
        keys.extend(name for name, _, _ in _bias_buffers(part, routes))
        if routes:
            keys.extend(_v4_hash_buffers(part, routes))
        result.append(tuple(sorted(keys)))
    return tuple(result)


def _merge_prepared(records):
    """Merge local model keys and per-parameter rates. All clocks must agree."""
    result = records[0].copy()
    result["model"] = set()
    phases = [record["phase"] for record in records]
    for record in records:
        require(record.keys() == result.keys())
        require(all(record[k] == result[k] for k in record if k not in ("model", "phase")))
        require(result["model"].isdisjoint(record["model"]))
        result["model"].update(record["model"])
    if isinstance(phases[0]["lr"], dict):
        require(all(p["metrics"] == phases[0]["metrics"] for p in phases))
        result["phase"] = dict(
            metrics=phases[0]["metrics"],
            lr=_disjoint_maps(p["lr"] for p in phases),
            next_lr=_disjoint_maps(p["next_lr"] for p in phases),
        )
        require(result["phase"]["lr"].keys() == result["phase"]["next_lr"].keys() == result["params"])
    else:
        require(all(p == phases[0] for p in phases))
    return result


def remember(seen, step, value):
    if seen.setdefault(step, value) != value:
        raise ValueError(f"conflicting Grain replay at step {step}")


def logical(e):
    require(e["step_id"] == e["step"] and digest(e["row_hashes"]) == e["realized_digest"])
    require(all(re.fullmatch("[a-f0-9]{64}", h) for h in [e["plan_digest"], *e["row_hashes"]]))
    counts = list(map(sum, zip(*e["per_stream"].values(), strict=True)))
    require(counts == [e["global_input_tokens"], e["global_loss_tokens"], e["global_trajectories"]])
    fields = (
        "run_id",
        "step_id",
        "key",
        "plan_digest",
        "row_hashes",
        "per_stream",
        "input_tokens_total",
        "loss_tokens_total",
        "trajectories_total",
        "terminal",
        "audit",
        "occurrences",
        "exclusions",
        "lr",
    )
    if "record_losses" in e:
        require("coordinates" in e)
        fields += ("record_losses", "coordinates")
    return digest([e[k] for k in fields])


def boundary(e, boundaries):
    start = e["start"]
    require(type(start) is int and 0 <= start <= e["step_id"])
    require((start == 0 and e["parent"] is None) or (start > 0 and boundaries.get(e["parent"]) == start))
    return start, e["parent"], e["attempt"]


def _attempt_layout(e, boundaries):
    # Ordered records have a fixed number of waves until the next
    # restart. Token-budget batches can legitimately vary every step.
    gas = e.get("gas") if "record_losses" in e else None
    balanced = "record_placement" in e
    require(balanced == ("record_costs" in e) and (not balanced or "record_losses" in e))
    return (*boundary(e, boundaries), len(e["rank_inputs"]), gas, balanced)


def reconcile(t):
    seen = {}
    if t.prefix:
        require(checksum(t.prefix) == t.selection.info["history"])
        for line in t.prefix.read_bytes().splitlines():
            e = json.loads(line)
            remember(seen, e["step_id"], e["logical"])
    roots = {t.root}
    if t.prefix:
        roots.add(t.prefix.parent.parent)
    if t.selection.origin:
        roots.add(t.selection.origin)
    boundaries = t.boundaries.copy()
    for root in roots:
        for path in root.glob("step-*"):
            if not (path / "READY").is_file() or not (path / ".metadata").is_file():
                continue
            seal = verify(path)
            if seal in boundaries:
                continue
            data, info = header(path)
            if info["run"] != t.run:
                continue
            if t.selection.receipt not in info["ancestors"]:
                continue
            require(_plan_key(data) == t.trainer.grain_key and path.name == f"step-{info['step']}")
            require(
                info["boundaries"].get(t.selection.receipt) == t.selection.info["step"]
                and verify(path, full=True, hash_workers=t.selection.hash_workers) == seal
            )
            boundaries[seal] = info["step"]
            for line in (path / "steps.jsonl").read_bytes().splitlines():
                e = json.loads(line)
                remember(seen, e["step_id"], e["logical"])
    for path in {p for root in roots for p in (root.parent / "logs").glob("*/*/attempt-*/grain.jsonl")}:
        attempt = None
        with path.open("rb") as f:
            for offset, line in enumerate(f):
                if not line.endswith(b"\n"):
                    break
                e = json.loads(line)
                if offset == 0 and e["run_id"] != t.run:
                    break
                current = _attempt_layout(e, boundaries)
                if attempt is None:
                    attempt = current
                require(current == attempt and e["step_id"] == current[0] + offset and e["run_id"] == t.run)
                require(e["key"] == t.trainer.grain_key and e["logical"] == logical(e))
                remember(seen, e["step_id"], e["logical"])
    return seen


def peek(t):
    dl = t.dataloader
    index = dl.index
    if isinstance(dl, GrainPhases):
        dl = dl.next_loader(index) or dl.main
    raw = dl.state_dict()
    u = dl.prepare_step()
    require(dl.state_dict() == raw and dl.drawn == 0)
    if index == t.config.training.steps:
        require(u is None)
        return digest(["end", index, dl.terminal_audit])
    require(u is not None and u.step == dl.index)
    return update_digest(u)


def update_digest(update) -> str:
    """Identity of the ordered next update, independent of rank-local delivery."""
    return digest([update.step, update.plan_digest, update.row_hashes, update.per_stream])


def _spike_bytes(event: PendingSpike) -> bytes:
    record = {"format": "grain-pending-spike-v1", **asdict(event)}
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _read_spike(path: Path, pin: str) -> PendingSpike:
    require(stat.S_ISREG(path.lstat().st_mode))
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin)
    try:
        fields = json.loads(raw)
        require(fields.pop("format") == "grain-pending-spike-v1")
        event = PendingSpike(signal=LossSpike(**fields.pop("signal")), **fields)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("invalid Grain pending spike") from exc
    require(_spike_bytes(event) == raw)
    return event


def _check_tail(data, first):
    terminal = data["terminal"]
    rows = terminal["rows"]
    require(isinstance(rows, list) and (not rows or data.get("mode") == "drop_last"))
    pairs = []
    by_stream = {k: [] for k in terminal["streams"]}
    counts = {k: [0, 0, 0] for k in by_stream}
    for index, row in enumerate(rows, first):
        require(
            isinstance(row, dict)
            and row.keys() == {"row_id", "stream_id", "content_digest", "input_tokens", "loss_tokens", "trajectories"}
        )
        sid, sha = row["stream_id"], row["content_digest"]
        require(type(row["row_id"]) is int and row["row_id"] == index and isinstance(sid, str) and sid in counts)
        require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha))
        values = [row[k] for k in ("input_tokens", "loss_tokens", "trajectories")]
        require(all(type(v) is int and v >= 0 for v in values))
        require(max(1, *values[1:]) <= values[0] <= data["size"])
        pairs.append((index, sha))
        by_stream[sid].append((index, sha))
        counts[sid] = [a + b for a, b in zip(counts[sid], values, strict=True)]
    require(digest(pairs) == terminal["tail"] and sum(v[0] for v in counts.values()) < data["planner"]["target"])
    for sid, stream in terminal["streams"].items():
        require(counts[sid] == stream["dropped"] and digest(by_stream[sid]) == stream["dropped_rows"])


def _balanced_record_grid(event, first, lengths, dp, visual):
    """Recompute the physical grid from sealed per-record work, independent of the next mesh."""
    from titaninfra.data.elastic_plan import PackedRow, StepPlan
    from titaninfra.planning.inputs import place_grain_rows
    from titaninfra.planning.recovery import valid_record_cost

    costs = event["record_costs"]
    require(isinstance(costs, list) and len(costs) == len(lengths))
    require(isinstance(visual, list))
    rows = []
    for i, length in enumerate(lengths):
        cost = costs[i]
        require(isinstance(cost, list) and len(cost) == 2 and all(type(n) is int for n in cost))
        square, patches = cost
        require(valid_record_cost(length, square, patches, visual))
        # Only placement uses these rows. The journal hashes realized tensors,
        # whereas the original planner digest binds source occurrences.
        sid = event["coordinates"]["rows"][i][0]
        rows.append(PackedRow(
            first + i, sid, event["row_hashes"][i], length, event["record_losses"][i], 1, square, patches,
        ))
    grid = place_grain_rows(
        StepPlan(event["step"], tuple(rows)), dp=dp, local_batch_size=2,
        record_batch_size=len(rows), balance_records=True,
    )
    # Canonical JSON keeps booleans and floats distinct from integer indices.
    require(digest(event["record_placement"]) == digest(grid))
    return grid


def _check_coordinates(
    event, first, size, sources, last, previous, *, record_batch=None, repeating=False, lengths=None, visual=None
):
    if "coordinates" not in event:
        last.clear()
        return
    coords = event["coordinates"]
    require(isinstance(coords, dict) and set(coords) == {"first_row", "sources", "rows"})
    require(type(coords["first_row"]) is int and coords["first_row"] == first)
    snapshots = coords["sources"]
    require(isinstance(snapshots, dict) and snapshots.keys() == {k for k, n in event["row_counts"].items() if n})
    for sid, snapshot in snapshots.items():
        require(isinstance(snapshot, str) and re.fullmatch("[a-f0-9]{64}", snapshot))
        require(sources.setdefault(sid, snapshot) == snapshot)
    rows = coords["rows"]
    require(isinstance(rows, list) and len(rows) == len(event["row_hashes"]))
    counts = {sid: [0, 0, 0] for sid in snapshots}
    for row in rows:
        require(isinstance(row, list) and len(row) == 2)
        sid, parts = row
        require(isinstance(sid, str) and sid in snapshots and isinstance(parts, list) and parts)
        if record_batch is not None:
            require(len(parts) == 1)
        totals = counts[sid]
        messages = event["per_stream"][sid][2]
        length = 0
        for part in parts:
            require(isinstance(part, list) and len(part) == 5 and all(type(x) is int and x >= 0 for x in part))
            epoch, ordinal, index, start, stop = part
            require(start < stop and (not start or not length))
            if not totals[2]:
                require(start == previous.get(sid, {}).get("partial_tokens", 0))
            if sid in last:
                prior = last[sid]
                if start:
                    require(part[:3] == prior[:3] and start == prior[4])
                else:
                    require((epoch, ordinal) > (prior[0], prior[1]))
            last[sid] = part
            if messages or record_batch is not None:
                require(start == 0)
            if not messages:
                spans = event["spans"][sid]
                require(totals[2] < len(spans) and spans[totals[2]] == [start, stop])
            length += stop - start
            totals[2] += 1
        require(2 <= length <= size + 1)
        if lengths is not None:
            lengths.append(length - 1)
        totals[0] += 1
        totals[1] += length - 1
    for sid, (n, tokens, parts) in counts.items():
        inputs, _, messages = event["per_stream"][sid]
        require(n == event["row_counts"][sid] and tokens == inputs)
        require(parts == (messages or len(event["spans"][sid])))
    if record_batch is not None:
        from titaninfra.planning.inputs import place_record_rows

        dp = len(event["rank_inputs"])
        gas = event.get("gas")
        losses = event["record_losses"]
        require(
            len(rows) == record_batch
            and type(gas) is int
            and gas > 0
            and record_batch % (dp * gas) == 0
            and event["dummy_slots"] == 0
            and isinstance(losses, list)
            and len(losses) == record_batch
        )
        local = record_batch // (dp * gas)
        lengths = [parts[0][4] - 1 for _, parts in rows]
        require(all(type(n) is int and 0 < n <= size for n, size in zip(losses, lengths, strict=True)))
        if "record_placement" in event:
            require(not repeating and local == 2 and event["global_trajectories"] == record_batch)
            grid = _balanced_record_grid(event, first, lengths, dp, visual)
        else:
            grid = place_record_rows(record_batch, dp=dp, local_batch_size=local, repeating=repeating)
        for rank, waves in enumerate(grid):
            require(len(waves) == gas)
            inputs = supervised = 0
            for slots in waves:
                n = sum(lengths[i] for i in slots)
                m = sum(losses[i] for i in slots)
                require(len(slots) == local and 0 < m <= n <= local * size)
                inputs += n
                supervised += m
            require(inputs == event["rank_inputs"][rank] and supervised == event["rank_losses"][rank])


class GrainPhases:
    """Native DCP state for a fixed prefix followed by a finite Grain quota."""

    def __init__(self, calibration, main):
        self.calibration, self.main = calibration, main
        if calibration.auto or not main.auto or calibration.cfg.calibration or main.cfg.calibration:
            raise ValueError("expected independent fixed and finite Grain phases")

    @property
    def group(self):
        return self.main.group

    @property
    def target(self):
        require(self.calibration.target == self.main.target)
        return self.main.target

    @property
    def main_steps(self):
        return self.main.main_steps

    def close(self):
        try:
            self.calibration.close()
        finally:
            self.main.close()

    def __iter__(self):
        while (loader := self.next_loader(self.index)) is not None:
            yield from loader

    @property
    def index(self):
        return self.calibration.index + self.main.index

    @property
    def key(self):
        return _plan_key(_plans(self.state_dict()))

    def _check(self, step, prefix, trained):
        limit = self.calibration.main_steps
        if (
            not all(type(n) is int for n in (step, prefix, trained))
            or not 0 <= step <= limit + self.main.main_steps
            or prefix != min(step, limit)
            or trained != step - prefix
        ):
            raise ValueError("Grain phase cursors disagree with completed steps")

    def next_loader(self, step):
        self._check(step, self.calibration.index, self.main.index)
        if step < self.calibration.main_steps:
            return self.calibration
        return self.main if self.main.index < self.main.main_steps else None

    def state_dict(self):
        self._check(self.calibration.index + self.main.index, self.calibration.index, self.main.index)
        return dict(calibration=self.calibration.state_dict(), main=self.main.state_dict())

    def _validate(self, states, step=None):
        from titaninfra.planning.recovery import checkpoint_rollover

        indices = []
        for name, loader in (("calibration", self.calibration), ("main", self.main)):
            data = json.loads(states[name]["data_plan"])
            checkpoint_rollover(data)
            current = json.loads(loader.state_dict()["data_plan"])
            plan = data["planner"]
            for obj in (data, plan):
                if obj["checksum"] != digest({k: v for k, v in obj.items() if k != "checksum"}):
                    raise ValueError(f"{name} phase checksum mismatch")
            if plan["key"] != current["planner"]["key"] or data["steps"] != loader.main_steps:
                raise ValueError(f"{name} phase identity drift")
            indices.append(plan["cursor"]["step"])
        self._check(sum(indices) if step is None else step, *indices)

    def preflight(self, path):
        """Read only progress before loading model and optimizer tensors."""
        saved = dict(step=0, dataloader=self.state_dict())
        dcp.load(saved, checkpoint_id=path, no_dist=True)
        self._validate(saved["dataloader"], saved["step"])
        return saved["step"]

    def load_state_dict(self, states):
        self._validate(states)
        self.calibration.load_state_dict(states["calibration"])
        self.main.load_state_dict(states["main"])


def _plans(state):
    from titaninfra.planning.recovery import check_grain_policy

    def decode(raw):
        check_grain_policy(raw)
        data = json.loads(raw["data_plan"])
        check_grain_policy(data)
        return data

    if "data_plan" in state:
        return decode(state)
    check_grain_policy(state)
    return {name: decode(state[name]) for name in ("calibration", "main")}


def _plan_key(data):
    if "planner" in data:
        return data["planner"]["key"]
    return digest([data[name]["planner"]["key"] for name in ("calibration", "main")])


def _plan_hash(state):
    if "data_plan" in state:
        return hashlib.sha256(state["data_plan"]).hexdigest()
    return {name: _plan_hash(state[name]) for name in ("calibration", "main")}


def _interleaved_sources(loader):
    """Index image/text streams in the existing ordered stream identities."""
    if getattr(loader, "budget_policy", None) != "cumulative" or not getattr(loader, "mm", False):
        return {}
    return {
        stream.sid: i
        for i, stream in enumerate(loader.remote)
        if stream.config.data_type == "text" and stream.config.resolution_policy is not None
    }


def header(path):
    data, info, _ = _read_header(path)
    return data, info


def model_keys(keys):
    # TorchTitan flattens model keys into the root alongside named checkpoint states.
    non_model = ("optimizer.", "lr_scheduler.", "train_state.", "grain.", "dataloader.", "inkling2_mtp.")
    non_model += ("titaninfra_lora.",)
    return {key for key in keys if not key.startswith(non_model)}


def _read_header(path):
    from .execution import check_execution

    keys = extents(path)
    # Grain supports only the historical choices (including Qwen2.5 Flex).
    # Reject changed execution before reconciling or migrating a FULL source.
    check_execution(keys, "")
    model = model_keys(keys)
    require(model)
    buffers = {k for k in model if k.endswith(".expert_bias_E") and f"optimizer.state.{k}.step" not in keys}
    # Discover momentum-only parameters before reading the Grain header.
    # After loading, require the recorded optimizer kind to agree exactly.
    stepped = {k for k in model - buffers if f"optimizer.state.{k}.step" in keys}
    momentum_only = {k for k in model - buffers - stepped if f"optimizer.state.{k}.momentum_buffer" in keys}
    params = stepped | momentum_only
    opt = {key: "" for key in _FLEX_MARKERS if f"optimizer.{key}" in keys}
    for k in params:
        if k in stepped:
            meta = keys[f"optimizer.state.{k}.step"]
            opt[f"state.{k}.step"] = torch.empty(()) if hasattr(meta, "size") else 0
        opt[f"param_groups.{k}.lr"] = 0.0
    phased = "dataloader.calibration.data_plan" in keys
    slots = {"dataloader.calibration.data_plan", "dataloader.main.data_plan"} if phased else {"dataloader.data_plan"}
    require({k for k in keys if k.startswith("dataloader.") and k.endswith(".data_plan")} == slots)
    x = dict(
        dataloader={name: dict(data_plan=b"") for name in ("calibration", "main")} if phased else dict(data_plan=b""),
        train_state=dict(step=0, ntokens_seen=0),
        grain=dict(snapshot=b""),
    )
    # The snapshot lives in DCP. Select a read template from the inventory,
    # then require its mode and both sets of clocks to match the sealed header.
    target_optimizer = any(key.startswith("optimizer.") for key in keys)
    target_scheduler = any(key.startswith("lr_scheduler.") for key in keys)
    require(target_optimizer == target_scheduler)
    if target_optimizer:
        x.update(lr_scheduler=dict(last_epoch=0), optimizer=opt)
    else:
        require(
            not ({"optimizer", "lr_scheduler", "ema"} & keys.keys())
            and not any(key.startswith("ema.") for key in keys)
        )
        for name, dtype, shape in (("identity", torch.uint8, (32,)), ("versions", torch.int64, (2,))):
            field = keys.get(f"inkling2_mtp.{name}")
            require(
                isinstance(field, dcp.TensorStorageMetadata)
                and field.size == shape
                and field.properties.dtype == dtype
            )
    if any(key.startswith("inkling2_mtp.") for key in keys):
        from titaninfra.speculative.checkpoint import validate_draft_keys

        validate_draft_keys(keys)
        x["inkling2_mtp"] = dict(identity=torch.empty(32, dtype=torch.uint8), versions=torch.empty(2, dtype=torch.long))
    try:
        dcp.load(x, checkpoint_id=path, no_dist=True)
    except dcp.CheckpointException as exc:
        raise ValueError(f"local Grain header {path}: {exc.args[0]}: {exc}") from exc
    step = x["train_state"]["step"]
    data = _plans(x["dataloader"])
    info = pickle.loads(x["grain"]["snapshot"])
    from titaninfra.planning.recovery import check_grain_policy

    check_grain_policy(info)
    if isinstance(info.get("schedule"), dict):
        check_grain_policy(info["schedule"])
    if "writer" in info:
        WriterGeneration.from_header(info["writer"])
    offline = bool(_draft_target(info.get("schedule")))
    require(offline != target_optimizer and step == info["step"] > 0)
    if offline:
        require(
            not params and info["lr"] == {} and info["phase"] == _empty_phase()
            and "idle_encoders" not in info
        )
    else:
        require(step == x["lr_scheduler"]["last_epoch"])
    if "pretraining_loss" in info:
        PretrainingLoss.restore(info["pretraining_loss"], committed_step=step)
    _check_draft_header(x.get("inkling2_mtp"), info)
    require(
        info["plan"] == _plan_hash(x["dataloader"])
        and info["streams"]
        and info["model"] == model
        and info["params"] == params
    )
    main = data["main"] if phased else data
    require(main["steps"] + info["calibration"] == info["end"] >= step)
    idle = info.get("idle_encoders", set())
    require(isinstance(idle, set) and (offline or idle < params))
    dp = info["dp"]
    world_size = info.get("world_size", dp)
    require(type(dp) is int and dp > 0 and type(world_size) is int and world_size % dp == 0)
    _validate_source_mesh(info)
    validate_rng(info["streams"], world_size, info["cuda"])
    layout, groups = info["contract"]
    hashes = _v4_hash_contract(info.get("schedule"))
    if "hash_routes" in info.get("schedule", {}):
        require(groups and all(kind == "AdamW" for kind, _ in groups.values()))
        sha = info.get("hash_routes_sha256")
        require(isinstance(sha, str) and re.fullmatch("[a-f0-9]{64}", sha))
    else:
        require("hash_routes_sha256" not in info)
    if hashes:
        require({key for key in model if key.endswith(".tid2eid")} == hashes.keys())
        require(all(layout.get(key) == entry for key, entry in hashes.items()))
        require(set(hashes).isdisjoint(params) and "lora" not in info["schedule"])
        buffers.update(hashes)
    if "model_parallel" in info.get("schedule", {}):
        require("source_mesh" in info)
        _check_model_parallel(info["schedule"]["model_parallel"], dp=dp, world_size=world_size, layout=layout)
    frozen = info.get("frozen", set())
    require(isinstance(frozen, set) and frozen.isdisjoint(params))
    if "lora" in info.get("schedule", {}):
        from .lora import check_lora_identity

        spec = info["schedule"]["lora"]
        require({"dense_freeze", "frozen_layer_scalar"}.isdisjoint(info["schedule"]))
        require(_check_lora_contract(layout, groups, frozen, spec) == model and set(groups) == params)
        check_lora_identity(keys, spec["sha256"])
    else:
        require(not any(k.startswith("titaninfra_lora.") for k in keys))
        owners = {layout[k][0] for k in model - buffers}
        _check_frozen(owners, frozen, owners, info.get("schedule"), layout=layout)
        require(set(layout) == model and set(groups) == params and params | frozen == owners)
        for key in model - buffers:
            owner = layout[key][0]
            require(layout[owner] == layout[key] and owner in (params | frozen))
        require(buffers == {k for k, entry in layout.items() if entry[0] is None})
    require(set(info.get("schedule", {}).get("expert_bias", {})) == buffers - hashes.keys())
    rates = info["lr"]
    require(momentum_only == _flex_members(groups, info.get("schedule")))
    optimizer_digest = _flex_digest(x.get("optimizer", {}), info.get("schedule"))
    require(not (momentum_only & idle))
    per_parameter = any(kind in _MUON_TYPES for kind, _ in groups.values()) or _group_rates(info.get("schedule"))
    if per_parameter:
        require(isinstance(rates, dict) and rates.keys() == params and rates == info["phase"]["lr"])
        require(info["phase"]["next_lr"].keys() == params)
    expected = set()
    for k in model:
        _, shape, dtype = layout[k]
        require(keys[k].size == shape and keys[k].properties.dtype == dtype)
        if k not in params:
            continue
        kind = groups[k][0]
        if k in stepped:
            value = x["optimizer"][f"state.{k}.step"]
            require(type(value) is int if kind == "Muon" else torch.is_tensor(value) and value.ndim == 0)
            require(float(value) == (0 if k in idle else step))
            expected.add(f"optimizer.state.{k}.step")
        require(float(x["optimizer"][f"param_groups.{k}.lr"]) == (rates[k] if per_parameter else rates))
        moment_dtype = dtype if kind in _MUON_TYPES else _moment_dtype(dtype, info.get("schedule"))
        for name in _moments(kind):
            key = f"optimizer.state.{k}.{name}"
            expected.add(key)
            require(key in keys and keys[key].size == shape and keys[key].properties.dtype == moment_dtype)
    require({k for k in keys if k.startswith("optimizer.state.")} == expected)
    if "frozen_layer_scalar" in info.get("schedule", {}):
        # A stale group with no moments must not reintroduce a frozen or tied alias.
        require(
            {k for k in keys if k.startswith("optimizer.param_groups.") and k.endswith(".lr")}
            == {f"optimizer.param_groups.{name}.lr" for name in params}
        )
    require(re.fullmatch("[a-f0-9]{64}", info["next"]))
    require(checksum(path / "steps.jsonl") == info["history"])
    events = (path / "steps.jsonl").read_text().splitlines()
    require(len(events) == step)
    boundaries = info["boundaries"]
    require(set(boundaries) <= set(info["ancestors"]) and all(0 < n < step for n in boundaries.values()))
    if phased:
        require("interleaved_sources" not in info)
        prefix = data["calibration"]
        limit = info["calibration"]
        require(type(limit) is int and limit == prefix["steps"] > 0 and info["auto"] is True)
        require(info["schedule"]["calibration"] == limit and info["schedule"]["end"] == info["end"])
        require(prefix["mode"] == "infinite" and main["mode"] == "strict")
        require(prefix["size"] == main["size"] and prefix["planner"]["target"] == main["planner"]["target"])
        require(all(d.get("budget_policy") == "cumulative" for d in (prefix, main)))
        require(_plan_key(prefix) != _plan_key(main))
        attempt = _history(prefix, info, events[:limit], 0, False, 0)
        _history(main, info, events[limit:], 0, True, limit, attempt)
    else:
        _history(data, info, events, info["calibration"], info["auto"], 0)
    if step == info["end"]:
        require(info["next"] == digest(["end", step, main["terminal"]]))
    return data, info, optimizer_digest


def _group_placement(event, layout, size, lengths):
    """Check the saved rounding unit and the physical grid used on this attempt."""
    origin_dp, origin_local, pipeline = layout
    dp = len(event["rank_inputs"])
    gas, slots = event.get("gas"), event["physical_slots"]
    require(
        type(gas) is int and gas > 0 and gas % pipeline == 0
        and type(slots) is int and slots > 0 and slots % (size * dp * gas) == 0
    )
    local = slots // (size * dp * gas)
    if event["start"] == 0:
        require((dp, local) == (origin_dp, origin_local))
    # A finite tail or a resized grid can leave one partial physical group.
    require(0 <= slots - len(lengths) * size < dp * local * pipeline * size)
    stripes, extra = divmod(len(lengths), dp)
    require(
        all(type(n) is int and stripes <= n <= (stripes + bool(extra)) * size for n in event["rank_inputs"])
        and all(type(n) is int for n in event["rank_losses"])
        and sum(n > stripes * size for n in event["rank_inputs"]) <= extra
        and sum(n > stripes for n in event["rank_inputs"]) >= extra
    )
    if not stripes:
        require(sorted(n for n in event["rank_inputs"] if n) == sorted(lengths))
    return local


def _history(data, info, events, calibration, auto, base, attempt=None):
    from titaninfra.planning.inputs import (
        cumulative_budget_matches,
        finite_group_prefix_matches,
        finite_group_progress,
        group_prefix_matches,
    )
    from titaninfra.planning.recovery import checkpoint_group_layout, checkpoint_rollover

    p = data["planner"]
    for obj in (data, p):
        require(obj["checksum"] == digest({k: v for k, v in obj.items() if k != "checksum"}))
    require(data["version"] == 3 and p["cursor"]["step"] == len(events))
    rollover = checkpoint_rollover(data)
    policy = data.get("budget_policy", "exact")
    require(policy in ("exact", "cumulative"))
    cumulative = policy == "cumulative"
    size, target = data["size"], p["target"]
    finite = cumulative and auto
    require(("finite_budget" in data) == finite)
    schedule = info.get("schedule", {})
    layout = checkpoint_group_layout(data)
    group_rows = math.prod(layout)
    if layout:
        require(
            cumulative and not base and not calibration and not info.get("calibration")
            and data["steps"] == info["end"]
            and schedule.get("model_parallel", {}).get("num_pp_microbatches", 1) == layout[2]
        )
    attempt_local = None
    graph = None
    if "accelerator_graph" in schedule:
        from types import SimpleNamespace

        from titaninfra.config._execution import GrainGraph
        from titaninfra.planning.recovery import check_grain_graph_data

        saved = schedule["accelerator_graph"]
        require(isinstance(saved, dict))
        check_grain_graph_data(data)
        try:
            graph = GrainGraph(**saved)
        except TypeError as error:
            raise ValueError("Invalid Grain accelerator_graph checkpoint layout") from error
        # Fixed per_group checkpoints retain their original group count.
        # Only cumulative text may derive a new count for every journal row.
        require(graph.seq_len == size and graph.target == target and graph.dp == info["dp"])
        require(not base and not calibration and not info.get("calibration") and "weighted" in data)
        if cumulative:
            require(graph.groups is None and data["mode"] == ("strict" if auto else "infinite"))
        else:
            require(graph.groups is not None and data["mode"] in ("strict", "infinite"))
    full_rows = p.get("full_row_tail", False)
    if "full_row_tail" in p:
        require(full_rows is True and finite and "record_batch_size" not in data)
    record_batch = None
    repeating = "record_batch_size" in data and data.get("mode") == "infinite"
    if "record_batch_size" in data:
        from titaninfra.planning.recovery import record_batch_size

        parallel = schedule.get("model_parallel", {})
        require(
            cumulative
            and (auto is False if repeating else auto is True)
            and not base
            and not calibration
            and info["calibration"] == 0
            and parallel.get("pp", 1) == parallel.get("num_pp_microbatches", 1) == 1
        )
        record_batch = record_batch_size(data)
        if repeating:
            require(
                data["steps"] == info["end"]
                and {"inkling2_mtp", "draft_target_sha256", "builtin_mtp_lr"}.isdisjoint(schedule)
                and not any(isinstance(v, dict) and "builtin_mtp_scale" in v for v in schedule.get("recipe", ()))
            )
    text_streams = set()
    interleaved = info.get("interleaved_sources", {})
    if "interleaved_sources" in info:
        # The ledger has no per-row image counts. Only a sealed binding to
        # image/text sources may admit masked labels in a text stream.
        visual = data.get("visual")
        require(
            cumulative and not auto and data["mode"] == "infinite" and record_batch is None
            and data.get("weighted") is False and all(not z for _, _, z in p["trained"].values())
            and isinstance(visual, list) and len(visual) == 3 and isinstance(visual[0], dict) and visual[0]
            and isinstance(interleaved, dict) and interleaved and interleaved.keys() <= p["trained"].keys()
            and len(data["streams"]) == len(p["trained"])
            and all(type(i) is int and 0 <= i < len(data["streams"]) for i in interleaved.values())
            and len(set(interleaved.values())) == len(interleaved)
        )
    chunks = data.get("continuous_interleaved", [])
    if "continuous_interleaved" in data:
        # Ordered stream IDs are part of the sealed data plan. Historical
        # whole-document cursors cannot opt in by changing a journal span.
        require(
            isinstance(chunks, list) and chunks
            and chunks == [sid for sid in sorted(interleaved, key=interleaved.get) if sid in chunks]
        )
    if cumulative:
        require(
            data.get("mode") in ("strict", "infinite")
            and (not finite or data["mode"] == "strict")
            and calibration == 0
            and type(data["steps"]) is int
            and type(target) is int
            and type(size) is int
            and target >= size > 0
        )
        # Use the committed totals: a stream with no rows in this update
        # may still carry a partially consumed text record from an earlier one.
        text_streams = {k for k, (n, _, z) in p["trained"].items() if n and not z}
        if text_streams and not repeating:
            require(record_batch is None)
            if finite:
                require(not layout and all(not z for _, _, z in p["trained"].values()))
            elif len(p["trained"]) == 1:
                # The loader checks the exact packing rule via the planner
                # key. Only an unweighted text stream can use this ledger.
                require(
                    auto is False
                    and data["mode"] == "infinite"
                    and data.get("weighted") is False
                    and len(data["streams"]) == 1
                )
    if finite:
        from titaninfra.planning.inputs import finite_steps

        budget = data["finite_budget"]
        require(isinstance(budget, list) and len(budget) == 2 and all(type(x) is int for x in budget))
        total, longest = budget
        if record_batch is None:
            require(0 < longest <= min(size, total))
            if full_rows:
                require(longest == size and all(not z and n == labels for n, labels, z in p["trained"].values()))
            require(finite_steps(total, longest, target, full_row_tail=full_rows) == data["steps"])
        observed = 0
    ledger = {k: [0, 0, 0] for k in p["trained"]}
    totals = [0, 0, 0]
    rows = 0
    previous = {}
    sources, last = {}, {}
    first_pass: list[int] = []
    record_epoch = record_offset = 0
    source_size = None
    seen_epoch: dict[int, int] = {}
    calibrated = {k: [0, 0, 0] for k in ledger}
    boundaries = info["boundaries"]
    offline = _draft_target(info.get("schedule"))
    for i, line in enumerate(events):
        e = json.loads(line)
        if offline:
            require(e["lr"] == {})
        require(("record_losses" in e) == (record_batch is not None))
        require(
            e["step_id"] == base + i
            and e["run_id"] == info["run"]
            and (cumulative or e["global_input_tokens"] == target)
            and e["plan_digest"]
            and digest(e["row_hashes"]) == e["realized_digest"]
        )
        require(
            e["logical"] == logical(e)
            and e["key"] == p["key"]
            and (e["parent"] is None or e["parent"] in info["ancestors"])
        )
        current = _attempt_layout(e, boundaries)
        if current != attempt:
            require(current[0] == base + i)
            attempt = current
            attempt_local = None
        require(ledger.keys() == e["per_stream"].keys() == e["occurrences"].keys() == e["row_counts"].keys())
        require(e["pending"] == {k: v["pending"] for k, v in e["occurrences"].items()})
        require((e["terminal"] is not None) == (auto and base + i + 1 == info["end"]))
        if e["terminal"] is not None:
            require(isinstance(e["terminal"], dict) and set(e["terminal"]) == {"streams", "totals", "tail", "rows"})
        actual = e["global_input_tokens"]
        inputs, losses = e["rank_inputs"], e["rank_losses"]
        require(len(inputs) == len(losses) > 0 and sum(inputs) == actual and sum(losses) == e["global_loss_tokens"] > 0)
        require(all(0 <= y <= x for x, y in zip(inputs, losses, strict=True)))
        require(all(type(count) is int and count >= 0 for count in e["row_counts"].values()))
        require(sum(e["row_counts"].values()) == len(e["row_hashes"]))
        require(len(e["row_hashes"]) * size == actual + e["in_row_padding"] == e["physical_slots"] - e["dummy_slots"])
        require(e["dummy_slots"] >= 0 and e["in_row_padding"] >= 0)
        if graph is not None:
            require("gas" in e)
            graph.validate_counts(SimpleNamespace(**e))
        if text_streams:
            require(isinstance(e.get("spans"), dict) and all(isinstance(e["spans"].get(k), list) for k in text_streams))
        if finite or repeating:
            require(all(type(x) is int for x in inputs + losses))
        if record_batch is not None:
            require(e["global_trajectories"] == (record_batch if data["weighted"] else 0))
        if (record_batch is not None or layout) and i + 1 == len(events):
            anchor = p.get("anchor")
            require(isinstance(anchor, dict) and anchor.get("step_digest") == e["plan_digest"])
            prior = anchor.get("previous")
            require(isinstance(prior, dict) and prior.get("trained") == ledger)
            epoch, offset = (record_epoch, record_offset) if repeating or layout else (0, rows)
            require(prior.get("cursor") == dict(step=i, epoch=epoch, offset=offset, last_row_id=rows - 1))
            require(anchor.get("binding") == digest((prior, e["plan_digest"])))
            if repeating and i:
                require(prior.get("state", {}).get("positions") == {k: [v[1] + 1, 0] for k, v in last.items()})
        lengths = []
        _check_coordinates(
            e, rows, size, sources, last, previous,
            record_batch=record_batch, repeating=repeating, lengths=lengths if layout else None,
            visual=data.get("visual"),
        )
        if layout:
            require("coordinates" in e)
            if finite:
                require(finite_group_prefix_matches(
                    lengths, group_rows, prior_rows=rows, prior_tokens=totals[0], step=i + 1,
                    total_rows=p["finite_rows"], total=total, steps=data["steps"],
                ))
                # A repeat can cross source epochs within one packed row.
                # The finite cursor counts rows over the entire selection.
                record_offset += len(lengths)
            else:
                deficit = i * target - totals[0]
                require(group_prefix_matches(
                    lengths, group_rows, prior_deficit=deficit, overshoot=actual - target - deficit
                ))
                if rollover != "legacy":
                    # Independent stream passes may differ even within one row.
                    # The placement cursor counts the global committed prefix.
                    record_offset += len(lengths)
                else:
                    for _, parts in e["coordinates"]["rows"]:
                        epoch = parts[0][0]
                        require(all(part[0] == epoch for part in parts))
                        if epoch != record_epoch:
                            require(epoch == record_epoch + 1 and record_offset > 0)
                            record_epoch, record_offset = epoch, 0
                        record_offset += 1
            local = _group_placement(e, layout, size, lengths)
            require(attempt_local is None or local == attempt_local)
            attempt_local = local
        if repeating:
            # Shuffle changes the order of source indices each epoch. Every
            # admitted source still occurs once per complete pass. Ordinals
            # include rejected inputs while the cursor counts emitted rows.
            for _, parts in e["coordinates"]["rows"]:
                epoch, _, index, _, _ = parts[0]
                if epoch != record_epoch:
                    require(epoch == record_epoch + 1 and record_offset == len(seen_epoch) > 0)
                    record_epoch, record_offset = epoch, 0
                require(seen_epoch.get(index, -1) == epoch - 1)
                seen_epoch[index] = epoch
                record_offset += 1
        if finite:
            require("coordinates" in e)
            for position, (_, parts) in enumerate(e["coordinates"]["rows"], start=rows):
                observed = max(observed, sum(stop - start for _, _, _, start, stop in parts) - 1)
                if record_batch is not None:
                    # Pass zero retains source ordinals, including gaps from filtering.
                    # Repeats are dense prefixes of that exact unshuffled sequence.
                    epoch, ordinal, index, start, _ = parts[0]
                    require(start == 0)
                    if epoch == 0:
                        require(index == ordinal)
                        first_pass.append(index)
                    else:
                        require(
                            ordinal < len(first_pass)
                            and position == epoch * len(first_pass) + ordinal
                            and index == first_pass[ordinal]
                        )
            require(observed <= longest)
            require(
                list(map(sum, zip(*e["per_stream"].values(), strict=True)))
                == [actual, e["global_loss_tokens"], e["global_trajectories"]]
            )
        for k, o in e["occurrences"].items():
            old = previous.get(k, {})
            require(all(type(x) is int and x >= 0 for x in o.values()))
            require(o["admitted"] == o["trained"] + o["pending"] + o["dropped"])
            require(o["excluded"] == sum((e["exclusions"] if auto else e["audit"])[k].values()))
            require(all(o[x] >= old.get(x, 0) for x in ("trained", "admitted", "calibration", "dropped")))
            require(o["calibration"] == (o["trained"] if i < calibration else old.get("calibration", 0)))
            require(o["pending"] == 0 if e["terminal"] is not None else o["dropped"] == 0)
            if auto and old:
                require(o["admitted"] == old["admitted"] and o["excluded"] == old["excluded"])
            n, labels, z = e["per_stream"][k]
            completed = o["trained"] - old.get("trained", 0)
            if repeating:
                require(completed == record_batch and not o["partial_tokens"] and not o["pending"])
                require(o["excluded"] >= old.get("excluded", 0))
                # At the first wrap the journal reveals the physical source
                # size, including filtered records. Subsequent wraps must agree.
                reads = o["trained"] + o["excluded"]
                position = last[k][1] + 1
                if record_epoch and source_size is None:
                    source_size = (reads - position) // record_epoch
                require(reads == record_epoch * (source_size or 0) + position)
                require(source_size is None or record_offset <= position <= source_size)
            if cumulative:
                require(not o["dropped"] and all(type(x) is int for x in (n, labels, z)))
                if k in text_streams:
                    require("coordinates" in e and not z)
                    if k in interleaved:
                        if k not in chunks:
                            require(not o["partial_tokens"] and all(start == 0 for start, _ in e["spans"][k]))
                    else:
                        require(labels == n)
                    require(finite or o["pending"] == int(bool(o["partial_tokens"])))
                else:
                    require(e["row_counts"][k] <= z <= n and (finite or not o["pending"]) and not o["partial_tokens"])
                    require(completed == z and not e.get("spans", {}).get(k))
            if z:
                require(completed == z and not o["partial_tokens"])
            else:
                offset = old.get("partial_tokens", 0)
                tokens = started = 0
                spans = e["spans"][k]
                for index, (start, stop) in enumerate(spans):
                    require(0 <= start < stop and (start == offset or (index and start == 0)))
                    started += start == 0
                    tokens += stop - start
                    offset = stop
                # Each real row loses one token to the input/label shift.
                require(tokens == n + e["row_counts"][k])
                require(started + bool(old.get("partial_tokens")) == completed + bool(o["partial_tokens"]))
                if not spans or o["partial_tokens"]:
                    require(offset == o["partial_tokens"])
            require(
                0 <= labels <= n <= data["size"] * e["row_counts"][k] and 0 <= z and bool(n) == bool(e["row_counts"][k])
            )
            if i < calibration:
                calibrated[k] = [x + y for x, y in zip(calibrated[k], (n, labels, z), strict=True)]
        previous = e["occurrences"]
        for k, v in ledger.items():
            ledger[k] = [x + y for x, y in zip(v, e["per_stream"][k], strict=True)]
        rows += len(e["row_hashes"])
        for j, key in enumerate(("input_tokens", "loss_tokens", "trajectories")):
            totals[j] += e["global_" + key]
            require(totals[j] == e[key + "_total"])
        if finite:
            steps = data["steps"]
            if layout:
                require(finite_group_progress(
                    rows=rows, tokens=totals[0], step=i + 1, total_rows=p["finite_rows"],
                    total=total, steps=steps, longest=longest, group_rows=group_rows,
                ))
            elif full_rows:
                require(totals[0] == totals[1] == rows * size == min((i + 1) * target, total) and not totals[2])
            elif record_batch is None:
                error = totals[0] * steps - (i + 1) * total
                require(-longest * steps <= 2 * error < longest * steps)
            else:
                require(rows == totals[2] == (i + 1) * record_batch)
            if i + 1 == steps:
                require(totals[0] == total and observed == longest)
            else:
                require(totals[0] < total and any(e["pending"].values()))
        elif repeating:
            require(rows == (i + 1) * record_batch)
        elif cumulative:
            require(cumulative_budget_matches(
                tokens=totals[0], step=i + 1, target=target, seq_len=size, group_layout=layout
            ))
    require(
        rows == p["cursor"]["last_row_id"] + 1 and totals == list(map(sum, zip(*p["trained"].values(), strict=True)))
    )
    if not events:
        require(ledger == p["trained"] == p["calibrated"] and data["terminal"] is None)
        require(
            all(
                not o["trained"] and not o["calibration"] and not o["dropped"] and o["pending"] == o["admitted"]
                for o in data["occurrences"].values()
            )
        )
        return attempt
    require(
        ledger == p["trained"]
        and e["terminal"] == data["terminal"]
        and e["occurrences"] == data["occurrences"]
        and e["audit"] == p["state"]["audit"]
        and e["exclusions"] == data["exclusions"]
    )
    require(calibrated == p["calibrated"])
    if len(events) + base == info["step"]:
        require(info["dp"] == len(e["rank_inputs"]))
        # Earlier attempts may have used a different placement. The header
        # describes the last committed layout, not the next mesh or cursor.
        if "record_placement" in e:
            require(info.get("record_layout") == "pairs-v1")
        else:
            require("record_layout" not in info)
    if repeating or layout:
        require((p["cursor"]["epoch"], p["cursor"]["offset"]) == (record_epoch, record_offset))
    if repeating:
        require(p["state"]["positions"] == {k: [v[1] + 1, 0] for k, v in last.items()})
    for k, o in previous.items():
        require(o["calibration"] == p["prefix"][k] and o["trained"] == p["started"][k] - bool(o["partial_tokens"]))
        if k in text_streams:
            index, offset = p["state"]["positions"][k]
            require(offset == o["partial_tokens"] and (not finite or index == o["trained"]))
        if data["terminal"] is not None:
            stream = data["terminal"]["streams"][k]
            require(
                stream["trained"] == ledger[k]
                and stream["calibration"] == calibrated[k]
                and stream["trained_rows"] == p["chains"][k]
            )
            require(stream["selected"] == [a + b for a, b in zip(ledger[k], stream["dropped"], strict=True)])
    if data["terminal"] is not None:
        terminal = data["terminal"]
        required = {"selected", "trained", "calibration", "dropped"}
        require(set(terminal) == {"streams", "totals", "tail", "rows"} and terminal["streams"].keys() == ledger.keys())
        require(terminal["totals"].keys() == required and re.fullmatch("[0-9a-f]{64}", terminal["tail"]))
        for k, stream in terminal["streams"].items():
            require(
                stream.keys()
                == required | {"trained_rows", "dropped_rows", "selected_ids", "excluded_ids", "exclusions"}
            )
            require(stream["exclusions"] == data["exclusions"][k])
            for key in required:
                require(len(stream[key]) == 3 and all(type(v) is int and v >= 0 for v in stream[key]))
            if stream["selected"][2]:
                require(stream["dropped"][2] == previous[k]["dropped"])
        _check_tail(data, rows)
        for name, counts in data["terminal"]["totals"].items():
            require(
                counts == list(map(sum, zip(*(v[name] for v in data["terminal"]["streams"].values()), strict=True)))
            )
    return attempt


def _validate_hash_workers(hash_workers):
    if type(hash_workers) is not int or not 1 <= hash_workers <= 8:
        raise ValueError("Grain hash_workers must be an integer between 1 and 8")


def _hash_checkpoint_files(path, names, hash_workers, *, operation, metadata_sha256=None):
    def hash_file(name):
        return read_checkpoint_hash(path / name)[1]

    files = {name: hash_file(name) for name in names if not name.endswith(".distcp")}
    if metadata_sha256 is not None and files[".metadata"] != metadata_sha256:
        raise ValueError(f"Grain checkpoint {path / '.metadata'} changed before sealing READY (SHA-256 mismatch)")
    shards = [name for name in names if name.endswith(".distcp")]
    workers = min(hash_workers, len(shards))
    started = time.perf_counter()
    paths = [path / name for name in shards]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(read_checkpoint_hash, paths))
    else:
        results = [read_checkpoint_hash(p) for p in paths]
    for name, (_, sha) in zip(shards, results, strict=True):
        files[name] = sha
    logging.getLogger(__name__).info(
        "Grain checkpoint hash operation=%s shards=%d readers=%d bytes=%d seconds=%.6f path=%s",
        operation,
        len(shards),
        workers,
        sum(n for n, _ in results),
        time.perf_counter() - started,
        path,
    )
    return {name: files[name] for name in names}


def _file_stamps(path, names):
    return {name: _fingerprint((path / name).lstat()) for name in names}


def _stamp_changes(before, after):
    # Keep the field order of checkpoint_hash._fingerprint. Never restat to explain a rejected observation.
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    return {
        name: {
            key: {"before": old, "after": new}
            for key, old, new in zip(fields, before[name], after[name], strict=True)
            if old != new
        }
        for name in sorted(before.keys() & after.keys())
        if before[name] != after[name]
    }


def _check_stamps(path, before, *, phase, refreshed=None):
    names = {file.name for file in path.iterdir()}
    if phase == "verifying":
        # A reader owns the receipt, its entries and the DCP shard inventory.
        names = {name for name in names if name in before or name.endswith(".distcp")}
    after = _file_stamps(path, names & before.keys())
    if names != before.keys() or (after != before and after != refreshed):
        changes = {
            "added": sorted(names - before.keys()),
            "removed": sorted(before.keys() - names),
            "changed_stamps": _stamp_changes(before, after),
        }
        raise ValueError(f"Grain checkpoint {path} changed while {phase} READY: {json.dumps(changes)}")
    return after


def _on_efc(path: Path) -> bool:
    """Match the device, including bind mounts, without depending on a cluster path prefix."""
    try:
        device = path.stat().st_dev
        number = f"{os.major(device)}:{os.minor(device)}".encode()
        with Path("/proc/self/mountinfo").open("rb") as mounts:
            return any(b" - fuse.aliyun-alinas-efc " in line and line.split(maxsplit=3)[2] == number for line in mounts)
    except (AttributeError, OSError):
        return False


_settle_sleep = time.sleep


def _save_dcp(states, directory: Path) -> None:
    """Save only inside the fresh, private directory owned by publish()."""
    writer = BoundedFileSystemWriter(directory, overwrite=False)
    if not _on_efc(directory):
        dcp.save(states, storage_writer=writer)
        return

    from torch.distributed.checkpoint.filesystem import FileSystem

    class StagedFileSystem(FileSystem):
        def rm_file(self, path) -> None:
            raise FileExistsError(f"Refusing to replace a staged DCP file: {path}")

        def rename(self, path, new_path) -> None:
            # EFC can refresh a renamed inode's ctime minutes later.
            # Only the outer directory rename publishes this transaction.
            src, dst = Path(path), Path(new_path)
            if src != directory / ".metadata.tmp" or dst != directory / ".metadata":
                raise ValueError(f"Unexpected staged DCP rename: {src} -> {dst}")
            before = _fingerprint(src.lstat())
            with dst.open("xb") as stream:
                size, sha = read_checkpoint_hash(src, nonempty=True, sink=stream)
                stream.flush()
                os.fsync(stream.fileno())
            read_checkpoint_hash(dst, expected_size=size, expected_sha256=sha)
            if _fingerprint(src.lstat()) != before:
                raise ValueError(f"Staged DCP metadata changed before publication: {src}")
            src.unlink()
            logging.getLogger(__name__).info("Grain EFC metadata copied bytes=%d sha256=%s", size, sha)

    writer.fs = StagedFileSystem()
    dcp.save(states, storage_writer=writer)


def _prepare_efc_write(path, initial):
    """Pin the newly renamed DCP metadata before the first scan, never during verification."""
    metadata = initial[".metadata"]
    if metadata[4] <= metadata[3] or not _on_efc(path):
        return initial, None
    # EFC can replace a cached rename ctime with the exact original mtime. Accept
    # only this transition before hashing, and require the same metadata bytes.
    _, sha = read_checkpoint_hash(path / ".metadata", nonempty=True)
    refreshed = {**initial, ".metadata": (*metadata[:4], metadata[3])}
    start = time.monotonic()
    for _ in range(45):
        _settle_sleep(1)
        current = _check_stamps(path, initial, phase="preparing", refreshed=refreshed)
        if current == refreshed:
            break
    logging.getLogger(__name__).info(
        "Grain EFC metadata preparation path=%s seconds=%.6f changed_stamps=%s",
        path,
        time.monotonic() - start,
        json.dumps(_stamp_changes(initial, current)),
    )
    return current, sha


def _write_ready(path, *, hash_workers):
    _validate_hash_workers(hash_workers)
    names = tuple(file.name for file in path.iterdir())
    if ".metadata" not in names:
        raise ValueError(f"Grain checkpoint {path} is missing .metadata before sealing READY")
    stamps, anchor = _prepare_efc_write(path, _file_stamps(path, names))
    receipt = _hash_checkpoint_files(path, names, hash_workers, operation="seal", metadata_sha256=anchor)
    _check_stamps(path, stamps, phase="sealing")
    (path / "READY").write_text(json.dumps(receipt))


def verify(path, *, full=False, hash_workers=_DEFAULT_HASH_WORKERS):
    return digest(_verified_files(path, full=full, hash_workers=hash_workers))


def _verified_files(path, *, full, hash_workers):
    _validate_hash_workers(hash_workers)
    stamps = _file_stamps(path, ("READY",)) if full else None
    receipt = json.loads((path / "READY").read_text())
    for name in receipt:
        require(Path(name).name == name)
    shard_names = {file.name for file in path.glob("*.distcp")}
    expected = {name for name in receipt if name.endswith(".distcp")}
    if expected != shard_names:
        raise ValueError(
            f"inconsistent Grain FULL checkpoint or lineage at {path}: "
            f"added={sorted(shard_names - expected)}, removed={sorted(expected - shard_names)}"
        )
    if full:
        stamps.update(_file_stamps(path, receipt))

    def check_sha(name, actual):
        if actual != receipt[name]:
            raise ValueError(f"inconsistent Grain FULL checkpoint or lineage at {path / name}: READY SHA-256 mismatch")

    # Check small files before starting shard readers. Full verification
    # retains the same digest and inventory as the lightweight receipt check.
    for name in receipt:
        if not name.endswith(".distcp"):
            check_sha(name, checksum(path / name))
    required = {".metadata", "steps.jsonl", *shard_names}
    if plan := read_override(path):
        required.update((MANIFEST, *plan["files"]))
    require(set(receipt) == required)
    if full:
        shards = tuple(name for name in receipt if name in shard_names)
        actual = _hash_checkpoint_files(path, shards, hash_workers, operation="verify")
        _check_stamps(path, stamps, phase="verifying")
        for name in shards:
            check_sha(name, actual[name])
    return receipt


def check_directory(path, *, grain=False, expected_next=None, hash_workers=_DEFAULT_HASH_WORKERS):
    try:
        keys = extents(path)
        if grain or "dataloader.data_plan" in keys or (path / "READY").exists():
            verify(path, full=True, hash_workers=hash_workers)
            _, info = header(path)
            if info["step"] < info["end"]:
                require(expected_next == info["next"])
            require(path.name == f"step-{info['step']}")
        else:
            require(
                any(k.startswith("dataloader.") for k in keys)
                and {"lr_scheduler.last_epoch", "train_state.step"} <= keys.keys()
                and any(k.startswith("optimizer.") for k in keys)
            )
    except Exception as exc:
        raise AssertionError(f"invalid full checkpoint {path}") from exc


def latest(root):
    candidates = (
        p for p in root.glob("step-*") if re.fullmatch(r"step-(0|[1-9][0-9]*)", p.name) and (p / ".metadata").is_file()
    )
    return max(candidates, key=lambda p: int(p.name[5:]), default=None)


def _check_seed(path):
    keys = extents(path)
    require(keys)
    if any(name.startswith("titaninfra_lora.") for name in keys):
        raise ValueError("A Grain LoRA adapter step cannot initialize a model-only base")


def seed_receipt(path):
    _check_seed(path)
    return digest({f.name: checksum(f) for f in [path / ".metadata", *path.glob("*.distcp")]})


def _sealed_seed(path, *, full, hash_workers):
    """Preserve the model-only identity and separately pin the whole Grain commit."""
    files = _verified_files(path, full=full, hash_workers=hash_workers)
    seed = {name: sha for name, sha in files.items() if name == ".metadata" or name.endswith(".distcp")}
    return digest(seed), digest(files)


@dataclass(frozen=True)
class Selection:
    path: Path | None = None
    receipt: str | None = None
    data: dict | None = None
    info: dict | None = None
    origin: Path | None = None
    source: Path | None = None
    model_only: bool = False
    hf: bool = False
    folder: bool = False
    hash_workers: int = _DEFAULT_HASH_WORKERS
    seed_seal: str | None = None
    writer: WriterGeneration | None = None
    approved_receipt: str | None = None
    optimizer_digest: str | None = None

    def claim(self, root: Path) -> None:
        """Fence the previous generation before migrating a source or publishing updates."""
        local = self.folder and self.source is None
        prior = None
        if local and self.info and "writer" in self.info:
            prior = WriterGeneration.from_header(self.info["writer"])
        if self.writer is None:
            if prior is not None:
                raise ValueError("A protected Grain checkpoint requires a planned elastic writer")
            check_writer(root, None)
            return
        parent = _CommitParent(self.path, self.receipt if self.info else None) if local else _CommitParent(None)
        root.mkdir(parents=True, exist_ok=True)
        with _publication_lock(root):
            parent.check(root)
            if prior is not None and not self.writer.follows(self.info["writer"]):
                if self.writer.owner == prior.owner or self.approved_receipt != self.receipt or not self.receipt:
                    raise ValueError("A new Grain writer requires approval of the exact parent receipt")
            admit_writer(root, self.writer, replace=prior)

    def verify(self, path):
        if self.seed_seal is not None:
            self.verify_seed(path, full=True)
        elif self.info:
            require(verify(path, full=True, hash_workers=self.hash_workers) == self.receipt)
        elif self.receipt:
            require(seed_receipt(path) == self.receipt)

    def verify_seed(self, path, *, full):
        require(self.model_only and not self.hf and self.info is None)
        require(_sealed_seed(path, full=full, hash_workers=self.hash_workers) == (self.receipt, self.seed_seal))

    def migrate(self):
        if self.source is None:
            return
        self.verify(self.source)
        self.claim(self.path.parent)

        def copy(tmp):
            shutil.copytree(self.source, tmp, dirs_exist_ok=True)
            self.verify(tmp)
            if self.info:
                require(header(tmp) == (self.data, self.info))

        publish(self.path, copy, parent=_CommitParent(None), writer=self.writer)

    def setup(self, setup, *, lora_base=None):
        saved_lora = "lora" in ((self.info or {}).get("schedule") or {})
        if self.info and saved_lora != (lora_base is not None):
            raise ValueError("Cannot switch between full training and LoRA on a Grain cursor")
        if lora_base is not None:
            if not lora_base.initial_load_path or (not self.info and (self.folder or not self.model_only)):
                raise ValueError("Grain LoRA requires a separate model-only base and no step-0 in the output folder")
            base = Path(lora_base.initial_load_path).resolve(strict=True)
            if not lora_base.initial_load_in_hf:
                base = latest(base) or base
            if self.info:
                require(base != self.path and base != self.source)
            else:
                require((base, lora_base.initial_load_in_hf) == (self.path, self.hf))
            return replace(setup, initial_load_path=str(base), initial_load_in_hf=lora_base.initial_load_in_hf)
        initial = str(self.path) if self.path and not self.folder else None
        return replace(setup, initial_load_path=initial, initial_load_in_hf=self.hf)


def candidate(path, train):
    if path.name == "step-0":
        return Selection(path, seed_receipt(path), model_only=True)
    seal = verify(path)
    data, info, optimizer_digest = _read_header(path)
    ancestors = info.get("ancestors", ())
    require(len(set(ancestors)) == len(ancestors) <= info["step"] and seal not in ancestors)
    require(info.get("parent") == (ancestors[-1] if ancestors else None))
    require(
        path.name == f"step-{info['step']}"
        and (data["main"] if "main" in data else data)["size"] == train.seq_len
        and info["calibration"] == getattr(train.moe_bias_schedule, "calibration_steps", 0)
    )
    return Selection(
        path, seal, data, info, hash_workers=train.grain_checkpoint_hash_workers, optimizer_digest=optimizer_digest
    )


def discover(fn, *, writer: WriterGeneration | None = None):
    """Exchange local decisions without taking ownership of TorchTitan's default PG."""
    import torch.distributed as dist

    from titaninfra.data.grain_workers import Group

    def local():
        nonlocal choice
        try:
            choice = fn()
            if writer is not None:
                choice = replace(choice, writer=writer)
        except dcp.CheckpointException as exc:
            raise ValueError(str(exc)) from exc
        return (
            choice.path,
            choice.source,
            choice.receipt,
            choice.seed_seal,
            choice.optimizer_digest,
            choice.folder,
            choice.model_only,
            choice.hf,
            digest(choice.data),
            (choice.info or {}).get("plan"),
            choice.writer,
        )

    choice = None
    if dist.is_initialized() or int(os.getenv("WORLD_SIZE", "1")) == 1:
        Group().agree(local)
    else:
        from datetime import timedelta

        rendezvous = dist.rendezvous("env://", timeout=timedelta(minutes=10))
        store, rank, size = next(rendezvous)
        namespace = (
            f"{writer.epoch}/{writer.slot}" if writer is not None else os.getenv("TORCHELASTIC_RESTART_COUNT", "0")
        )
        store = dist.PrefixStore("grain-discovery/" + namespace, store)
        # The agent store outlives each collective, including failed selections.
        round_id = store.add(f"round/{rank}", 1)
        store = dist.PrefixStore(f"rounds/{round_id}", store)
        try:
            result = None, local()
        except Exception as exc:
            result = f"rank {rank}: {type(exc).__name__}: {exc}", None
        store.set(str(rank), pickle.dumps(result))
        results = [pickle.loads(store.get(str(i))) for i in range(size)]
        store.set(f"done/{rank}", "1")
        store.wait([f"done/{i}" for i in range(size)])
        for error, value in results:
            if error:
                raise ValueError(error)
        require(all(item == results[0] for item in results))
    return choice


def select(train, setup):
    root = (Path(setup.dump_folder) / setup.ckpt_subdir).resolve()
    chosen = latest(root)
    if train.resume_from:
        src = Path(train.resume_from).resolve(strict=True)
        parent = src.parent if src.name.startswith(("step-", "step_")) else src
        path = latest(parent)
        if not path:
            raise ValueError(f"no completed DCP checkpoint in {parent}")
        source = candidate(path, train)
        if not chosen:
            # A sealed writer belongs to its original root. Read the FULL
            # state in place so a retry before the first local commit cannot
            # mistake that writer for the destination's admitted generation.
            if source.info and "writer" in source.info:
                return source
            return replace(source, path=root / path.name, source=path, folder=True)
        target = candidate(chosen, train)
        if source.receipt != target.receipt:
            require(target.info and source.receipt in target.info.get("ancestors", ()))
            if source.info:
                require(source.info["run"] == target.info["run"] and source.info["step"] < target.info["step"])
                require(
                    tuple(target.info["ancestors"][: target.info["ancestors"].index(source.receipt)])
                    == tuple(source.info.get("ancestors", ()))
                )
        return replace(target, folder=True, origin=parent)
    if chosen:
        return replace(candidate(chosen, train), folder=True)
    if not setup.initial_load_path:
        return Selection()
    path = Path(setup.initial_load_path).resolve(strict=True)
    if setup.initial_load_in_hf:
        return Selection(path, model_only=True, hf=True)
    path = latest(path) or path
    if train.initial_load_model_only:
        if os.path.lexists(path / "READY"):
            workers = train.grain_checkpoint_hash_workers
            receipt, seal = _sealed_seed(path, full=False, hash_workers=workers)
            _check_seed(path)
            return Selection(path, receipt, model_only=True, hash_workers=workers, seed_seal=seal)
        return Selection(path, seed_receipt(path), model_only=True)
    return candidate(path, train)


def _group_rates(schedule):
    return bool(schedule and (
        schedule.get("layer_lr_overrides") or schedule.get("vision_training") or "builtin_mtp_lr" in schedule
    ))


def _empty_phase():
    return dict(lr={}, next_lr={}, metrics={})


def phase(trainer, schedule=None):
    if _draft_target(schedule):
        # The private optimizer is part of inkling2_mtp. It has its own
        # update count, which may lag the number of consumed batches.
        return _empty_phase()
    engine = trainer.engine
    step = engine.num_completed_steps
    schedulers = engine.optim.lr_schedulers
    model = engine.model_parts
    names = {p: n for n, p in _named_parameters(model, schedule=schedule)}
    rates, following = {}, {}
    for s in schedulers.schedulers:
        require(s.last_epoch == step)
        for group, base, fn, host in zip(s.optimizer.param_groups, s.base_lrs, s.lr_lambdas, s.host_lrs, strict=True):
            require(float(group["lr"]) == host == base * fn(step))
            next_rate = base * fn(step + 1)
            for param in group["params"]:
                require(param in names and names[param] not in rates)
                rates[names[param]] = host
                following[names[param]] = next_rate
        if step:
            kind = _optimizer_kind(s.optimizer)
            if kind in _FLEX_SCHEDULES:
                require(set(s.optimizer.state) == {p for g in s.optimizer.param_groups for p in g["params"]})
                for param, state in s.optimizer.state.items():
                    _validate_flex_state(state, param, schedule, kind)
                continue
            encoders = _inactive_owners(model, trainer.dataloader, schedule)
            optional = {p for p, name in names.items() if name in encoders}
            require(
                all(
                    float(v["step"]) == step or (p in optional and float(v["step"]) == 0)
                    for p, v in s.optimizer.state.items()
                )
            )
    if _group_rates(schedule) or any(_optimizer_kind(s.optimizer) in _MUON_TYPES for s in schedulers.schedulers):
        return dict(lr=rates, next_lr=following, metrics=schedulers.get_metrics())
    (rate,) = set(rates.values())
    (next_rate,) = set(following.values())
    return dict(lr=rate, next_lr=next_rate, metrics=schedulers.get_metrics())


def _draft_clock(policy, version, step):
    if (
        type(policy) is not int or policy != 0 or type(version) is not int
        or type(step) is not int or not 0 <= version <= step
    ):
        raise ValueError("Invalid Grain draft_only policy or private decoder version")
    return {"policy_version": policy, "draft_version": version}


def _check_draft_header(draft, info):
    schedule = info.get("schedule", {})
    identity = schedule.get("inkling2_mtp")
    offline = _draft_target(schedule)
    if not offline:
        require("policy_version" not in info and "draft_version" not in info)
    if draft is None and identity is None:
        require(not offline)
        return
    if draft is None or bytes(draft["identity"].tolist()).hex() != identity:
        raise ValueError("Grain checkpoint missing Mini draft or draft identity differs")
    policy, version = draft["versions"].tolist()
    if offline:
        saved = _draft_clock(info.get("policy_version"), info.get("draft_version"), info["step"])
        if saved != _draft_clock(policy, version, info["step"]):
            raise ValueError("Grain draft_only versions differ from private decoder state")
        return
    if policy != info["step"] or not 0 <= version <= policy:
        raise ValueError("Mini draft version disagrees with the Grain checkpoint")


class Transaction:
    snapshot = b""
    lora_binding = None
    _base_loaded = False
    _pp = 1
    _pp_rank = 0
    _pretraining_loss: PretrainingLoss | None = None

    def __init__(
        self, trainer, selection, train, *, model_config=None, pretraining_loss: PretrainingLoss | None = None,
        execution: Execution | None = None,
    ):
        self.trainer = trainer
        self.manager = m = trainer.engine.checkpointer
        self.final_hf_export = getattr(train, "last_save_in_hf", False)
        phases = trainer.dataloader if isinstance(trainer.dataloader, GrainPhases) else None
        loader = phases.main if phases else trainer.dataloader
        self.group = g = loader.group
        self.root = Path(m.folder).resolve()
        selection = replace(selection, hash_workers=train.grain_checkpoint_hash_workers)
        self.selection = selection
        self._pretraining_loss = pretraining_loss
        self.assets = getattr(trainer.config, "hf_assets_path", None)
        self.vocab_override, saved, lora, *_ = g.agree(
            lambda: (
                read_override(self.assets),
                read_override(selection.source or selection.path),
                _lora_schedule(m, selection),
                self.root,
                selection.path,
                selection.receipt,
                selection.seed_seal,
                selection.folder,
                selection.hf,
                selection.model_only,
                selection.source,
                selection.writer,
                selection.approved_receipt,
                getattr(m, "load_only", False),
                self.final_hf_export,
                getattr(m, "last_save_model_only", False),
                getattr(m, "export_dtype", None),
            )
        )
        if selection.path and self.vocab_override != saved:
            raise ValueError("checkpoint and training vocabulary overrides differ")
        self.run = selection.info["run"] if selection.info else g.leader(lambda: trainer.output.identity.run_id)
        self.prefix = selection.path / "steps.jsonl" if selection.info else None
        self.ancestors = tuple((selection.info or {}).get("ancestors", ()))
        if selection.receipt and (selection.info or selection.path.name == "step-0"):
            self.ancestors += (selection.receipt,)
        self.schedule = dict(
            end=trainer.config.training.steps,
            calibration=phases.calibration.main_steps if phases else loader.cfg.calibration,
            scheduler=asdict(trainer.config.optim.lr_scheduler),
            recipe=_schedule_recipe(train),
        )
        self.schedule.update(execution_settings(train, mix_unit=getattr(loader, "mix_unit", None)))
        if model_config is not None and getattr(train, "tokenizer_path", None) and getattr(loader.cfg, "streams", None):
            binding = text_input_binding(model_config, loader.cfg.streams[0].tokenizer_name)
            if binding is not None:
                self.schedule["text_input"] = binding
        if getattr(train, "freeze_params", None):
            from titaninfra.config._grain import supports_grain_adamw_freeze

            if supports_grain_adamw_freeze(model_config, train):
                self.schedule["dense_freeze"] = list(train.freeze_params)
        if uses_grain_graph(train, execution):
            self.schedule.update(
                grain_graph_schedule(train, model_config, dp=loader.dp_size, target=loader.target, execution=execution)
            )
        if lora is not None:
            self.lora_binding = m.lora_binding
            self.schedule["lora"] = lora
        mtp = getattr(train, "mtp", None)
        if mtp is not None and mtp.detached:
            if "inkling2_mtp" not in m.states:
                raise ValueError("Mini training requires a checkpointed draft")
            self.schedule["inkling2_mtp"] = m.states["inkling2_mtp"].draft.identity
        offline = getattr(mtp, "draft_only", False)
        if offline:
            self.schedule["draft_target_sha256"] = getattr(trainer.engine, "draft_target_sha256", None)
        if selection.info and bool(_draft_target(selection.info["schedule"])) != offline:
            raise ValueError("Grain draft_only mode changed across resume")
        self.schedule.update(_expert_schedule(trainer, loader, model_config))
        if getattr(loader.cfg, "varlen", False):
            self.schedule["varlen_padding"] = "row_suffix"
        if getattr(model_config, "moe_aux_loss_coeff", None):
            self.schedule["moe_aux_loss_coeff"] = model_config.moe_aux_loss_coeff
        optimizer = train.optimizer
        if selection.info and selection.optimizer_digest is not None and optimizer.name != "DistMuon":
            raise ValueError("Grain DistMuon checkpoint requires its saved optimizer. Load weights only in a new run.")
        if optimizer.name == "DistMuon" and not offline:
            self.schedule.update(
                g.agree(
                    lambda: _dist_muon_schedule(trainer, loader, train, model_config=model_config, selection=selection)
                )
            )
        self.schedule.update(_layer_schedule(getattr(trainer.config, "model", None), train))

        def layouts():
            routes = {}
            if not offline and optimizer.name == "AdamW":
                routes = _adamw_hash_routes(getattr(trainer.engine, "model_parts", ()))
            return _parallel_config(trainer, loader), routes

        parallel, routes = g.agree(layouts)
        # Resolve wrapper normalization before collecting any expert bias names.
        self.schedule.update(routes)
        if parallel is not None:
            require(lora is None)
            self._pp = parallel["pp"]
            if self._pp > 1:
                ranks = g.collect(lambda: trainer.engine.parallelism_context.get_mesh("pp").get_local_rank())
                self._pp_rank = ranks[g.rank]
            stages = self._stages(lambda: _stage_names(trainer.engine.model_parts, self.schedule))
            self.schedule["model_parallel"] = dict(**parallel, stages=tuple(stages))
        if hasattr(trainer.engine, "model_parts"):

            def bias_schedule():
                return _bias_schedule(
                    trainer.engine.model_parts, train, self.schedule["end"], checkpoint_schedule=self.schedule
                )

            routing = _disjoint_maps(self._stages(bias_schedule))
            if routing:
                self.schedule["expert_bias"] = routing
        m.states["grain"] = self
        self.reader = m._load_checkpoint
        m._load_checkpoint = self.read
        m._save = self.save
        self.loaded = False

        def preflight():
            if offline:
                from titaninfra.speculative.binding import bind_draft_optimizer

                self._draft_receipt(0)
                # No draft-only job predates typed optimizer selection. Do
                # not adopt a historical concurrent AdamW recipe on this path.
                if (
                    optimizer.name not in ("AdamW", "DistMuon")
                    or bind_draft_optimizer(mtp, optimizer).recipe_sha256 != self.schedule["inkling2_mtp"]
                ):
                    raise ValueError("Grain draft_only requires the configured private optimizer")
                mesh = _source_mesh(trainer, loader)
                require(mesh is not None and loader.dp_size == g.size)
                if selection.info and selection.info.get("source_mesh") != mesh:
                    raise ValueError("Grain draft_only frozen target mesh changed across resume")
                if selection.info and _draft_target(selection.info["schedule"]) != _draft_target(self.schedule):
                    raise ValueError("Grain draft_only frozen target changed across resume")
            if self._pretraining_loss is not None:
                if (
                    type(self._pretraining_loss) is not PretrainingLoss
                    or self._pretraining_loss.step != 0
                    or phases is not None
                    or loader.cfg.validation
                    or loader.cfg.weighted
                    or not loader.cfg.streams
                    or any(s.data_type != "text" for s in loader.cfg.streams)
                ):
                    raise ValueError("Loss monitoring requires a fresh binding on unweighted pretraining text")
            if selection.info:
                if "interleaved_sources" in selection.info:
                    require(
                        phases is None and selection.info["interleaved_sources"] == _interleaved_sources(loader)
                        and selection.data["streams"] == [stream.identity for stream in loader.remote]
                        and selection.data.get("continuous_interleaved", []) == [
                            s.sid for s in loader.remote if s.continuous_interleaved
                        ]
                    )
                if selection.info["schedule"].get("inkling2_mtp") != self.schedule.get("inkling2_mtp"):
                    raise ValueError("Mini draft configuration changed across Grain resume")
                if not offline and optimizer.name == "MuonAdamW" and not optimizer.muon_gather_mode:
                    saved = selection.info.get("source_mesh")
                    current = _source_mesh(trainer, loader) if saved is not None else None
                    validate_shard_local_muon_resume(
                        saved_dp=selection.info["dp"],
                        dp=loader.dp_size,
                        saved_shard=saved["dp_shard"] if saved is not None else None,
                        shard=current["dp_shard"] if current is not None else None,
                    )
                require(
                    ("main" in selection.data) == (phases is not None)
                    and _plan_key(selection.data) == trainer.grain_key
                    and (selection.data["main"] if phases else selection.data)["steps"] == loader.main_steps
                    and selection.info["schedule"] == self.schedule
                )
            return self.schedule, self._pretraining_loss

        g.agree(preflight)
        contracts = self._stages(lambda: live(trainer, 0, self.schedule))
        self._local_contract = contracts[self._pp_rank]
        self.contract = self._merge_contracts(contracts)
        if parallel is not None:
            _check_model_parallel(
                self.schedule["model_parallel"], dp=loader.dp_size, world_size=g.size, layout=self.contract[0]
            )
        if selection.info and selection.info.get("idle_encoders"):
            available = self._stages(
                lambda: _inactive_owners(trainer.engine.model_parts, trainer.dataloader, self.schedule)
            )
            require(selection.info["idle_encoders"] <= set().union(*available))
        if selection.info:
            require(self.contract == selection.info["contract"] and selection.info["cuda"] == torch.cuda.is_available())
        self.boundaries = dict(selection.info["boundaries"]) if selection.info else {}
        if selection.info:
            self.boundaries[selection.receipt] = selection.info["step"]
        if selection.source and selection.info:
            self.prefix = selection.source / "steps.jsonl"
        self.seen = g.leader(lambda: reconcile(self))
        read_only = getattr(m, "load_only", False)
        if selection.source is not None:
            require(not read_only)
            g.leader(selection.migrate)
            if selection.info:
                self.prefix = selection.path / "steps.jsonl"
        # Sealed model-only inputs are verified once at the last barrier
        # before loading. No optimizer, cursor or run lineage is inherited.
        if selection.seed_seal is None:
            g.leader(lambda: selection.verify(selection.path))
        # A light header lookup alone must never authorize a takeover.
        if not read_only and selection.source is None:
            g.leader(lambda: selection.claim(self.root))
        committed = g.agree(self.check_folder)
        self._commit_parent = _CommitParent(committed, selection.receipt if selection.info else None)

    def _stages(self, local):
        return _pipeline_values(self.group, self._pp, self._pp_rank, local)

    @staticmethod
    def _merge_contracts(contracts):
        if len(contracts) == 1:
            return contracts[0]
        return tuple(_disjoint_maps(items) for items in zip(*contracts, strict=True))

    def _stage_phase(self, saved):
        if self._pp == 1 or not isinstance(saved["lr"], dict):
            return saved
        names = self._local_contract[1]
        return dict(
            metrics=saved["metrics"],
            lr={k: saved["lr"][k] for k in names},
            next_lr={k: saved["next_lr"][k] for k in names},
        )

    def _check_local_stages(self):
        if "model_parallel" in self.schedule:
            trainer = self.trainer
            loader = trainer.dataloader
            if isinstance(loader, GrainPhases):
                loader = loader.main
            saved = self.schedule["model_parallel"]
            require(_parallel_config(trainer, loader) == {k: v for k, v in saved.items() if k != "stages"})
            require(_stage_names(trainer.engine.model_parts, self.schedule) == saved["stages"][self._pp_rank])

    def check_folder(self):
        path = latest(self.root)
        require(path == (self.selection.path if self.selection.folder else None))
        return path

    @property
    def pretraining_loss(self) -> PretrainingLoss | None:
        return self._pretraining_loss

    def commit_pretraining_loss(self, candidate: PretrainingLoss) -> None:
        """Adopt the observation only after the corresponding update and Grain journal commit."""
        current = self._pretraining_loss
        require(
            current is not None
            and type(candidate) is PretrainingLoss
            and candidate.step == self.trainer.engine.num_completed_steps == self.trainer.dataloader.index
            and not self.trainer.grain_failed
            and candidate.follows(current)
        )
        self._pretraining_loss = candidate

    def _spike_source(self):
        """Leader only. Never install a side record inside a sealed checkpoint."""
        parent = self._commit_parent
        require(parent.path is not None and parent.receipt is not None and parent.path.parent == self.root)
        parent.check(self.root)
        require(verify(parent.path, full=True, hash_workers=self.selection.hash_workers) == parent.receipt)
        from titaninfra.config.data import grain_full_row_layout
        from titaninfra.planning.recovery import checkpoint_rollover

        data, info = header(parent.path)
        require(
            info["run"] == self.run
            and info["schedule"] == self.schedule
            and info["dp"] == self.group.size == info.get("world_size", info["dp"])
            and parent.path.name == f"step-{info['step']}"
            and "pretraining_loss" in info
            and info["step"] + 4 <= info["end"]
            and checkpoint_rollover(data) != "legacy"
            and grain_full_row_layout(
                self.trainer.dataloader.cfg.streams, data["mode"], data.get("budget_policy", "exact")
            )
            and _plan_key(data) == self.trainer.grain_key
        )
        history = PretrainingLoss.restore(info["pretraining_loss"], committed_step=info["step"])
        path = self.root / f".grain-spike-{parent.receipt}.json"
        return path, history, data["planner"]["target"]

    def publish_pending_spike(self, signal: LossSpike) -> str:
        """Pin an uncommitted response to the previous FULL, without saving dirty model state."""
        parent = self._commit_parent

        def prepare():
            current = self._pretraining_loss
            dl = self.trainer.dataloader
            require(
                current is not None
                and current.recent
                and type(signal) is LossSpike
                and current.step == self.trainer.engine.num_completed_steps == dl.index == signal.step - 1
                and dl.info is not None
                and dl.drawn == dl.info.gas
                and dl.info.step == current.step
                and dl.info.global_loss_tokens == signal.loss_tokens
                and not getattr(self.manager, "load_only", False)
            )
            # Rejection skips GrainLoader.commit. Validate before reserving the marker.
            if not dl.matches_prepared_draw():
                raise ValueError("stale Grain spike batch or ledger")
            return PendingSpike(self.run, parent.receipt, update_digest(dl.info), current.recent[-1], signal), current

        event, current = self.group.agree(prepare)

        def write():
            path, history, target = self._spike_source()
            event.validate(history, run=self.run, receipt=parent.receipt, target=target)
            require(current.follows(history))
            raw = _spike_bytes(event)
            with tempfile.TemporaryDirectory(dir=self.root, prefix=".grain-spike-") as tmp:
                staged = Path(tmp) / "pending"
                staged.write_bytes(raw)
                sync(staged)
                with _publication_lock(self.root):
                    check_writer(self.root, self.selection.writer)
                    parent.check(self.root)
                    if os.path.lexists(path):
                        raise FileExistsError(path)
                    staged.rename(path)
                    sync(self.root)
            return hashlib.sha256(raw).hexdigest()

        return self.group.leader(write)

    def read_pending_spike(self, expected_sha256: str) -> PendingSpike:
        """Explicit recovery only. The caller must pin the separately published event."""

        def restored():
            require(
                self.loaded
                and self.selection.info
                and self._pretraining_loss is not None
                and self.selection.receipt == self._commit_parent.receipt
                and self._pretraining_loss.step
                == self.trainer.engine.num_completed_steps
                == self.trainer.dataloader.index
                == self.selection.info["step"]
            )
            return self._pretraining_loss, expected_sha256

        current, pin = self.group.agree(restored)

        def read():
            path, history, target = self._spike_source()
            require(history == current)
            event = _read_spike(path, pin)
            event.validate(history, run=self.run, receipt=self.selection.receipt, target=target)
            self._commit_parent.check(self.root)
            return event

        return self.group.leader(read)

    def state_dict(self):
        return {"snapshot": self.snapshot}

    def load_state_dict(self, state_dict):
        self.snapshot = state_dict["snapshot"]

    def _draft_receipt(self, step):
        if "inkling2_mtp" not in self.schedule:
            return {}
        states = self.manager.states
        owner = states["inkling2_mtp"]
        target = _draft_target(self.schedule)
        if not target:
            owner.receipt(step)
            return {}
        engine = self.trainer.engine
        require(
            states.keys() == _DRAFT_STATES and owner is engine.mini_draft is engine.optim
            and owner.draft.draft_only is True and engine.draft_target_sha256 == target
        )
        receipt = owner.receipt(0)
        require(receipt["recipe_sha256"] == self.schedule["inkling2_mtp"])
        return _draft_clock(receipt["policy_version"], receipt["draft_version"], step)

    def _check_read(self, states, checkpoint_id, *, base, **kwargs):
        if base:
            binding = self.lora_binding
            require(binding is self.manager.lora_binding and binding.sha256 == self.schedule["lora"]["sha256"])
            binding.check_base_read(self.manager, states, checkpoint_id, resume=bool(self.selection.info), **kwargs)
            return set(states)
        require(Path(checkpoint_id).resolve() == self.selection.path and kwargs["from_hf"] == self.selection.hf)
        if self.selection.info:
            if _draft_target(self.schedule):
                self._draft_receipt(0)
                require(not kwargs["from_quantized"] and states.keys() == _DRAFT_STATES)
                require(all(obj is self.manager.states[key] for key, obj in states.items()))
            else:
                require({"model", "optimizer", "lr_scheduler", "train_state", "grain", "dataloader"} <= states.keys())
            if self.lora_binding is not None:
                require(not kwargs["from_quantized"] and states.keys() == self.manager.states.keys())
                require(all(obj is self.manager.states[key] for key, obj in states.items()))
                require(states["titaninfra_lora"] == {self.lora_binding.sha256: True})
            require(verify(self.selection.path) == self.selection.receipt)
        else:
            require(self.selection.model_only and set(states) == {"model"})
        return set(states)

    def read(self, states, checkpoint_id, **kwargs):
        base = self.lora_binding is not None and not self._base_loaded
        self.group.agree(lambda: self._check_read(states, checkpoint_id, base=base, **kwargs))
        # The manager times request resolution. Grain defers actual I/O until
        # ranks have agreed on the request, so measure this call separately.
        started = time.perf_counter()
        self.reader(states, checkpoint_id, **kwargs)
        if self.group.rank == 0:
            logging.getLogger(__name__).info(
                "Grain checkpoint read rank=0 seconds=%.6f path=%s", time.perf_counter() - started, checkpoint_id
            )
        if base:
            self.group.agree(self.lora_binding.verify)
            self._base_loaded = True
        self.loaded = not base or not self.selection.info

    def validate(self, result):
        t = self.trainer
        self.check_folder()
        require(self.loaded == result == (self.selection.path is not None))
        if "hash_routes" in self.schedule:
            sha = _hash_routes_digest(t.engine.model_parts, self.schedule)
            if self.selection.info:
                require(self.selection.info["hash_routes_sha256"] == sha)
            self._hash_routes_sha256 = sha
        elif self.loaded and _v4_hash_contract(self.schedule):
            _v4_hash_buffers(t.engine.model_parts, self.schedule, check_values=True)
        if self.lora_binding is not None:
            require(self._base_loaded)
            self.lora_binding.verify()
        if self.selection.info:
            info = self.selection.info
            self._check_local_stages()
            require(self.snapshot and pickle.loads(self.snapshot) == info)
            require(verify(self.selection.path) == self.selection.receipt)
            require(t.engine.num_completed_steps == info["step"])
            require(phase(t, self.schedule) == self._stage_phase(info["phase"]))
            require(_plans(t.dataloader.state_dict()) == self.selection.data)
            if isinstance(t.dataloader, GrainPhases):
                require(peek(t) == info["next"])
            local = self._local_contract if self._pp > 1 else self.contract
            require(live(t, info["step"], self.schedule) == local)
            require(self._idle_encoders() == info.get("idle_encoders", set()) & local[1].keys())
            for name, value in self._draft_receipt(info["step"]).items():
                require(info[name] == value)
            restore(info["streams"], self.group.rank)
            if self._pretraining_loss is not None:
                # A historical checkpoint has no CE observations. Warm up
                # from this exact step without backfilling an artificial loss.
                self._pretraining_loss = (
                    PretrainingLoss.restore(info["pretraining_loss"], committed_step=info["step"])
                    if "pretraining_loss" in info
                    else PretrainingLoss(step=info["step"], started_at=info["step"])
                )
        else:
            require(not t.engine.num_completed_steps)
        # The caller uses group.agree to compare replicas, including fresh initialization.
        if "hash_routes" in self.schedule:
            return self._hash_routes_sha256

    def preload(self):
        def check():
            path = self.check_folder()
            step = self.manager._find_load_step()
            require(step == (int(path.name[5:]) if path else -1))
            choice = self.selection
            if choice.path and not choice.hf:
                if not self.manager._is_resumable_checkpoint(str(choice.path)):
                    raise ValueError(f"checkpoint disappeared: {choice.path}")
                if choice.info:
                    require(verify(choice.path) == choice.receipt)
                    require(header(choice.path) == (choice.data, choice.info))
                elif choice.seed_seal is not None:
                    # Shared POSIX directory. Every rank checks the manifest,
                    # rank zero hashes all shards with the bounded reader pool.
                    # agree() propagates any failure before any tensor is read.
                    choice.verify_seed(choice.path, full=self.group.rank == 0)
                else:
                    choice.verify(choice.path)
            return step

        self.group.agree(check)

    def load(self, load, *args, **kwargs):
        self.preload()
        pending = []

        def resolve():
            # A sealed source writer stays at its own root. Let TorchTitan
            # resolve the existing step there without copying the writer or
            # redirecting future saves away from our admitted destination.
            external = self.lora_binding is not None and self.selection.info and not self.selection.folder
            if external:
                destination = self.manager.folder
                self.manager.folder = str(self.selection.path.parent)
            self.manager._load_checkpoint = lambda *a, **kw: pending.append((a, kw))
            try:
                result = load(*args, **kwargs)
                if self.lora_binding is None:
                    require(len(pending) == int(self.selection.path is not None))
                else:
                    require(not self.loaded and not self._base_loaded and result is True)
                    require(len(pending) == 1 + int(bool(self.selection.info)))
                    # Agree on both requests before overwriting any frozen weight.
                    for i, (arguments, options) in enumerate(pending):
                        self._check_read(*arguments, base=i == 0, **options)
                return result
            finally:
                self.manager._load_checkpoint = self.read
                if external:
                    self.manager.folder = destination

        result = self.group.agree(resolve)
        for arguments, options in pending:
            self.read(*arguments, **options)
        return result

    def prepare(self, curr_step):
        t = self.trainer
        m = self.manager
        require(not t.grain_failed and curr_step == t.dataloader.index == t.engine.num_completed_steps)
        self._check_local_stages()
        versions = self._draft_receipt(curr_step)
        keys = set(m.states["model"].state_dict())
        if self._pp > 1:
            require(keys == self._local_contract[0].keys())
        record = dict(
            **versions,
            step=curr_step,
            run=self.run,
            model=keys,
            params=set(self.contract[1]),
            phase=phase(t, self.schedule),
            plan=_plan_hash(t.dataloader.state_dict()),
            schedule=self.schedule,
            end=self.schedule["end"],
            calibration=self.schedule["calibration"],
            ancestors=self.ancestors,
            parent=self.ancestors[-1] if self.ancestors else None,
        )
        if "hash_routes" in self.schedule:
            require(_hash_routes_digest(t.engine.model_parts, self.schedule) == self._hash_routes_sha256)
            record["hash_routes_sha256"] = self._hash_routes_sha256
        if interleaved := _interleaved_sources(t.dataloader):
            record["interleaved_sources"] = interleaved
        if self._pretraining_loss is not None:
            require(self._pretraining_loss.step == curr_step)
            record["pretraining_loss"] = self._pretraining_loss.state_dict()
        return record

    def _idle_encoders(self):
        if _draft_target(self.schedule):
            return set()
        engine = self.trainer.engine
        model = engine.model_parts
        allowed = _inactive_owners(model, self.trainer.dataloader, self.schedule)
        if not allowed:
            return set()
        params = dict(_named_parameters(model, schedule=self.schedule))
        states = {p: v for sched in engine.optim.lr_schedulers.schedulers for p, v in sched.optimizer.state.items()}
        return {
            k
            for k in allowed
            if params[k].requires_grad and (params[k] not in states or float(states[params[k]]["step"]) == 0)
        }

    def save(self, curr_step, last_step=False):
        m = self.manager
        g = self.group
        # The trainer checks the terminal cursor before publishing live HF
        # weights. Even an interval boundary here must not also write a DCP.
        if getattr(m, "load_only", False) or (last_step and self.final_hf_export):
            return False
        if not g.agree(lambda: m._should_save(curr_step, last_step)):
            return False
        with grain_nsys.phase("save"):
            if last_step and getattr(m, "last_save_model_only", False):
                return self._export_model(curr_step)
            return self._save_committed_step(curr_step)

    def _export_model(self, step):
        """Publish the native DCP model view without advancing the training lineage."""
        from torchtitan.components.checkpointer.base import export_state_dict

        from titaninfra.engine.grain import check

        m, t, g = self.manager, self.trainer, self.group

        def terminal():
            require(not t.grain_failed and step > 0 and check(t, finish=True) == step)
            require(self.lora_binding is None and "inkling2_mtp" not in m.states)
            target = Path(m._create_last_step_id(step)).resolve()
            require(target == self.root / "exports" / f"step-{step}")
            return target

        target = g.agree(terminal)
        model = m._full_model()
        states = export_state_dict(model.state_dict(), dtype=m.export_dtype, model_parts=model.model)

        def write(tmp):
            _save_dcp(states, tmp)

            def seal():
                _check_seed(tmp)
                history = (self.prefix.read_bytes() if self.prefix else b"") + Path(t.events.name).read_bytes()
                (tmp / "steps.jsonl").write_bytes(history)
                copy_override(self.assets, tmp, self.vocab_override)
                _write_ready(tmp, hash_workers=self.selection.hash_workers)
                return verify(tmp)

            return g.leader(seal)

        publish(target, write, g, parent=self._commit_parent, writer=self.selection.writer, training_root=self.root)
        return True

    def _save_committed_step(self, curr_step):
        m, t, g = self.manager, self.trainer, self.group
        loader = t.dataloader.main if isinstance(t.dataloader, GrainPhases) else t.dataloader

        def physical_mesh():
            mesh = _source_mesh(t, loader)
            if mesh is not None:
                _validate_source_mesh(
                    {"source_mesh": mesh, "dp": loader.dp_size, "world_size": g.size, "schedule": self.schedule}
                )
            return mesh

        source_mesh = g.agree(physical_mesh)
        records = self._stages(lambda: self.prepare(curr_step))
        info = _merge_prepared(records) if self._pp > 1 else records[0]
        info.update(boundaries=self.boundaries.copy(), auto=loader.auto)
        if self.selection.writer is not None:
            info["writer"] = asdict(self.selection.writer)
        contracts = self._stages(lambda: live(t, curr_step, self.schedule))
        require(self._merge_contracts(contracts) == self.contract)
        history = g.leader(
            lambda: (self.prefix.read_bytes() if self.prefix else b"") + Path(t.events.name).read_bytes()
        )
        info.update(
            contract=self.contract,
            dp=loader.dp_size,
            cuda=torch.cuda.is_available(),
            streams=dict(enumerate(g.collect(capture))),
            lr=info["phase"]["lr"],
            history=hashlib.sha256(history).hexdigest(),
            next=peek(t),
        )
        if loader.balanced_records:
            info["record_layout"] = "pairs-v1"
        if source_mesh is not None:
            info["source_mesh"] = source_mesh
        if g.size != info["dp"]:
            info["world_size"] = g.size
        frozen = {owner for owner, _, _ in self.contract[0].values() if owner is not None} - set(self.contract[1])
        if frozen:
            info["frozen"] = frozen
        by_stage = self._stages(self._idle_encoders)
        idle = set().union(*by_stage)
        if idle:
            info["idle_encoders"] = idle
        self.snapshot = g.leader(lambda: pickle.dumps(info))
        states = {}
        g.agree(lambda: states.update(m._flattened_model_states_sd()))

        # DCP restores into a fully materialized optimizer. Supply pristine slots
        # only in the checkpoint view, without stepping or mutating the optimizer.
        local_idle = by_stage[self._pp_rank]
        if local_idle and isinstance(states["optimizer"], Mapping):
            flat = dict(states["optimizer"])
            states["optimizer"] = flat
            for name in sorted(local_idle):
                prefix = f"state.{name}."
                if prefix + "step" not in flat:
                    kind = self.contract[1][name][0]
                    flat[prefix + "step"] = 0 if kind == "Muon" else torch.tensor(0.0)
                    dtype = states[name].dtype
                    for moment in _moments(kind):
                        flat[prefix + moment] = torch.zeros_like(
                            states[name], dtype=dtype if kind == "Muon" else _moment_dtype(dtype, self.schedule)
                        )

        def write(tmp):
            started = time.perf_counter()
            with grain_nsys.phase("dcp_write"):
                _save_dcp(states, tmp)

            def seal():
                logging.getLogger(__name__).info(
                    "Grain checkpoint write rank=0 seconds=%.6f path=%s", time.perf_counter() - started, tmp
                )
                (tmp / "steps.jsonl").write_bytes(history)
                copy_override(self.assets, tmp, self.vocab_override)
                require(header(tmp)[1] == info)
                with grain_nsys.phase("dcp_seal"):
                    _write_ready(tmp, hash_workers=self.selection.hash_workers)

                return verify(tmp)

            return g.leader(seal)

        target = self.root / f"step-{curr_step}"
        receipt = publish(target, write, g, parent=self._commit_parent, writer=self.selection.writer)
        self._commit_parent = _CommitParent(target, receipt)
        self.boundaries[receipt] = curr_step
        self.ancestors += (receipt,)
        return True
