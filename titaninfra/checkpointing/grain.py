"""Synchronous, shared POSIX DCP transactions for dense world-DP Grain."""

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

from titaninfra.config._dist_muon import mini_dist_muon_layout, validate_shard_local_muon_resume
from titaninfra.config._dist_muon import muon_recipe as _muon_recipe
from titaninfra.config._grain_schedule import execution_settings, layer_rates
from titaninfra.config._grain_schedule import schedule_recipe as _schedule_recipe
from titaninfra.data.grain_packing import digest
from titaninfra.profiling import grain_nsys
from titaninfra.recipes.action.assets import MANIFEST, copy_override, read_override
from titaninfra.utils.checkpoint_hash import _fingerprint, read_checkpoint_hash

from ._generation import WriterGeneration, admit_writer, check_writer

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


def publish(target, write, group=None, *, parent: _CommitParent | None = None, writer: WriterGeneration | None = None):
    """Stage outside the lock. Recheck the parent before committing via the DCP metadata name."""
    root = target.parent

    def staged():
        root.mkdir(parents=True, exist_ok=True)
        # A previous failed mkdir/fsync pair can leave any ancestor visible.
        for ancestor in reversed(root.resolve().parents):
            sync(ancestor)
        expected = parent if parent is not None else _CommitParent(latest(root))
        return Path(tempfile.mkdtemp(prefix=".grain-", dir=root)), expected

    def finish():
        (tmp / ".metadata").rename(tmp / ".pending")
        for file in tmp.iterdir():
            sync(file)
        sync(tmp)
        with _publication_lock(root):
            check_writer(root, writer)
            expected.check(root)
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


def _mini_dist_muon_layout(mesh):
    require(isinstance(mesh, dict) and mesh.keys() == {"dp_replicate", "dp_shard", "ep"})
    layout = mini_dist_muon_layout(**mesh)
    require(layout is not None)
    return layout


def _validate_source_mesh(info):
    """Validate an optional source-mesh hint without constraining legacy seals."""
    schedule = info.get("schedule", {})
    require(isinstance(schedule, dict))
    mini = schedule.get("mini_dist_muon")
    if "mini_dist_muon" in schedule:
        require(isinstance(mini, dict))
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
    if mini is not None:
        require(mini.get("layout") == _mini_dist_muon_layout(mesh))
    return mesh


def _bias_buffers(model):
    for path, module in model.named_modules():
        bias = module._buffers.get("expert_bias_E")
        if bias is not None and "expert_bias_E" not in module._non_persistent_buffers_set:
            yield f"{path}.expert_bias_E", module, bias


def _bias_schedule(model, train, end):
    from titaninfra.models.moe_balance import resolve_gamma_at

    schedule = train.moe_bias_schedule
    calibration = getattr(schedule, "calibration_steps", 0)
    freeze = getattr(schedule, "freeze_after", None)
    result = {}
    for key, module, _ in _bias_buffers(model):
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


def _mini_dist_muon_recipe(train, mesh):
    optimizer = train.optimizer
    recipe = {
        "layout": _mini_dist_muon_layout(mesh),
        "compile_ns": optimizer.dist_muon_compile_ns,
        "muon": _muon_recipe(train),
    }
    # Keep v1 Grain headers unchanged for the original quintic implementation.
    backend = optimizer.dist_muon_ns_backend
    if backend not in (None, "titaninfra"):
        require(
            backend == "torchtitan" and optimizer.dist_muon_compile_ns is False and optimizer.muon_ns_dtype == "bf16"
        )
        recipe["ns_backend"] = backend
    return recipe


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


def _text_encoders(model, loader):
    if getattr(loader, "mm", True):
        return set()
    prefixes = tuple(f"{name}." for name in getattr(model, "multimodal_encoder_fqns", ()))
    return {name for name, _ in model.named_parameters() if name.startswith(prefixes)}


_FLEX_MUON = "Inkling2DistMuon"
_MUON_TYPES = ("Muon", _FLEX_MUON)


def _optimizer_kind(optimizer):
    """Keep the private foreach scheduler on Mini's existing momentum-only wire format."""
    cls = type(optimizer)
    if cls.__qualname__ == "_ForeachInkling2DistMuon":
        from titaninfra.optimizers.inkling2_dist_muon import _ForeachInkling2DistMuon

        if cls is _ForeachInkling2DistMuon:
            return _FLEX_MUON
    return cls.__qualname__


def _moments(kind):
    return ("momentum_buffer",) if kind in _MUON_TYPES else ("exp_avg", "exp_avg_sq")


def _validate_flex_state(state, param, schedule):
    # FlexShard stores no Adam-style per-parameter step. The training cursor
    # and each scheduler epoch are independently checked on save and resume.
    require(schedule is not None and "mini_dist_muon" in schedule)
    require(set(state) == {"momentum_buffer"})
    momentum = state["momentum_buffer"]
    require(torch.is_tensor(momentum) and momentum.shape == param.shape and momentum.dtype == param.dtype)


_ROUTER_GATE = re.compile(r"layers\.\d+\.feed_forward\.router\.gate\.weight")


def _check_frozen(names, frozen, inactive, schedule):
    """Check exact physical gates and model-declared vision groups against the sealed schedule."""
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
    if vision is not None and getattr(train, "freeze_params", None):
        require(tuple(train.freeze_params) == vision.roots)
        additions["frozen_vision"] = asdict(vision)
    return additions


def contract(model, optimizers, step, schedule=None, inactive=()):
    names = {p: n for n, p in model.named_parameters()}
    layout = {n: (names[p], tuple(p.shape), p.dtype) for n, p in model.named_parameters(remove_duplicate=False)}
    for key, _, bias in _bias_buffers(model):
        layout[key] = (None, tuple(bias.shape), bias.dtype)
    groups = {}
    for opt in optimizers:
        kind = _optimizer_kind(opt)
        members = set()
        for group in opt.param_groups:
            settings = {k: v for k, v in group.items() if k not in ("params", "lr", "param_names")}
            for p in group["params"]:
                require(p in names and names[p] not in groups)
                groups[names[p]] = (kind, settings)
                members.add(p)
                moment_dtype = p.dtype if kind in _MUON_TYPES else _moment_dtype(p.dtype, schedule)
                if step:
                    state = opt.state.get(p, {})
                    if kind == _FLEX_MUON:
                        require(names[p] not in inactive)
                        _validate_flex_state(state, p, schedule)
                        continue
                    idle = names[p] in inactive and p.grad is None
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
    frozen = {name for param, name in names.items() if not param.requires_grad}
    _check_frozen(names.values(), frozen, inactive, schedule)
    if frozen:
        require(groups)
        for name, param in model.named_parameters(remove_duplicate=False):
            require((name in frozen) == (not param.requires_grad))
            require(param.requires_grad or param.grad is None)
    require(set(groups) == set(names.values()) - frozen)
    return layout, groups


def live(t, step, schedule=None):
    model = t.engine.model_parts[0]
    return contract(
        model,
        [s.optimizer for s in t.engine.optim.lr_schedulers.schedulers],
        step,
        schedule,
        _text_encoders(model, t.dataloader),
    )


def remember(seen, step, value):
    if seen.setdefault(step, value) != value:
        raise ValueError(f"conflicting Grain replay at step {step}")


def logical(e):
    require(e["step_id"] == e["step"] and digest(e["row_hashes"]) == e["realized_digest"])
    require(all(re.fullmatch("[a-f0-9]{64}", h) for h in [e["plan_digest"], *e["row_hashes"]]))
    counts = list(map(sum, zip(*e["per_stream"].values(), strict=True)))
    require(counts == [e["global_input_tokens"], e["global_loss_tokens"], e["global_trajectories"]])
    return digest(
        [
            e[k]
            for k in (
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
        ]
    )


def boundary(e, boundaries):
    start = e["start"]
    require(type(start) is int and 0 <= start <= e["step_id"])
    require((start == 0 and e["parent"] is None) or (start > 0 and boundaries.get(e["parent"]) == start))
    return start, e["parent"], e["attempt"]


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
                current = (*boundary(e, boundaries), len(e["rank_inputs"]))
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
    return digest([u.step, u.plan_digest, u.row_hashes, u.per_stream])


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


def _check_coordinates(event, first, size, sources, last, previous):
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
            if messages:
                require(start == 0)
            else:
                spans = event["spans"][sid]
                require(totals[2] < len(spans) and spans[totals[2]] == [start, stop])
            length += stop - start
            totals[2] += 1
        require(2 <= length <= size + 1)
        totals[0] += 1
        totals[1] += length - 1
    for sid, (n, tokens, parts) in counts.items():
        inputs, _, messages = event["per_stream"][sid]
        require(n == event["row_counts"][sid] and tokens == inputs)
        require(parts == (messages or len(event["spans"][sid])))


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
        indices = []
        for name, loader in (("calibration", self.calibration), ("main", self.main)):
            data = json.loads(states[name]["data_plan"])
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
    if "data_plan" in state:
        return json.loads(state["data_plan"])
    return {name: json.loads(state[name]["data_plan"]) for name in ("calibration", "main")}


def _plan_key(data):
    if "planner" in data:
        return data["planner"]["key"]
    return digest([data[name]["planner"]["key"] for name in ("calibration", "main")])


def _plan_hash(state):
    if "data_plan" in state:
        return hashlib.sha256(state["data_plan"]).hexdigest()
    return {name: _plan_hash(state[name]) for name in ("calibration", "main")}


def header(path):
    from .execution import check_execution

    keys = extents(path)
    # Grain supports only the historical choices (including Qwen2.5 Flex).
    # Reject changed execution before reconciling or migrating a FULL source.
    check_execution(keys, "")
    # TorchTitan flattens model keys into the root alongside named checkpoint states.
    non_model = ("optimizer.", "lr_scheduler.", "train_state.", "grain.", "dataloader.")
    model = {key for key in keys if not key.startswith(non_model)}
    require(model)
    buffers = {k for k in model if k.endswith(".expert_bias_E") and f"optimizer.state.{k}.step" not in keys}
    # Discover momentum-only parameters before reading the Grain header.
    # After loading, require the recorded optimizer kind to agree exactly.
    stepped = {k for k in model - buffers if f"optimizer.state.{k}.step" in keys}
    momentum_only = {k for k in model - buffers - stepped if f"optimizer.state.{k}.momentum_buffer" in keys}
    params = stepped | momentum_only
    opt = {}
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
        lr_scheduler=dict(last_epoch=0),
        optimizer=opt,
        grain=dict(snapshot=b""),
    )
    try:
        dcp.load(x, checkpoint_id=path, no_dist=True)
    except dcp.CheckpointException as exc:
        raise ValueError(f"local Grain header {path}: {exc.args[0]}: {exc}") from exc
    step = x["train_state"]["step"]
    data = _plans(x["dataloader"])
    info = pickle.loads(x["grain"]["snapshot"])
    if "writer" in info:
        WriterGeneration.from_header(info["writer"])
    require(step == x["lr_scheduler"]["last_epoch"] == info["step"] > 0)
    require(
        info["plan"] == _plan_hash(x["dataloader"])
        and info["streams"]
        and info["model"] == model
        and info["params"] == params
    )
    main = data["main"] if phased else data
    require(main["steps"] + info["calibration"] == info["end"] >= step)
    idle = info.get("idle_encoders", set())
    require(isinstance(idle, set) and idle < params)
    dp = info["dp"]
    world_size = info.get("world_size", dp)
    require(type(dp) is int and dp > 0 and type(world_size) is int and world_size % dp == 0)
    _validate_source_mesh(info)
    validate_rng(info["streams"], world_size, info["cuda"])
    layout, groups = info["contract"]
    frozen = info.get("frozen", set())
    require(isinstance(frozen, set) and frozen.isdisjoint(params))
    owners = {layout[k][0] for k in model - buffers}
    _check_frozen(owners, frozen, owners, info.get("schedule"))
    require(
        set(layout) == model and set(groups) == params and params | frozen == {layout[k][0] for k in model - buffers}
    )
    for key in model - buffers:
        owner = layout[key][0]
        require(layout[owner] == layout[key] and owner in (params | frozen))
    require(buffers == {k for k, entry in layout.items() if entry[0] is None})
    require(set(info.get("schedule", {}).get("expert_bias", {})) == buffers)
    rates = info["lr"]
    require(momentum_only == {name for name, (kind, _) in groups.items() if kind == _FLEX_MUON})
    require(bool(momentum_only) == ("mini_dist_muon" in info.get("schedule", {})))
    require(not (momentum_only & idle))
    per_parameter = any(kind in _MUON_TYPES for kind, _ in groups.values()) or _group_rates(info.get("schedule"))
    if per_parameter:
        require(isinstance(rates, dict) and rates.keys() == params and rates == info["phase"]["lr"])
        require(info["phase"]["next_lr"].keys() == params)
    expected = set()
    for k, (_, shape, dtype) in layout.items():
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
    require(re.fullmatch("[a-f0-9]{64}", info["next"]))
    require(checksum(path / "steps.jsonl") == info["history"])
    events = (path / "steps.jsonl").read_text().splitlines()
    require(len(events) == step)
    boundaries = info["boundaries"]
    require(set(boundaries) <= set(info["ancestors"]) and all(0 < n < step for n in boundaries.values()))
    if phased:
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
    return data, info


def _history(data, info, events, calibration, auto, base, attempt=None):
    p = data["planner"]
    for obj in (data, p):
        require(obj["checksum"] == digest({k: v for k, v in obj.items() if k != "checksum"}))
    require(data["version"] == 3 and p["cursor"]["step"] == len(events))
    policy = data.get("budget_policy", "exact")
    require(policy in ("exact", "cumulative"))
    cumulative = policy == "cumulative"
    size, target = data["size"], p["target"]
    finite = cumulative and auto
    require(("finite_budget" in data) == finite)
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
    if finite:
        from titaninfra.planning.inputs import finite_steps

        budget = data["finite_budget"]
        require(isinstance(budget, list) and len(budget) == 2 and all(type(x) is int for x in budget))
        total, longest = budget
        require(0 < longest <= min(size, total) and finite_steps(total, longest, target) == data["steps"])
        observed = 0
    ledger = {k: [0, 0, 0] for k in p["trained"]}
    totals = [0, 0, 0]
    rows = 0
    previous = {}
    sources, last = {}, {}
    calibrated = {k: [0, 0, 0] for k in ledger}
    boundaries = info["boundaries"]
    for i, line in enumerate(events):
        e = json.loads(line)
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
        current = (*boundary(e, boundaries), len(e["rank_inputs"]))
        if current != attempt:
            require(current[0] == base + i)
            attempt = current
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
        _check_coordinates(e, rows, size, sources, last, previous)
        if finite:
            require("coordinates" in e)
            for _, parts in e["coordinates"]["rows"]:
                observed = max(observed, sum(part[4] for part in parts) - 1)
            require(observed <= longest)
            require(all(type(x) is int for x in inputs + losses))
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
            if cumulative:
                require(e["row_counts"][k] <= z <= n and (finite or not o["pending"]) and not o["partial_tokens"])
                if finite:
                    require(not o["dropped"] and completed == z and all(type(x) is int for x in (n, labels, z)))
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
            error = totals[0] * steps - (i + 1) * total
            require(-longest * steps <= 2 * error < longest * steps)
            if i + 1 == steps:
                require(totals[0] == total and observed == longest)
            else:
                require(totals[0] < total and any(e["pending"].values()))
        elif cumulative:
            require(-size <= 2 * (totals[0] - (i + 1) * target) < size)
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
    for k, o in previous.items():
        require(o["calibration"] == p["prefix"][k] and o["trained"] == p["started"][k] - bool(o["partial_tokens"]))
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


def _hash_checkpoint_files(path, names, hash_workers, *, operation):
    def hash_file(name):
        return read_checkpoint_hash(path / name)[1]

    files = {name: hash_file(name) for name in names if not name.endswith(".distcp")}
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


def _write_ready(path, *, hash_workers):
    _validate_hash_workers(hash_workers)
    names = tuple(file.name for file in path.iterdir())
    stamps = _file_stamps(path, names)
    receipt = _hash_checkpoint_files(path, names, hash_workers, operation="seal")
    if {file.name for file in path.iterdir()} != set(names) or _file_stamps(path, names) != stamps:
        raise ValueError(f"Grain checkpoint {path} changed while sealing READY")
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
    require({name for name in receipt if name.endswith(".distcp")} == shard_names)
    if full:
        stamps.update(_file_stamps(path, receipt))
    # Check small files before starting shard readers. Full verification
    # retains the same digest and inventory as the lightweight receipt check.
    for name, sha in receipt.items():
        if not name.endswith(".distcp"):
            require(checksum(path / name) == sha)
    required = {".metadata", "steps.jsonl", *shard_names}
    if plan := read_override(path):
        required.update((MANIFEST, *plan["files"]))
    require(set(receipt) == required)
    if full:
        shards = tuple(name for name in receipt if name in shard_names)
        actual = _hash_checkpoint_files(path, shards, hash_workers, operation="verify")
        require(all(actual[name] == receipt[name] for name in shards))
        if {file.name for file in path.glob("*.distcp")} != shard_names or _file_stamps(path, stamps) != stamps:
            raise ValueError(f"Grain checkpoint {path} changed while verifying READY")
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


def seed_receipt(path):
    require(extents(path))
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

    def setup(self, setup):
        initial = str(self.path) if self.path and not self.folder else None
        return replace(setup, initial_load_path=initial, initial_load_in_hf=self.hf)


def candidate(path, train):
    if path.name == "step-0":
        return Selection(path, seed_receipt(path), model_only=True)
    seal = verify(path)
    data, info = header(path)
    ancestors = info.get("ancestors", ())
    require(len(set(ancestors)) == len(ancestors) <= info["step"] and seal not in ancestors)
    require(info.get("parent") == (ancestors[-1] if ancestors else None))
    require(
        path.name == f"step-{info['step']}"
        and (data["main"] if "main" in data else data)["size"] == train.seq_len
        and info["calibration"] == getattr(train.moe_bias_schedule, "calibration_steps", 0)
    )
    return Selection(path, seal, data, info, hash_workers=train.grain_checkpoint_hash_workers)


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
            require(extents(path))
            return Selection(path, receipt, model_only=True, hash_workers=workers, seed_seal=seal)
        return Selection(path, seed_receipt(path), model_only=True)
    return candidate(path, train)


def _group_rates(schedule):
    return bool(schedule and (schedule.get("layer_lr_overrides") or schedule.get("vision_training")))


def phase(trainer, schedule=None):
    engine = trainer.engine
    step = engine.num_completed_steps
    schedulers = engine.optim.lr_schedulers
    model = engine.model_parts[0]
    names = {p: n for n, p in model.named_parameters()}
    rates, following = {}, {}
    for s in schedulers.schedulers:
        require(s.last_epoch == step)
        for group, base, fn, host in zip(s.optimizer.param_groups, s.base_lrs, s.lr_lambdas, s.host_lrs, strict=True):
            require(float(group["lr"]) == host == base * fn(step))
            next_rate = base * fn(step + 1)
            for param in group["params"]:
                rates[names[param]] = host
                following[names[param]] = next_rate
        if step:
            if _optimizer_kind(s.optimizer) == _FLEX_MUON:
                require(set(s.optimizer.state) == {p for g in s.optimizer.param_groups for p in g["params"]})
                for param, state in s.optimizer.state.items():
                    _validate_flex_state(state, param, schedule)
                continue
            encoders = _text_encoders(model, trainer.dataloader)
            optional = {p for name, p in model.named_parameters() if name in encoders}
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


class Transaction:
    snapshot = b""

    def __init__(self, trainer, selection, train):
        self.trainer = trainer
        self.manager = m = trainer.engine.checkpointer
        phases = trainer.dataloader if isinstance(trainer.dataloader, GrainPhases) else None
        loader = phases.main if phases else trainer.dataloader
        self.group = g = loader.group
        self.root = Path(m.folder).resolve()
        selection = replace(selection, hash_workers=train.grain_checkpoint_hash_workers)
        self.selection = selection
        self.assets = getattr(trainer.config, "hf_assets_path", None)
        self.vocab_override, saved, *_ = g.agree(
            lambda: (
                read_override(self.assets),
                read_override(selection.source or selection.path),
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
        self.schedule.update(execution_settings(train))
        if (
            getattr(getattr(loader, "cfg", None), "moe", False)
            and (ep := trainer.config.parallelism.expert_parallel_degree) > 1
        ):
            self.schedule["expert_parallel_degree"] = ep
        optimizer = train.optimizer
        if optimizer.name == "DistMuon" and optimizer.dist_muon_compile_ns is not None:
            self.schedule["mini_dist_muon"] = _mini_dist_muon_recipe(train, _source_mesh(trainer, loader))
        self.schedule.update(_layer_schedule(getattr(trainer.config, "model", None), train))
        if hasattr(trainer.engine, "model_parts"):
            routing = _bias_schedule(trainer.engine.model_parts[0], train, self.schedule["end"])
            if routing:
                self.schedule["expert_bias"] = routing
        m.states["grain"] = self
        self.reader = m._load_checkpoint
        m._load_checkpoint = self.read
        m._save = self.save
        self.loaded = False

        def preflight():
            if selection.info:
                if optimizer.name == "MuonAdamW" and not optimizer.muon_gather_mode:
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
            return self.schedule

        g.agree(preflight)
        self.contract = g.agree(lambda: live(trainer, 0, self.schedule))
        if selection.info and selection.info.get("idle_encoders"):
            require(
                selection.info["idle_encoders"] <= _text_encoders(trainer.engine.model_parts[0], trainer.dataloader)
            )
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

    def check_folder(self):
        path = latest(self.root)
        require(path == (self.selection.path if self.selection.folder else None))
        return path

    def state_dict(self):
        return {"snapshot": self.snapshot}

    def load_state_dict(self, state_dict):
        self.snapshot = state_dict["snapshot"]

    def read(self, states, checkpoint_id, **kwargs):
        def check():
            require(Path(checkpoint_id).resolve() == self.selection.path and kwargs["from_hf"] == self.selection.hf)
            if self.selection.info:
                require({"model", "optimizer", "lr_scheduler", "train_state", "grain", "dataloader"} <= states.keys())
            else:
                require(self.selection.model_only and set(states) == {"model"})
            if self.selection.info:
                require(verify(self.selection.path) == self.selection.receipt)
            return set(states)

        self.group.agree(check)
        # The manager times request resolution. Grain defers actual I/O until
        # ranks have agreed on the request, so measure this call separately.
        started = time.perf_counter()
        self.reader(states, checkpoint_id, **kwargs)
        if self.group.rank == 0:
            logging.getLogger(__name__).info(
                "Grain checkpoint read rank=0 seconds=%.6f path=%s", time.perf_counter() - started, checkpoint_id
            )
        self.loaded = True

    def validate(self, result):
        t = self.trainer
        self.check_folder()
        require(self.loaded == result == (self.selection.path is not None))
        if self.selection.info:
            info = self.selection.info
            require(self.snapshot and pickle.loads(self.snapshot) == info)
            require(verify(self.selection.path) == self.selection.receipt)
            require(t.engine.num_completed_steps == info["step"] and phase(t, self.schedule) == info["phase"])
            require(_plans(t.dataloader.state_dict()) == self.selection.data)
            if isinstance(t.dataloader, GrainPhases):
                require(peek(t) == info["next"])
            require(live(t, info["step"], self.schedule) == self.contract)
            require(self._idle_encoders() == info.get("idle_encoders", set()))
            restore(info["streams"], self.group.rank)
        else:
            require(not t.engine.num_completed_steps)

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
            self.manager._load_checkpoint = lambda *a, **kw: pending.append((a, kw))
            try:
                result = load(*args, **kwargs)
                require(len(pending) == int(self.selection.path is not None))
                return result
            finally:
                self.manager._load_checkpoint = self.read

        result = self.group.agree(resolve)
        if pending:
            args, kwargs = pending[0]
            self.read(*args, **kwargs)
        return result

    def prepare(self, curr_step):
        t = self.trainer
        m = self.manager
        require(not t.grain_failed and curr_step == t.dataloader.index == t.engine.num_completed_steps)
        return dict(
            step=curr_step,
            run=self.run,
            model=set(m.states["model"].state_dict()),
            params=set(self.contract[1]),
            phase=phase(t, self.schedule),
            plan=_plan_hash(t.dataloader.state_dict()),
            schedule=self.schedule,
            end=self.schedule["end"],
            calibration=self.schedule["calibration"],
            ancestors=self.ancestors,
            parent=self.ancestors[-1] if self.ancestors else None,
        )

    def _idle_encoders(self):
        engine = self.trainer.engine
        model = engine.model_parts[0]
        allowed = _text_encoders(model, self.trainer.dataloader)
        if not allowed:
            return set()
        params = dict(model.named_parameters())
        states = {p: v for sched in engine.optim.lr_schedulers.schedulers for p, v in sched.optimizer.state.items()}
        return {
            k
            for k in allowed
            if params[k].requires_grad and (params[k] not in states or float(states[params[k]]["step"]) == 0)
        }

    def save(self, curr_step, last_step=False):
        m = self.manager
        g = self.group
        if getattr(m, "load_only", False) or not g.agree(lambda: m._should_save(curr_step, last_step)):
            return False
        with grain_nsys.phase("save"):
            return self._save_committed_step(curr_step)

    def _save_committed_step(self, curr_step):
        m, t, g = self.manager, self.trainer, self.group
        loader = t.dataloader.main if isinstance(t.dataloader, GrainPhases) else t.dataloader

        def physical_mesh():
            mesh = _source_mesh(t, loader)
            if mesh is not None:
                _validate_source_mesh({"source_mesh": mesh, "dp": loader.dp_size, "schedule": self.schedule})
            return mesh

        source_mesh = g.agree(physical_mesh)
        info = g.agree(lambda: self.prepare(curr_step))
        info.update(boundaries=self.boundaries.copy(), auto=loader.auto)
        if self.selection.writer is not None:
            info["writer"] = asdict(self.selection.writer)
        require(g.agree(lambda: live(t, curr_step, self.schedule)) == self.contract)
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
        if source_mesh is not None:
            info["source_mesh"] = source_mesh
        if g.size != info["dp"]:
            info["world_size"] = g.size
        frozen = {owner for owner, _, _ in self.contract[0].values() if owner is not None} - set(self.contract[1])
        if frozen:
            info["frozen"] = frozen
        idle = g.agree(self._idle_encoders)
        if idle:
            info["idle_encoders"] = idle
        self.snapshot = g.leader(lambda: pickle.dumps(info))
        states = {}
        g.agree(lambda: states.update(m._flattened_model_states_sd()))

        # DCP restores into a fully materialized optimizer. Supply pristine slots
        # only in the checkpoint view, without stepping or mutating the optimizer.
        if idle and isinstance(states["optimizer"], Mapping):
            flat = dict(states["optimizer"])
            states["optimizer"] = flat
            for name in sorted(idle):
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
                dcp.save(states, checkpoint_id=tmp)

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
