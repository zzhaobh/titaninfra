"""Synchronous, shared POSIX DCP transactions for dense world-DP Grain."""

import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp

from titaninfra.data.grain_packing import digest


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


def publish(target, write, group=None):
    """Single writer: the DCP metadata name is the commit point."""
    root = target.parent

    def staged():
        root.mkdir(parents=True, exist_ok=True)
        # A previous failed mkdir/fsync pair can leave any ancestor visible.
        for parent in reversed(root.resolve().parents):
            sync(parent)
        return Path(tempfile.mkdtemp(prefix=".grain-", dir=root))

    def finish():
        (tmp / ".metadata").rename(tmp / ".pending")
        for file in tmp.iterdir():
            sync(file)
        sync(tmp)
        if target.exists():
            if (target / ".metadata").exists():
                raise FileExistsError(target)
            target.rename(root / (tmp.name + "-interrupted"))
        tmp.rename(target)
        sync(root)
        try:
            (target / ".pending").rename(target / ".metadata")
            sync(target)
        except BaseException:
            (target / ".metadata").unlink(missing_ok=True)
            sync(target)
            raise

    leader = group.leader if group else lambda fn: fn()
    tmp = leader(staged)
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


_RECIPE_FIELDS = (
    "lr",
    "lr_decay_type",
    "min_lr_ratio",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "max_grad_norm",
    "optimizer_state_dtype",
)


def _moment_dtype(dtype, schedule):
    if schedule is None:
        return dtype
    recipe = schedule["recipe"]
    require(len(recipe) >= len(_RECIPE_FIELDS))
    precision = recipe[_RECIPE_FIELDS.index("optimizer_state_dtype")]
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


def _moments(kind):
    return ("momentum_buffer",) if kind == "Muon" else ("exp_avg", "exp_avg_sq")


def contract(model, optimizers, step, schedule=None, inactive=()):
    names = {p: n for n, p in model.named_parameters()}
    layout = {n: (names[p], tuple(p.shape), p.dtype) for n, p in model.named_parameters(remove_duplicate=False)}
    for key, _, bias in _bias_buffers(model):
        layout[key] = (None, tuple(bias.shape), bias.dtype)
    groups = {}
    for opt in optimizers:
        members = set()
        for group in opt.param_groups:
            settings = {k: v for k, v in group.items() if k not in ("params", "lr", "param_names")}
            for p in group["params"]:
                require(p in names and names[p] not in groups)
                kind = type(opt).__qualname__
                groups[names[p]] = (kind, settings)
                members.add(p)
                moment_dtype = p.dtype if kind == "Muon" else _moment_dtype(p.dtype, schedule)
                if step:
                    state = opt.state.get(p, {})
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
    if frozen:
        vision = {name for name in inactive if name.startswith("vision_encoder.")}
        require(frozen == vision and groups)
        for name, param in model.named_parameters(remove_duplicate=False):
            require(name.startswith("vision_encoder.") == (not param.requires_grad))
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
                and verify(path, full=True) == seal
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
    keys = extents(path)
    # TorchTitan flattens model keys into the root alongside named checkpoint states.
    non_model = ("optimizer.", "lr_scheduler.", "train_state.", "grain.", "dataloader.")
    model = {key for key in keys if not key.startswith(non_model)}
    require(model)
    buffers = {k for k in model if k.endswith(".expert_bias_E") and f"optimizer.state.{k}.step" not in keys}
    params = {k for k in model - buffers if f"optimizer.state.{k}.step" in keys}
    opt = {}
    for k in params:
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
    validate_rng(info["streams"], world_size, info["cuda"])
    layout, groups = info["contract"]
    frozen = info.get("frozen", set())
    require(isinstance(frozen, set) and frozen.isdisjoint(params))
    if frozen:
        require(frozen == {layout[k][0] for k in model - buffers if k.startswith("vision_encoder.")})
    require(
        set(layout) == model and set(groups) == params and params | frozen == {layout[k][0] for k in model - buffers}
    )
    for key in model - buffers:
        owner = layout[key][0]
        require(layout[owner] == layout[key] and owner in (params | frozen))
    require(buffers == {k for k, entry in layout.items() if entry[0] is None})
    require(set(info.get("schedule", {}).get("expert_bias", {})) == buffers)
    rates = info["lr"]
    mixed = any(kind == "Muon" for kind, _ in groups.values())
    if mixed:
        require(isinstance(rates, dict) and rates.keys() == params and rates == info["phase"]["lr"])
        require(info["phase"]["next_lr"].keys() == params)
    expected = set()
    for k, (_, shape, dtype) in layout.items():
        require(keys[k].size == shape and keys[k].properties.dtype == dtype)
        if k not in params:
            continue
        kind = groups[k][0]
        value = x["optimizer"][f"state.{k}.step"]
        require(type(value) is int if kind == "Muon" else torch.is_tensor(value) and value.ndim == 0)
        require(float(value) == (0 if k in idle else step))
        require(float(x["optimizer"][f"param_groups.{k}.lr"]) == (rates[k] if mixed else rates))
        expected.add(f"optimizer.state.{k}.step")
        moment_dtype = dtype if kind == "Muon" else _moment_dtype(dtype, info.get("schedule"))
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
        from titaninfra.data.grain_plan import finite_steps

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


def verify(path, *, full=False):
    receipt = json.loads((path / "READY").read_text())
    for name, sha in receipt.items():
        require(Path(name).name == name)
        if full or not name.endswith(".distcp"):
            require(checksum(path / name) == sha)
    require(set(receipt) == {".metadata", "steps.jsonl", *(f.name for f in path.glob("*.distcp"))})
    return digest(receipt)


def check_directory(path, *, grain=False, expected_next=None):
    try:
        keys = extents(path)
        if grain or "dataloader.data_plan" in keys or (path / "READY").exists():
            verify(path, full=True)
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

    def verify(self, path):
        if self.info:
            require(verify(path, full=True) == self.receipt)
        elif self.receipt:
            require(seed_receipt(path) == self.receipt)

    def migrate(self):
        if self.source is None:
            return
        self.verify(self.source)

        def copy(tmp):
            shutil.copytree(self.source, tmp, dirs_exist_ok=True)
            self.verify(tmp)
            if self.info:
                require(header(tmp) == (self.data, self.info))

        publish(self.path, copy)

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
    return Selection(path, seal, data, info)


def discover(fn):
    """Exchange local decisions without taking ownership of TorchTitan's default PG."""
    import torch.distributed as dist

    from titaninfra.data.grain_workers import Group

    def local():
        nonlocal choice
        try:
            choice = fn()
        except dcp.CheckpointException as exc:
            raise ValueError(str(exc)) from exc
        return (
            choice.path,
            choice.source,
            choice.receipt,
            choice.folder,
            choice.model_only,
            choice.hf,
            digest(choice.data),
            (choice.info or {}).get("plan"),
        )

    choice = None
    if dist.is_initialized() or int(os.getenv("WORLD_SIZE", "1")) == 1:
        Group().agree(local)
    else:
        from datetime import timedelta

        rendezvous = dist.rendezvous("env://", timeout=timedelta(minutes=10))
        store, rank, size = next(rendezvous)
        store = dist.PrefixStore("grain-discovery/" + os.getenv("TORCHELASTIC_RESTART_COUNT", "0"), store)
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
        return Selection(path, seed_receipt(path), model_only=True)
    return candidate(path, train)


def phase(trainer):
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
            encoders = _text_encoders(model, trainer.dataloader)
            optional = {p for name, p in model.named_parameters() if name in encoders}
            require(
                all(
                    float(v["step"]) == step or (p in optional and float(v["step"]) == 0)
                    for p, v in s.optimizer.state.items()
                )
            )
    if any(type(s.optimizer).__qualname__ == "Muon" for s in schedulers.schedulers):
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
        self.selection = selection
        g.agree(
            lambda: (
                self.root,
                selection.path,
                selection.receipt,
                selection.folder,
                selection.hf,
                selection.model_only,
                selection.source,
            )
        )
        self.run = selection.info["run"] if selection.info else g.leader(lambda: trainer.output.identity.run_id)
        self.prefix = selection.path / "steps.jsonl" if selection.info else None
        self.ancestors = tuple((selection.info or {}).get("ancestors", ()))
        if selection.receipt and (selection.info or selection.path.name == "step-0"):
            self.ancestors += (selection.receipt,)
        self.schedule = dict(
            end=trainer.config.training.steps,
            calibration=phases.calibration.main_steps if phases else loader.cfg.calibration,
            scheduler=asdict(trainer.config.optim.lr_scheduler),
            recipe=[getattr(train, field) for field in _RECIPE_FIELDS],
        )
        if (
            getattr(getattr(loader, "cfg", None), "moe", False)
            and (ep := trainer.config.parallelism.expert_parallel_degree) > 1
        ):
            self.schedule["expert_parallel_degree"] = ep
        if getattr(train, "optimizer_name", None) == "MuonAdamW":
            self.schedule["recipe"].append({k: v for k, v in vars(train).items() if k.startswith("muon_")})
        if getattr(train, "chunked_loss", False):
            self.schedule["recipe"].append({"loss_num_chunks": train.loss_num_chunks})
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
                if (
                    getattr(train, "optimizer_name", None) == "MuonAdamW"
                    and not train.muon_gather_mode
                    and selection.info["dp"] != loader.dp_size
                ):
                    raise ValueError(
                        "Grain MuonAdamW with muon_gather_mode=False requires unchanged DP: "
                        f"checkpoint={selection.info['dp']}, current={loader.dp_size}"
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
        g.leader(selection.migrate)
        if selection.info:
            self.prefix = selection.path / "steps.jsonl"
        g.leader(lambda: selection.verify(selection.path))
        g.agree(self.check_folder)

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
        self.reader(states, checkpoint_id, **kwargs)
        self.loaded = True

    def validate(self, result):
        t = self.trainer
        self.check_folder()
        require(self.loaded == result == (self.selection.path is not None))
        if self.selection.info:
            info = self.selection.info
            require(self.snapshot and pickle.loads(self.snapshot) == info)
            require(verify(self.selection.path) == self.selection.receipt)
            require(t.engine.num_completed_steps == info["step"] and phase(t) == info["phase"])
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
            phase=phase(t),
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
        t = self.trainer
        g = self.group
        if not g.agree(lambda: m._should_save(curr_step, last_step)):
            return False

        info = g.agree(lambda: self.prepare(curr_step))
        loader = t.dataloader.main if isinstance(t.dataloader, GrainPhases) else t.dataloader
        info.update(boundaries=self.boundaries.copy(), auto=loader.auto)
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
            dcp.save(states, checkpoint_id=tmp)

            def seal():
                (tmp / "steps.jsonl").write_bytes(history)
                require(header(tmp)[1] == info)
                (tmp / "READY").write_text(json.dumps({f.name: checksum(f) for f in tmp.iterdir()}))

                return verify(tmp)

            return g.leader(seal)

        receipt = publish(self.root / f"step-{curr_step}", write, g)
        self.boundaries[receipt] = curr_step
        self.ancestors += (receipt,)
        return True
