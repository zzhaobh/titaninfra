"""Check flat DistMuon momentum before unflattening or casting saved state."""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import Tensor, bfloat16, float32, float64


def optimizer_label(optimizer) -> str:
    """Keep historical metric names independent of the shared optimizer class."""
    layout = getattr(optimizer, "dist_muon_layout", None)
    if layout is None:
        return type(optimizer).__name__
    if layout == "loop" and getattr(optimizer, "dist_muon_foreach", False):
        return "_ForeachInkling2DistMuon"
    return {
        "loop": "Inkling2DistMuon",
        "kimi_vl": "KimiVLDistMuon",
        "mla_kda": "DistMuon",
        "matrix": "DistMuon",
        "qkv": "DistMuon",
        "v4_hybrid": "DistMuon",
    }[layout]


def validate_fqn_momentum(group: Mapping[str, Any], flat: Mapping[str, Any], *, bound: bool) -> None:
    """Check bound groups and any supplied native momentum before restore.

    Native DistMuon has no per-parameter step. A cold or older checkpoint
    need not identify every member. Once a native sibling has momentum,
    FlexShard must have initialized all its trainable members together.
    """
    members = tuple(zip(group["param_names"], group["params"], strict=True))
    # Markers establish which missing entries are errors. TorchTitan looks
    # up supplied state by FQN even when a legacy group lacks these markers.
    required = {
        name
        for name, param in members
        if bound or (param.requires_grad and f"param_groups.{name}.ns_coefficients" in flat)
    }
    if not bound and not any(f"state.{name}.momentum_buffer" in flat for name in required):
        required.clear()
    for name, param in members:
        key = f"state.{name}.momentum_buffer"
        if key not in flat:
            if name not in required:
                continue
            raise ValueError(f"DistMuon FQN checkpoint is missing parameter momentum for {name!r}")
        momentum = flat[key]
        # DTensor.shape is global, including when this rank has no rows.
        # FlexShard checks the target placement and local layout before use.
        if not isinstance(momentum, Tensor) or momentum.shape != param.shape or momentum.dtype != param.dtype:
            raise ValueError(f"DistMuon FQN checkpoint has invalid parameter momentum for {name!r}")


_MARKER = ".dist_muon_recipe_sha256"
_FIELDS = ("weight_decay", "eps", "betas", "momentum", "nesterov", "ns_steps", "ns_coefficients", "adjust_lr_fn")


def _digest(value) -> str:
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _parameter_identity(param: Tensor) -> tuple:
    mesh = getattr(param, "device_mesh", None)
    return (
        tuple(param.shape),
        str(param.dtype),
        getattr(mesh, "mesh_dim_names", None),
        getattr(mesh, "shape", None),
        tuple(map(str, getattr(param, "placements", ()))),
    )


def _layout_identity(layout) -> tuple:
    """Distinguish full owners, head boundaries and ordered expert partitions."""
    axes = []
    for name, placement in sorted(layout.shardings_by_mesh_axis.items()):
        dim = getattr(placement, "dim", None)
        blocks = getattr(placement, "block_sizes", ())
        axes.append((name, dim, blocks))
    return str(layout.compute_dtype), axes, sorted(layout.shard_order_by_tensor_dim.items())


@dataclass(frozen=True, slots=True)
class MatrixCheckpoint:
    """Identity of the native container's named MLA/KDA matrix and AdamW groups.

    New full checkpoints expose the backend in DCP metadata, before any
    tensors are read. The enhanced path also binds direct FQN-flat restores.
    The reference backend retains its old unmarked FQN wire format.
    """

    tag: str
    marker: str | None
    bf16_moments: frozenset[str]

    @classmethod
    def capture(cls, configs, optimizers, context) -> "MatrixCheckpoint":
        (matrix,) = (c for c in configs if getattr(c, "dist_muon_layout", None) == "mla_kda")
        mesh = tuple(getattr(context, key, 1) for key in ("dp_replicate", "dp_shard", "ep", "cp", "tp", "pp"))
        groups = []
        owners = set()
        matrices = []
        bf16_moments = set()
        # TorchTitan constructs one leaf per config in order for each PP part.
        for index, optimizer in enumerate(optimizers):
            config = configs[index % len(configs)]
            is_matrix = getattr(optimizer, "dist_muon_layout", None) == "mla_kda"
            if is_matrix != (config is matrix):
                raise ValueError("Bound DistMuon leaf order differs from the requested recipe")
            if is_matrix and (optimizer.ns_backend, optimizer.compile_ns) != (matrix.ns_backend, matrix.compile_ns):
                raise ValueError("Bound DistMuon kernel differs from the requested recipe")
            for group in optimizer.param_groups:
                role = "matrix" if is_matrix else "adamw"
                members = []
                for name, param in zip(group["param_names"], group["params"], strict=True):
                    if name in owners or is_matrix != (name in matrix.compute_sharding_by_fqn):
                        raise ValueError(f"Duplicate or incorrect DistMuon ownership for {name!r}")
                    owners.add(name)
                    members.append((name, _parameter_identity(param)))
                    if is_matrix:
                        matrices.append(name)
                    elif config.moment_dtype == "bfloat16":
                        bf16_moments.add(name)
                groups.append((role, float(group["lr"]), {k: group[k] for k in _FIELDS if k in group}, members))
        if not matrices or (mesh[-1] == 1 and set(matrices) != matrix.compute_sharding_by_fqn.keys()):
            raise ValueError("Incomplete DistMuon matrix inventory")
        # Every PP stage must write the same global identity. Local parameters
        # are stage-specific, so gather only a digest along the pipeline axis.
        local = _digest(groups)
        stages = [local]
        if mesh[-1] > 1:
            from torch.distributed import all_gather_object

            stages = [None] * mesh[-1]
            all_gather_object(stages, local, group=context.get_mesh("pp").get_group())
        recipe = (
            "mla-kda-v1",
            matrix.ns_backend,
            matrix.compile_ns,
            mesh,
            [(name, _layout_identity(layout)) for name, layout in matrix.compute_sharding_by_fqn.items()],
            [(bucket.name, bucket.patterns) for bucket in matrix.bucket_configs],
            [(c.pattern, getattr(c, "moment_dtype", None)) for c in configs],
            stages,
        )
        tag = f"dist_muon_mla_kda_{matrix.ns_backend}_{_digest(recipe)}"
        marker = f"param_groups.{matrices[0]}{_MARKER}" if matrix.ns_backend == "titaninfra" else None
        return cls(tag, marker, frozenset(bf16_moments))

    def validate(self, optimizers, flat: Mapping[str, Any]) -> None:
        markers = {key for key in flat if key.endswith(_MARKER)}
        if markers != ({self.marker} if self.marker else set()) or (self.marker and flat[self.marker] != self.tag):
            raise ValueError("DistMuon checkpoint requires identical backend, groups, layout and mesh")
        for optimizer in optimizers:
            matrix = getattr(optimizer, "dist_muon_layout", None) == "mla_kda"
            for group in optimizer.param_groups:
                if matrix:
                    validate_fqn_momentum(group, flat, bound=True)
                rate = None
                for name, param in zip(group["param_names"], group["params"], strict=True):
                    prefix = f"param_groups.{name}."
                    saved = flat.get(prefix + "lr")
                    if (
                        type(saved) not in (float, int)
                        or not math.isfinite(saved)
                        or saved < 0
                        or (rate is not None and saved != rate)
                    ):
                        raise ValueError(f"Invalid DistMuon group learning rate at {name!r}")
                    rate = saved
                    for field in _FIELDS:
                        if field in group and (prefix + field not in flat or flat[prefix + field] != group[field]):
                            raise ValueError(f"Changed DistMuon group setting {field!r} at {name!r}")
                    if matrix:
                        if f"state.{name}.step" in flat:
                            raise ValueError(f"Unexpected DistMuon per-parameter step at {name!r}")
                        continue
                    # TorchTitan materializes even a cold AdamW group before
                    # writing its flat state. BF16 applies only to the moments.
                    step = flat.get(f"state.{name}.step")
                    if not isinstance(step, Tensor) or step.ndim != 0 or step.dtype not in (float32, float64):
                        raise ValueError(f"Invalid AdamW step at {name!r}")
                    dtype = bfloat16 if name in self.bf16_moments else param.dtype
                    for field in ("exp_avg", "exp_avg_sq"):
                        moment = flat.get(f"state.{name}.{field}")
                        if not isinstance(moment, Tensor) or moment.shape != param.shape or moment.dtype != dtype:
                            raise ValueError(f"Invalid AdamW {field} at {name!r}")
