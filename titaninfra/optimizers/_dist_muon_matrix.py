"""Canonical optimizer ownership and complete expert matrices for DistMuon."""

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import astuple, dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed.tensor import DTensor, Shard
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.distributed.flex_shard import ComputeLayout
from torchtitan.distributed.parallelism_context import MeshAxisName

from titaninfra.optimizers._dist_muon_heads import HeadBlocks, _axis, declared_head_blocks
from titaninfra.optimizers._dist_muon_state import _digest

if TYPE_CHECKING:
    from torchtitan.models.common.attention import Attention, QKVLinear

ParameterGroups = dict[tuple[str, float], list[tuple[str, torch.Tensor]]]
_QKV_FORMS = (("wqkv",), ("wq", "wk", "wv"), ("q_proj", "k_proj", "v_proj"))


@dataclass(frozen=True, slots=True)
class MatrixSpec:
    """Global storage and one independent Newton-Schulz matrix, before any local slicing."""

    shape: tuple[int, ...]
    matrix_shape: tuple[int, int]
    expert: bool = False
    gate_up: bool = False


@dataclass(frozen=True, slots=True)
class MatrixPlan:
    """One physical owner per group. Aliases point to the first FQN seen by DCP."""

    groups: ParameterGroups
    frozen: tuple[str, ...]
    aliases: dict[str, str]
    matrices: dict[str, MatrixSpec]
    frozen_shapes: dict[str, tuple[int, ...]]

    def signature(self) -> str:
        """Compare logical ownership before and after sharding, independently of storage or dtype."""
        groups = [
            (kind, float(multiplier), [(name, tuple(p.shape)) for name, p in entries])
            for (kind, multiplier), entries in sorted(self.groups.items())
        ]
        return _digest(
            {
                "groups": groups,
                "frozen": self.frozen_shapes,
                "aliases": self.aliases,
                "matrices": {name: astuple(spec) for name, spec in self.matrices.items()},
            }
        )


def canonical_parameters(model: torch.nn.Module, *, label: str) -> dict[str, torch.nn.Parameter]:
    """Bind each physical parameter once, rejecting undeclared aliases and ambiguous FQNs."""
    named = {}
    seen_ids = set()
    for raw, param in model.named_parameters(remove_duplicate=False):
        fqn = canonical_fqn(raw)
        if fqn in named or id(param) in seen_ids:
            raise ValueError(f"duplicate {label} optimizer parameter {fqn!r}")
        named[fqn] = param
        seen_ids.add(id(param))
    return named


def group_parameters(
    named: Mapping[str, torch.nn.Parameter],
    overrides: Mapping[str, float] | None,
    kind_for: Callable[[str, torch.nn.Parameter], str | None],
    *,
    label: str,
) -> tuple[ParameterGroups, tuple[str, ...]]:
    """Apply disjoint LR rules to trainable FQNs after adapter shape and freeze checks."""
    rules = {}
    for pattern, scale in (overrides or {}).items():
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"Invalid {label} LR pattern {pattern!r}")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid {label} LR multiplier for {pattern!r}")
        try:
            rules[pattern] = (re.compile(pattern), scale)
        except re.error as error:
            raise ValueError(f"Invalid {label} LR pattern {pattern!r}: {error}") from error

    groups: ParameterGroups = {}
    frozen = []
    used = set()
    for fqn, param in sorted(named.items()):
        kind = kind_for(fqn, param)
        if not param.requires_grad and kind is None:
            frozen.append(fqn)
            continue
        if not param.requires_grad or kind not in ("muon", "adamw"):
            raise ValueError(f"Invalid {label} optimizer ownership for {fqn!r}")
        matches = [pattern for pattern, (regex, _) in rules.items() if regex.search(fqn)]
        if len(matches) > 1:
            raise ValueError(f"Conflicting {label} LR patterns for {fqn!r}: {matches}")
        multiplier = 1.0
        if matches:
            (pattern,) = matches
            multiplier = rules[pattern][1]
            used.add(pattern)
        groups.setdefault((kind, multiplier), []).append((fqn, param))
    if unused := rules.keys() - used:
        raise ValueError(f"{label} LR patterns matched no trainable parameter: {sorted(unused)}")
    return groups, tuple(frozen)


def _projection(module: nn.Module, path: str) -> MatrixSpec:
    """Read declared projection axes, never infer experts from the rank of a tensor."""
    experts = getattr(module, "group_size", None)
    count = getattr(module, "num_linears", 1)
    rows = getattr(module, "out_features", None)
    cols = getattr(module, "in_features", None)
    if (
        type(count) is not int
        or count not in (1, 2)
        or (experts is not None and (type(experts) is not int or experts <= 0))
        or type(rows) is not int
        or rows <= 0
        or type(cols) is not int
        or cols <= 0
    ):
        raise ValueError(f"Invalid DistMuon projection axes for {path!r}")
    prefix = () if experts is None else (experts,)
    if count == 2:
        prefix += (2,)
    shape = (*prefix, rows, cols)
    weight = getattr(module, "weight", None)
    if not isinstance(weight, nn.Parameter) or tuple(weight.shape) != shape:
        raise ValueError(f"Invalid DistMuon matrix split for {path!r}, expected weight {shape}")
    bias = getattr(module, "bias", None)
    if bias is not None and tuple(bias.shape) != shape[:-1]:
        raise ValueError(f"Invalid DistMuon projection bias for {path!r}, expected {shape[:-1]}")
    return MatrixSpec(shape, (rows, cols), expert=experts is not None, gate_up=count == 2)


def qkv_head_blocks(attention: "nn.Module | Attention.Config | QKVLinear.Config") -> dict[str, HeadBlocks]:
    """Validate complete query and KV projections before sharding. Return relative weight paths.

    Each physical KV head occurs once per projection, irrespective of how many queries use it.
    Keep tied paths for MatrixPlan.aliases and frozen geometry for validation. The existing
    full-matrix recipe does not opt into these directions or change its checkpoint identity.
    """
    return _qkv_blocks(attention, global_metadata=False)


def _qkv_blocks(
    attention: "nn.Module | Attention.Config | QKVLinear.Config", *, global_metadata: bool
) -> dict[str, HeadBlocks]:
    if any(hasattr(attention, name) for name in ("wkv_a", "forget_b", "wo_a")):
        raise ValueError("Use the dedicated attention layout for latent or recurrent projections")
    nested = getattr(attention, "qkv_linear", None)
    projections = attention if nested is None else nested
    prefix = "" if nested is None else "qkv_linear."
    forms = _QKV_FORMS
    layouts = [keys for keys in forms if any(hasattr(projections, key) for key in keys)]
    if len(layouts) != 1 or (nested is not None and any(hasattr(attention, key) for keys in forms for key in keys)):
        raise ValueError("Missing or ambiguous QKV projection layout")
    (paths,) = layouts
    if not all(hasattr(projections, key) for key in paths):
        raise ValueError("Incomplete QKV projection declaration")

    fused = paths == ("wqkv",)
    if fused and nested is not None:
        counts = (getattr(nested, "n_heads", None), getattr(nested, "n_kv_heads", None))
        ratio = getattr(nested, "heads_per_kv", None)
        if not (all(type(n) is int and n > 0 for n in counts) or (type(ratio) is int and ratio > 0)):
            raise ValueError("Fused QKV requires declared head counts or queries per KV head")
    if (nested is not None and fused) or (nested is None and not fused):
        # The common fused component lives inside GQAttention. Plain independent
        # linears live directly on the attention module.
        blocks = declared_head_blocks(attention)
    else:
        # A standalone QKVLinear.Config carries full head counts. Its built
        # component has only a ratio, so the caller must pass the parent.
        heads = _axis(getattr(attention, "n_heads", None), "head count")
        kv = getattr(attention, "n_kv_heads", None)
        kv = heads if kv is None else _axis(kv, "KV head count")
        width = _axis(getattr(attention, "head_dim", None), "head width")
        value = _axis(getattr(attention, "v_head_dim", width), "value width")
        columns = getattr(getattr(projections, paths[0]), "in_features", None)
        if (
            heads % kv
            or getattr(projections, "head_dim", None) != width
            or getattr(projections, "n_heads", heads) != heads
            or getattr(projections, "n_kv_heads", kv) != kv
            or getattr(attention, "dim", columns) != columns
        ):
            raise ValueError("Inconsistent QKV projection axes")
        if fused:
            if value != width:
                raise ValueError("Fused QKV requires equal projection widths")
            blocks = {"wqkv.weight": HeadBlocks(heads + 2 * kv, (width,), columns)}
        else:
            q, k, v = paths
            blocks = {
                f"{prefix}{q}.weight": HeadBlocks(heads, (width,), columns),
                f"{prefix}{k}.weight": HeadBlocks(kv, (width,), columns),
            }
            # An explicit optional wv=None reuses the key result in forward.
            # A missing field or an absent weight is not a sharing declaration.
            if getattr(projections, v) is not None:
                blocks[f"{prefix}{v}.weight"] = HeadBlocks(kv, (value,), columns)
            elif v != "wv" or value != width:
                raise ValueError("Invalid shared key/value declaration")

    owners: dict[int, HeadBlocks] = {}
    for name, head in blocks.items():
        layer = getattr(projections, name.removeprefix(prefix).removesuffix(".weight"))
        if (
            getattr(layer, "group_size", None) is not None
            or getattr(layer, "num_linears", 1) != 1
            or (getattr(layer, "out_features", None), getattr(layer, "in_features", None)) != head.shape
        ):
            raise ValueError(f"Invalid QKV projection axes for {name!r}, expected {head.shape}")
        if isinstance(attention, nn.Module):
            _projection(layer, name.removesuffix(".weight"))
            weight = layer.weight
            if owners.setdefault(id(weight), head) != head:
                raise ValueError(f"Shared weight {name} has incompatible head boundaries")
            if (
                not global_metadata
                and isinstance(weight, DTensor)
                and any(not p.is_replicate() for p in weight.placements)
            ):
                raise ValueError(f"{name!r} requires a complete projection before sharding")
    return blocks


def _check_tap_fusion(module: nn.Module, path: str) -> None:
    """Verify the layer-by-tap coefficients and the recurrent projection axes."""
    head = module.markov_head
    width = getattr(module, "hidden", None)
    rank = getattr(head, "rank", None)
    taps = getattr(head, "fuse_weight", None)
    layers = getattr(module, "layers", None)
    lookup = getattr(head, "markov_w1", None)
    if (
        type(width) is not int
        or width <= 0
        or type(rank) is not int
        or rank <= 0
        or getattr(head, "hidden_size", None) != width
        or not isinstance(taps, nn.Parameter)
        or taps.ndim != 1
        or taps.numel() == 0
        or not isinstance(layers, nn.ModuleList)
        or module.fuse_weight.shape != (len(layers), taps.numel())
        or not isinstance(lookup, nn.Embedding)
        or lookup.embedding_dim != rank
        or lookup.weight.shape != (lookup.num_embeddings, rank)
    ):
        raise ValueError(f"Invalid DistMuon tap fusion or Markov lookup at {path!r}")

    # The recurrent projection consumes [state, predecessor, hidden, context].
    # Its activation is split in three after a single complete Linear operation.
    for field, axes in (("rnn_proj", (3 * rank, 2 * rank + 2 * width)), ("hidden_out", (width, rank))):
        linear = getattr(head, field, None)
        if not isinstance(linear, nn.Linear) or _projection(linear, field).shape != axes:
            raise ValueError(f"Invalid DistMuon Markov {field} at {path!r}, expected {axes}")


def _check_block(module: nn.Module, path: str) -> None:
    """Validate relationships not visible on an individual linear module."""
    if getattr(module, "enable_weight_tying", False):
        embedding = getattr(getattr(module, "tok_embeddings", None), "weight", None)
        head = getattr(getattr(module, "lm_head", None), "weight", None)
        if embedding is None or embedding is not head:
            raise ValueError("DistMuon expected tied token embedding and LM head weights")
    if getattr(module, "vision_encoder", None) is not None or getattr(module, "multimodal_encoder_fqns", ()):
        raise ValueError(f"DistMuon text projections do not define vision ownership at {path!r}")
    if hasattr(module, "wkv_a") or hasattr(module, "wkv_b") or hasattr(module, "forget_b"):
        # The dedicated MLA/KDA planner validates the per-head block widths.
        # Treating those packed projections as ordinary 2D matrices loses them.
        raise ValueError(f"DistMuon requires the MLA/KDA block layout for {path!r}")
    if hasattr(module, "w13"):
        up = _projection(module.w13, f"{path}.w13")
        if not up.gate_up:
            raise ValueError(f"Invalid DistMuon gate/up split for {path}.w13, expected two projections")
        if hasattr(module, "w2"):
            down = _projection(module.w2, f"{path}.w2")
            if down.shape != (*up.shape[:-3], *reversed(up.matrix_shape)):
                raise ValueError(f"DistMuon gate/up and down projection axes disagree at {path!r}")
    if hasattr(module, "router") and hasattr(module, "routed_experts"):
        router = module.router
        count = getattr(getattr(module.routed_experts, "w13", None), "group_size", None)
        gate = getattr(router, "gate", router)
        if (
            count is None
            or getattr(router, "num_experts", count) != count
            or getattr(gate, "out_features", None) != count
        ):
            raise ValueError(f"DistMuon expert count disagrees with the router at {path!r}")
    if isinstance(module, nn.Linear) and getattr(module, "weight", None) is None:
        raise ValueError(f"Missing DistMuon projection weight at {path!r}")


def _parameter_role(
    module: nn.Module, parent: nn.Module | None, path: str, field: str, parameter: nn.Parameter
) -> MatrixSpec | str:
    """Classify a single use, including non-matrix roles with a matrix-shaped weight."""
    if field == "fuse_weight" and hasattr(module, "markov_head"):
        _check_tap_fusion(module, path)
        return "tap_fusion"
    if isinstance(module, nn.Embedding):
        return "vocabulary"
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm, nn.GroupNorm)):
        return "norm"
    if isinstance(module, nn.Linear) or hasattr(module, "group_size"):
        if field == "bias":
            return "bias"
        if field == "weight":
            projection = _projection(module, path)
            if path in ("lm_head", "output"):
                return "vocabulary"
            if path.rpartition(".")[2] == "router":
                return "router"
            if (
                parent is not None
                and getattr(parent, "gate", None) is module
                and (hasattr(parent, "num_experts") or path == "router.gate" or path.endswith(".router.gate"))
            ):
                if module.out_features != getattr(parent, "num_experts", module.out_features):
                    raise ValueError(f"DistMuon router gate size disagrees with num_experts at {path!r}")
                return "router"
            return projection
    if parameter.ndim <= 1:
        return "scalar_or_vector"
    raise ValueError(f"Missing DistMuon ownership for {path}.{field} with shape {tuple(parameter.shape)}")


def build_matrix_plan(
    model: nn.Module,
    overrides: Mapping[str, float] | None = None,
    *,
    muon_min_ndim_size: int = 4096,
    role_for: Callable[[nn.Module, nn.Module | None, str, str, nn.Parameter], MatrixSpec | str] = _parameter_role,
) -> MatrixPlan:
    """Resolve global roles on meta or live modules, including every use of a shared parameter.

    The threshold applies to the global tensor as in MuonAdamW. The step uses
    the logical matrix size for scaling, even on a rank owning no local rows.
    """
    if type(muon_min_ndim_size) is not int or muon_min_ndim_size < 1:
        raise ValueError("DistMuon requires a positive integer muon_min_ndim_size")
    names: dict[str, nn.Parameter] = {}
    aliases: dict[str, str] = {}
    roles: dict[str, MatrixSpec | str] = {}
    owners: dict[int, str] = {}
    modules = dict(model.named_modules(remove_duplicate=False))
    for raw, module in modules.items():
        path = canonical_fqn(raw)
        _check_block(module, path)
        parent = modules[raw.rpartition(".")[0]] if raw else None
        for field, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
            name = f"{path}.{field}" if path else field
            if name in names:
                raise ValueError(f"Duplicate DistMuon parameter FQN {name!r}")
            names[name] = parameter
            owner = owners.setdefault(id(parameter), name)
            if owner != name:
                aliases[name] = owner
            if not parameter.requires_grad:
                continue
            role = role_for(module, parent, path, field, parameter)
            if roles.setdefault(owner, role) != role:
                raise ValueError(f"Conflicting DistMuon ownership for shared parameter {owner!r} and {name!r}")

    # Cross-check the independent traversal used by the optimizer/checkpointer.
    actual = [(id(p), canonical_fqn(name)) for name, p in model.named_parameters()]
    if len(actual) != len(owners) or dict(actual) != owners:
        raise ValueError("Incomplete or duplicate DistMuon optimizer ownership")

    matrices = {
        name: role
        for name, role in roles.items()
        if isinstance(role, MatrixSpec) and names[name].numel() >= muon_min_ndim_size
    }

    def kind_for(name: str, parameter: nn.Parameter) -> str | None:
        if not parameter.requires_grad:
            return None
        return "muon" if aliases.get(name, name) in matrices else "adamw"

    # Match every alias before deduplication. A recurrent layer must not have
    # one learning rate on its first visit and another on its second.
    uses, frozen = group_parameters(names, overrides, kind_for, label="DistMuon")
    keys = {name: key for key, entries in uses.items() for name, _ in entries}
    for alias, owner in aliases.items():
        if keys.get(alias) != keys.get(owner):
            raise ValueError(f"Conflicting DistMuon LR for shared parameter {owner!r} and {alias!r}")
    groups = {key: [(name, p) for name, p in entries if name not in aliases] for key, entries in uses.items()}
    frozen_shapes = {name: tuple(names[name].shape) for name in frozen if name not in aliases}
    return MatrixPlan(groups, tuple(frozen_shapes), aliases, matrices, frozen_shapes)


@dataclass(frozen=True, slots=True)
class QKVPlan:
    """Complete physical owners plus one executable head layout per eligible Muon weight."""

    matrix: MatrixPlan
    heads: dict[str, HeadBlocks]

    @property
    def logical_rows(self) -> dict[str, int]:
        """Use the height of one head for LR scaling, even on a fused projection."""
        return {name: head.widths[0] for name, head in self.heads.items()}

    def signature(self) -> str:
        """Keep logical boundaries distinct from the historical whole-matrix signature."""
        return _digest((self.matrix.signature(), self.logical_rows))

    def views(self, name: str, complete: torch.Tensor) -> torch.Tensor:
        """View a complete owner for NS. Keep ordinary matrices and expert batches intact."""
        spec = self.matrix.matrices.get(name)
        if spec is None:
            raise ValueError(f"{name!r} is not a canonical Muon matrix owner")
        if isinstance(complete, DTensor) or complete.layout != torch.strided or tuple(complete.shape) != spec.shape:
            raise ValueError(f"{name!r} requires a complete local matrix of shape {spec.shape}")
        if name not in self.heads:
            return complete
        (batch,) = self.heads[name].views(complete)
        return batch


def build_qkv_plan(
    model: nn.Module,
    overrides: Mapping[str, float] | None = None,
    *,
    muon_min_ndim_size: int = 4096,
) -> QKVPlan:
    """Resolve physical QKV uses before sharding. Do not change full-matrix recipes.

    Validate each occurrence, including recurrent visits and frozen projections,
    before retaining the canonical trainable owners above the matrix threshold.
    """
    matrix = build_matrix_plan(model, overrides, muon_min_ndim_size=muon_min_ndim_size)
    owners = {name for entries in matrix.groups.values() for name, _ in entries}
    owners.update(matrix.frozen)
    declared: dict[str, HeadBlocks] = {}
    # Checkpoint wrappers can expose their children's attributes. Resolve the
    # physical module at each canonical path, preserving repeat registrations.
    modules = {canonical_fqn(raw): module for raw, module in model.named_modules(remove_duplicate=False)}
    nested = set()
    for path, module in modules.items():
        if path in nested:
            continue
        prefix = f"{path}." if path else ""
        if getattr(module, "qkv_linear", None) is not None:
            # The child alone has no global head counts. Resolve it once via its parent.
            nested.add(prefix + "qkv_linear")
        elif not any(hasattr(module, field) for fields in _QKV_FORMS for field in fields):
            continue
        # A live DTensor exposes the original global shape. Its local shard
        # is never a compute view. The transport validates the actual owners.
        for suffix, head in _qkv_blocks(module, global_metadata=True).items():
            name = prefix + suffix
            owner = matrix.aliases.get(name, name)
            if owner not in owners:
                raise ValueError(f"Missing QKV projection owner for {name!r}")
            declared[name] = head
    if not declared:
        raise ValueError("Per-head DistMuon requires declared QKV projections")
    for alias, owner in matrix.aliases.items():
        # A whole-matrix use has no head declaration. The order in which that
        # use and the attention use were registered cannot decide the update.
        if declared.get(alias) != declared.get(owner):
            raise ValueError(f"Conflicting shared head boundaries for {owner!r} and {alias!r}")
    heads = {name: head for name, head in declared.items() if name in matrix.matrices}
    return QKVPlan(matrix, heads)


def ep_edp_expert_layout() -> ComputeLayout:
    """Partition experts by EP first, then by EDP within each EP shard.

    Only dim 0 enumerates experts. All trailing dimensions stay local,
    including the separate gate/up matrices of a packed W13. Callers with
    only one compute axis must declare their own layout.
    """
    ep = MeshAxisName.EP.value
    edp = MeshAxisName.EDP_SHARD.value
    return ComputeLayout(
        shardings_by_mesh_axis={edp: Shard(0), ep: Shard(0)},
        shard_order_by_tensor_dim={0: (ep, edp)},
        compute_dtype=torch.bfloat16,
    )
