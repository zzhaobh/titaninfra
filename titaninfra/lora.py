"""Resolve TorchTitan projections and verify adapter ownership on constructed modules."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

from titaninfra.planning.ownership import parameter_aliases, verify_optimizer_ownership

if TYPE_CHECKING:
    from torch import nn
    from torchtitan.config.transform.lora import LoRATransform
    from torchtitan.models.base.module import Module

    from titaninfra.config import LoRAConfig


def build_lora_transform(lora: LoRAConfig) -> LoRATransform:
    """Share the native transform and checkpoint classifier, including its path semantics."""
    from torchtitan.config.transform.lora import LoRATransform

    from titaninfra.config import LoRAConfig

    # Revalidate mutable lists and detach them from the caller's recipe.
    request = LoRAConfig.model_validate(lora.model_dump())
    return LoRATransform(
        rank=request.rank,
        alpha=request.alpha,
        target_modules=request.target_modules,
        trainable_modules=request.trainable_modules,
        expert_adapter_layout=request.expert_adapter_layout,
    )


def _matches(path: str, suffix: str) -> bool:
    return path == suffix or path.endswith("." + suffix)


def _inside(path: str, roots: list[str]) -> bool:
    return any(path == root or path.startswith(root + ".") for root in roots)


def _check_matches(paths: list[str], request: LoRATransform) -> None:
    missing = [name for name in request.target_modules or () if not any(_matches(p, name) for p in paths)]
    if missing or not paths:
        raise ValueError(f"LoRA target_modules {missing or request.target_modules} matched no supported projection")


def _requested(path: str, request: LoRATransform) -> bool:
    return request.target_modules is None or any(_matches(path, suffix) for suffix in request.target_modules)


def _split_targets(path: str) -> str:
    prefix = path + "." if path else ""
    return f"weightless split container, target {prefix}projection or {prefix}gates"


def _resolve(model: Module.Config, request: LoRATransform, *, component_frozen: frozenset[str]) -> None:
    """Reject partial matches before TorchTitan rewrites the config tree in place."""
    from torchtitan.models.base.module import Module
    from torchtitan.models.common.linear import GroupedLinear, Linear
    from torchtitan.models.common.linear.async_linear import AsyncColumnParallelLinear, AsyncRowParallelLinear

    selected: list[str] = []
    excluded: list[str] = []
    grouped = False
    for path, cfg, parent, attr in model.traverse(Module.Config, recurse=True):
        if not isinstance(cfg, (Linear.Config, GroupedLinear.Config)):
            continue
        if hasattr(cfg, "rank") and hasattr(cfg, "alpha"):
            raise ValueError(f"LoRA cannot wrap an already adapted projection at {path!r}")
        if not _requested(path, request):
            continue
        if getattr(cfg, "freeze_router", False) and (
            request.target_modules is not None or path not in component_frozen
        ):
            raise ValueError(f"LoRA target {path!r} conflicts with model.freeze_router")
        reason = None
        if _inside(path, request.trainable_modules):
            reason = "inside a fully trainable module"
        elif attr == "lm_head" and getattr(parent, "enable_weight_tying", False):
            reason = "weight tying requires the same treatment for lm_head and tok_embeddings"
        elif path in component_frozen:
            reason = "weight is frozen by its component"
        elif isinstance(cfg, (AsyncColumnParallelLinear.Config, AsyncRowParallelLinear.Config)):
            reason = "asynchronous tensor-parallel linears reject converted projections"
        elif (
            isinstance(cfg, Linear.Config)
            and hasattr(cfg, "num_groups")
            and isinstance(getattr(cfg, "projection", None), Linear.Config)
            and isinstance(getattr(cfg, "gates", None), Linear.Config)
        ):
            # SplitLinear deletes its own weight. Some callers invoke the two
            # children directly, bypassing the container's forward entirely.
            reason = _split_targets(path)
        if reason:
            if request.target_modules is not None:
                raise ValueError(f"LoRA target {path!r} is incompatible: {reason}")
            excluded.append(path)
            continue
        if isinstance(cfg, GroupedLinear.Config):
            grouped = True
            if request.rank % 8:
                raise ValueError(f"LoRA rank at {path!r} must be divisible by 8 for GroupedLinear")
        selected.append(path)
    _check_matches(selected, request)
    if request.expert_adapter_layout == "shared_outer" and not grouped:
        raise ValueError(f"LoRA shared_outer requires a routed grouped projection, got {selected[0]!r}")
    if request.target_modules is None and excluded:
        # Native target matching is suffix-based even when given full paths.
        # Never let an excluded nested path inherit a shorter target by mistake.
        for path in excluded:
            if any(_matches(path, name) for name in selected):
                raise ValueError(f"LoRA cannot exclude {path!r} with native suffix matching")
        request.target_modules = selected


def apply_lora_transform(model_spec: Module.Config, lora: LoRAConfig) -> Module.Config:
    """Return a transformed copy, preserving shared config references and the original on failure."""
    transformed, _ = _transform_with_base(model_spec, lora)
    return transformed


def _transform_with_base(model_spec: Module.Config, lora: LoRAConfig) -> tuple[Module.Config, nn.Module]:
    """Reuse one pristine meta build for selection, ownership and inspection."""
    import torch
    from torchtitan.config.transform import transform_model_config_
    from torchtitan.models.base.module import Module

    from titaninfra._lora_ownership import bind_lora_ownership, component_frozen_projections, configured_transform

    request = build_lora_transform(lora)
    with torch.device("meta"):
        base = deepcopy(model_spec).build()
    component_frozen = component_frozen_projections(base)
    _resolve(model_spec, request, component_frozen=component_frozen)
    original = {path: id(cfg) for path, cfg, _, _ in model_spec.traverse(Module.Config, recurse=True)}
    configured = configured_transform(model_spec, request, original=base)
    transformed = transform_model_config_(deepcopy(model_spec), [configured])
    # TorchTitan wraps every occurrence. Keep original config identity where
    # a component deliberately uses it to construct one shared submodule.
    seen: dict[int, Module.Config] = {}
    for path, cfg, parent, key in transformed.traverse(Module.Config, recurse=True):
        first = seen.setdefault(original[path], cfg)
        if first is cfg:
            continue
        if type(first) is not type(cfg) or getattr(first, "shared_factor", None) != getattr(cfg, "shared_factor", None):
            raise ValueError(f"LoRA shared projection {path!r} requires incompatible layouts")
        if isinstance(parent, list):
            parent[key] = first
        else:
            setattr(parent, key, first)
    return bind_lora_ownership(transformed, request, component_frozen=component_frozen), base


def _check_split(path: str, module: nn.Module) -> None:
    """Verify the two physical matrices and their grouped, interleaved output contract."""
    from torchtitan.models.common.linear import Linear

    if hasattr(module, "_lora_scaling") or next(module.parameters(recurse=False), None) is not None:
        raise ValueError(f"LoRA unexpected parameters at {path!r}: {_split_targets(path)}")
    if module.num_linears != 1 or (module._sharding_config and module._sharding_config.state_shardings):
        raise ValueError(f"LoRA invalid split container layout at {path!r}")
    groups = set()
    width = 0
    for name, channels in (("projection", "projection_channels_per_group"), ("gates", "gate_channels_per_group")):
        child = getattr(module, name, None)
        size = getattr(module, channels, None)
        if (
            not isinstance(child, Linear)
            or child.num_linears != 1
            or child.bias is not None
            or child.in_features != module.in_features
            or getattr(child, "weight", None) is None
            or child.weight.shape != (child.out_features, child.in_features)
            or not isinstance(size, int)
            or size <= 0
            or child.out_features % size
        ):
            raise ValueError(f"LoRA invalid split matrix or group width at {path}.{name}")
        groups.add(child.out_features // size)
        width += child.out_features
        sharding = child._sharding_config
        if sharding is not None and "weight" not in sharding.state_shardings:
            raise ValueError(f"LoRA missing split weight sharding at {path}.{name}")
        if hasattr(child, "_lora_scaling"):
            # The physical linear owns the collectives. Only the weight
            # placements derived by the native transform belong on A and B.
            expected = child._adapter_sharding(sharding, num_linears=1)
            for factor, layout in zip(("lora_a", "lora_b"), expected, strict=True):
                adapter = getattr(child, factor, None)
                if not isinstance(adapter, Linear) or adapter._sharding_config != layout:
                    raise ValueError(f"LoRA split factor sharding mismatch at {path}.{name}.{factor}")
    if len(groups) != 1 or width != module.out_features:
        raise ValueError(f"LoRA inconsistent split groups or output width at {path!r}")
    if module.projection._sharding_config != module.gates._sharding_config:
        raise ValueError(f"LoRA inconsistent split projection and gate sharding at {path!r}")


def _factor_shapes(path: str, projection: nn.Module, lora: LoRAConfig) -> dict[str, list[int]]:
    from torchtitan.models.common.linear import GroupedLinear, Linear

    if not isinstance(projection, (Linear, GroupedLinear)):
        raise ValueError(f"LoRA unsupported adapted operator at {path!r}")
    if projection._lora_scaling != lora.alpha / lora.rank:
        raise ValueError(f"LoRA scale mismatch at {path!r}")
    grouped = isinstance(projection, GroupedLinear)
    if grouped and lora.rank % 8:
        raise ValueError(f"LoRA rank at {path!r} must be divisible by 8 for GroupedLinear")
    expert = [projection.group_size] if grouped else []
    output = [projection.out_features]
    if projection.num_linears != 1:
        output.insert(0, projection.num_linears)
    weight = getattr(projection, "weight", None)
    if weight is None or list(weight.shape) != [*expert, *output, projection.in_features]:
        raise ValueError(f"LoRA unexpected base projection layout at {path!r}")
    outer = grouped and lora.expert_adapter_layout == "shared_outer"
    a = [] if outer and _matches(path, "w13") else expert
    b = [] if outer and _matches(path, "w2") else expert
    if outer and a and b:
        raise ValueError(f"LoRA shared_outer requires a routed w13 or w2 at {path!r}")
    expected = {
        "lora_a": [*a, lora.rank, projection.in_features],
        "lora_b": [*b, *output, lora.rank],
    }
    for name, shape in expected.items():
        factor = getattr(projection, name, None)
        if getattr(factor, "weight", None) is None or list(factor.weight.shape) != shape:
            raise ValueError(f"LoRA {path}.{name}.weight must have shape {shape}")
    return expected


def audit_lora_parameters(model: nn.Module, lora: LoRAConfig, *, optimizers=None) -> dict[str, Any]:
    """Check the physical projections, unique parameters, checkpoint roles and optional optimizer owners."""
    from torch import nn
    from torchtitan.components.checkpointer import ParamCheckpointType
    from torchtitan.models.common.linear import GroupedLinear, Linear
    from torchtitan.models.common.linear.async_linear import AsyncColumnParallelLinear, AsyncRowParallelLinear

    from titaninfra._lora_ownership import verify_component_freezes

    request = build_lora_transform(lora)
    component_frozen = getattr(model, "_lora_component_frozen", frozenset())
    verify_component_freezes(model, component_frozen)
    params = dict(model.named_parameters(remove_duplicate=False))
    aliases = parameter_aliases(params)
    factors = {}
    skipped = {}
    modules = dict(model.named_modules(remove_duplicate=False))
    adapted = {}
    for path, module in modules.items():
        if isinstance(module, Linear) and hasattr(module, "projection_channels_per_group"):
            _check_split(path, module)
            skipped[path] = _split_targets(path)
            if request.target_modules is not None and _requested(path, request):
                raise ValueError(f"LoRA target {path!r} is incompatible: {skipped[path]}")
            continue
        if hasattr(module, "_lora_scaling"):
            if not _requested(path, request):
                raise ValueError(f"LoRA unexpected projection {path!r}")
            if _inside(path, request.trainable_modules):
                raise ValueError(f"LoRA projection {path!r} is already fully trainable")
            factors[path] = _factor_shapes(path, module, lora)
            for name in factors[path]:
                adapted[(path + "." if path else "") + f"{name}.weight"] = (id(module), name)
        elif isinstance(module, (nn.Linear, GroupedLinear)) and path.rsplit(".", 1)[-1] not in ("lora_a", "lora_b"):
            parent = modules.get(path.rpartition(".")[0])
            if _inside(path, request.trainable_modules):
                skipped[path] = "fully trainable"
            elif _matches(path, "lm_head") and getattr(parent, "enable_weight_tying", False):
                skipped[path] = "tied embedding"
            elif path in component_frozen:
                if request.target_modules is not None and _requested(path, request):
                    raise ValueError(f"LoRA target {path!r} is frozen by its component")
                skipped[path] = "frozen by its component"
            elif not isinstance(module, (Linear, GroupedLinear)):
                skipped[path] = "no native adapter for this operator"
            elif isinstance(module, (AsyncColumnParallelLinear, AsyncRowParallelLinear)):
                skipped[path] = "asynchronous tensor-parallel linear"
            elif _requested(path, request):
                raise ValueError(f"LoRA missing factors at requested projection {path!r}")
            else:
                skipped[path] = "not targeted"
    paths = sorted(factors)
    _check_matches(paths, request)
    if request.expert_adapter_layout == "shared_outer" and not any(
        isinstance(modules[p], GroupedLinear) for p in paths
    ):
        raise ValueError("LoRA shared_outer requires an adapted grouped projection")
    if missing := adapted.keys() - params.keys():
        raise ValueError(f"LoRA missing adapter parameter {min(missing)!r}")
    for root in request.trainable_modules:
        if not any(_inside(name, [root]) for name in params):
            raise ValueError(f"LoRA trainable_modules path {root!r} has no parameters in the constructed model")
    unique = {}
    trainable = {}
    trainable_paths = []
    for name, param in params.items():
        role = request.param_checkpoint_type(name)
        if (role is ParamCheckpointType.NEW) != (name in adapted):
            raise ValueError(f"LoRA invalid adapter checkpoint path {name!r}")
        if param.requires_grad != (role is not ParamCheckpointType.BASE):
            raise ValueError(f"LoRA requires_grad disagrees with checkpoint ownership at {name!r}")
        unique[id(param)] = param
        if param.requires_grad:
            trainable.setdefault(id(param), name)
            trainable_paths.append(name)
    for name, others in aliases.items():
        # One projection can have multiple paths, but independent matrices
        # cannot accidentally share an A or B factor (or share A with B).
        if len({adapted.get(key) for key in (name, *others)}) > 1:
            raise ValueError(f"LoRA cannot tie independent adapter factors {name!r} and {others}")
        # A single shared base cannot represent two different merged deltas.
        owners = [modules[path.rpartition(".")[0]] for path in (name, *others)]
        if any(hasattr(m, "_lora_scaling") for m in owners) and len({id(m) for m in owners}) > 1:
            raise ValueError(f"LoRA cannot independently adapt shared parameter {name!r} and {others}")
    if optimizers is not None:
        verify_optimizer_ownership(optimizers, trainable, label="LoRA")
    total = sum(p.numel() for p in unique.values())
    active = sum(unique[key].numel() for key in trainable)
    if not active:
        raise ValueError("LoRA found no trainable parameters")
    return dict(
        resolved_paths=paths,
        skipped=skipped,
        factors=factors,
        trainable_modules=request.trainable_modules,
        trainable_paths=trainable_paths,
        aliases=aliases,
        trainable_parameters=active,
        total_parameters=total,
        trainable_fraction=active / total,
        unresolved=["optimizer ownership"] if optimizers is None else [],
    )


def _check_freeze(trainable_paths: list[str], freeze_params: list[str] | tuple[str, ...] | None) -> None:
    from titaninfra.config.train import compile_freeze_patterns

    # In ordinary training some freezes are zero-LR groups. requires_grad
    # alone cannot reveal those conflicts. Check all aliases of each owner.
    for regex in compile_freeze_patterns(freeze_params or ()):
        for path in trainable_paths:
            if regex.search(path):
                raise ValueError(f"train.freeze_params pattern {regex.pattern!r} freezes LoRA trainable path {path!r}")


def inspect_lora(
    model_spec: Module.Config, lora: LoRAConfig, *, freeze_params: list[str] | tuple[str, ...] | None = ()
) -> dict[str, Any]:
    """Inspect a pristine specification on meta, without loading weights or creating an optimizer."""
    import torch

    transformed, base = _transform_with_base(model_spec, lora)
    with torch.device("meta"):
        model = transformed.build()
    report = audit_lora_parameters(model, lora)
    _check_freeze(report["trainable_paths"], freeze_params)
    original = dict(base.named_parameters(remove_duplicate=False))
    actual = dict(model.named_parameters(remove_duplicate=False))
    for name, param in original.items():
        if name not in actual or param.shape != actual[name].shape:
            raise ValueError(f"LoRA changed base parameter {name!r}")
    if parameter_aliases(original) != parameter_aliases({name: actual[name] for name in original}):
        raise ValueError("LoRA changed base parameter aliases")
    report["unresolved"].append("distributed placement and runtime binding")
    return report


def audit_lora_engine(
    engine, lora: LoRAConfig, *, freeze_params: list[str] | tuple[str, ...] | None = ()
) -> dict[str, Any]:
    """Validate the model and optimizer after training-engine initialization."""
    if len(engine.model_parts) != 1 or getattr(engine.parallelism_context, "pp_enabled", False):
        raise ValueError("LoRA requires a complete model for adapter ownership verification across pipeline stages")
    report = audit_lora_parameters(engine.model_parts[0], lora, optimizers=engine.optim.optimizers)
    _check_freeze(report["trainable_paths"], freeze_params)
    return report
