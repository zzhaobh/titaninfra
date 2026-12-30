"""Complete TorchTitan's per-config LoRA freeze on the constructed module tree."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn
    from torchtitan.config.transform.lora import LoRATransform
    from torchtitan.models.base.module import Module


def _require_module(model: nn.Module, root: str) -> None:
    try:
        module = model.get_submodule(root)
    except AttributeError as exc:
        raise ValueError(f"LoRA trainable_modules path {root!r} is not a constructed module") from exc
    if next(module.parameters(), None) is None:
        raise ValueError(f"LoRA trainable_modules path {root!r} has no parameters")


def component_frozen_projections(original: nn.Module) -> frozenset[str]:
    """Read the pristine weights before any LoRA wrapper freezes its base."""
    from torchtitan.models.common.linear import GroupedLinear, Linear

    return frozenset(
        path
        for path, module in original.named_modules(remove_duplicate=False)
        if isinstance(module, (Linear, GroupedLinear))
        and getattr(module, "weight", None) is not None
        and not module.weight.requires_grad
    )


def configured_transform(spec: Module.Config, request: LoRATransform, *, original: nn.Module) -> LoRATransform:
    """Let TorchTitan classify configured subtrees and validate extra roots against real modules.

    Native construction can create a whole submodule without a Config. Such
    a path has nothing for the config transform to skip. Keep it in the
    original checkpoint classifier and resolve it again on each live build.
    """
    if not request.trainable_modules:
        return request

    from torchtitan.models.base.module import Module

    paths = [path for path, _, _, _ in spec.traverse(Module.Config, recurse=True)]
    configured = [
        root for root in request.trainable_modules if any(path == root or path.startswith(root + ".") for path in paths)
    ]
    for root in request.trainable_modules:
        if root not in configured:
            _require_module(original, root)
    for name, param in original.named_parameters(remove_duplicate=False):
        if not param.requires_grad and any(name.startswith(root + ".") for root in request.trainable_modules):
            raise ValueError(f"LoRA requested trainable parameter {name!r} is frozen by its component")
    if len(configured) == len(request.trainable_modules):
        return request
    return replace(request, trainable_modules=configured)


def _freeze_base(model: nn.Module, request: LoRATransform) -> None:
    """Validate every alias before freezing each physical base parameter once."""
    from torchtitan.components.checkpointer import ParamCheckpointType

    for root in request.trainable_modules:
        _require_module(model, root)
    owners: dict[int, tuple[str, nn.Parameter, ParamCheckpointType]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        role = request.param_checkpoint_type(name)
        original, _, existing = owners.setdefault(id(param), (name, param, role))
        if role is not existing:
            raise ValueError(f"LoRA shared parameter {original!r} and {name!r} has conflicting checkpoint owners")

    for name, param, role in owners.values():
        if role is not ParamCheckpointType.BASE and not param.requires_grad:
            raise ValueError(f"LoRA requested trainable parameter {name!r} is frozen by its component")
    for _, param, role in owners.values():
        if role is ParamCheckpointType.BASE and param.requires_grad:
            param.requires_grad_(False)


def verify_component_freezes(model: nn.Module, paths: frozenset[str]) -> None:
    """Require the same frozen physical projections on every build and audit."""
    for path in sorted(paths):
        try:
            module = model.get_submodule(path)
        except AttributeError as exc:
            raise ValueError(f"LoRA missing component-frozen projection at {path!r}") from exc
        weight = getattr(module, "weight", None)
        if weight is None or weight.requires_grad or hasattr(module, "_lora_scaling"):
            raise ValueError(f"LoRA component-frozen projection changed at {path!r}")


def bind_lora_ownership(
    transformed: Module.Config, request: LoRATransform, *, component_frozen: frozenset[str]
) -> Module.Config:
    """Complete the native transform at the root build boundary, before sharding or optimizer creation.

    Match TorchTitan's FrozenConfig pattern. A private subclass keeps the
    original owner, arguments, nested references and dataclass replacement
    behavior. It affects only this transformed spec, including meta builds.
    """
    parent = type(transformed)
    classifier = deepcopy(request)

    class OwnedConfig(parent):
        __slots__ = ()

        def build(self, **kwargs):
            model = super().build(**kwargs)
            if component_frozen:
                verify_component_freezes(model, component_frozen)
                model._lora_component_frozen = component_frozen
            _freeze_base(model, classifier)
            return model

    OwnedConfig.__name__ = f"Owned{parent.__name__}"
    OwnedConfig.__qualname__ = f"Owned{parent.__qualname__}"
    return OwnedConfig(**{f.name: getattr(transformed, f.name) for f in fields(transformed) if f.init})
