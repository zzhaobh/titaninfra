"""Compatibility shim for ``torch.optim.preserve_state_dtype_on_load``.

Upstream torchtitan calls ``torch.optim.preserve_state_dtype_on_load()`` on every
optimizer checkpoint load (``torchtitan/components/optim/utils.py``). The native
API landed via [pytorch/pytorch#201779] and IS present in the target torch
``2.16.0+cu132`` (verified ``hasattr(torch.optim, 'preserve_state_dtype_on_load')``);
on torch 2.16 this module is a pure no-op and torchtitan uses the native context
manager directly.

On older torch builds (<= 2.15, or nightlies before #201779) the API is absent and
``Optimizer.load_state_dict`` unconditionally casts floating state tensors to the
parameter dtype (pytorch/pytorch#201669), so this module installs, only when the
native API is absent:

* a same-shaped context manager backed by a TitanInfra-owned ``ContextVar``
  (thread/task-local, set/reset token, nested restore), and
* a one-time wrapper of ``torch.optim.Optimizer.load_state_dict`` that, while
  the context is active, re-casts the live state tensors back to the dtypes
  recorded from the saved state dict after the original implementation ran.
  Only dtypes are recorded — saved tensors are never held. Device placement and
  ``param_groups`` hyperparameters are entirely the original implementation's;
  the ``step`` tensor is left to the original policy (kept for non-fused /
  non-capturable groups, matching the native API's independent ``step`` rule).

The compat is a behavioral no-op when the native API exists and outside the
context, and it never swallows the wrapped call's exceptions. Remove this
module once the node torch ships pytorch/pytorch#201779.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch

__all__ = ["install_preserve_state_dtype_on_load_compat"]

_SHIM_MARK = "_titaninfra_optim_load_dtype_compat"

_preserve_state_dtype_flag: ContextVar[bool | None] = ContextVar(
    "titaninfra_preserve_state_dtype_on_load", default=None
)

_installed = False


@contextmanager
def _preserve_state_dtype_on_load(preserve_dtype: bool = True) -> Iterator[None]:
    """Shim twin of ``torch.optim.preserve_state_dtype_on_load`` (see module doc)."""
    token = _preserve_state_dtype_flag.set(bool(preserve_dtype))
    try:
        yield
    finally:
        _preserve_state_dtype_flag.reset(token)


def install_preserve_state_dtype_on_load_compat() -> None:
    """Install the compat layer on torch builds lacking the native API.

    Idempotent: when ``torch.optim.preserve_state_dtype_on_load`` already exists
    (native, e.g. a new enough nightly) nothing is patched at all; repeated calls
    with the shim active are no-ops. Intended to run once per process next to
    ``install_torch_dist_set_timeout_compat`` — before any optimizer checkpoint
    load — and never inside the torchtitan fork.
    """
    global _installed
    if hasattr(torch.optim, "preserve_state_dtype_on_load"):
        return
    if _installed:
        return
    torch.optim.preserve_state_dtype_on_load = _preserve_state_dtype_on_load
    _wrap_optimizer_load_state_dict()
    _installed = True


def _wrap_optimizer_load_state_dict() -> None:
    original = torch.optim.Optimizer.load_state_dict
    if getattr(original, _SHIM_MARK, False):
        return

    @functools.wraps(original)
    def load_state_dict(self: torch.optim.Optimizer, state_dict: Mapping[str, Any]) -> Any:
        preserve = _preserve_state_dtype_flag.get()
        id_map: dict[Any, torch.Tensor] | None = None
        specs: dict[Any, dict[Any, Any]] | None = None
        if preserve and isinstance(state_dict, Mapping):
            id_map = _saved_id_to_live_params(self, state_dict)
            specs = _collect_state_specs(state_dict)
        # The original call owns device moves, step policy, and param_groups;
        # its exceptions propagate unchanged (no restore runs after a failure).
        result = original(self, state_dict)
        if specs:
            _restore_optimizer_state_dtypes(self, id_map or {}, specs)
        return result

    setattr(load_state_dict, _SHIM_MARK, True)
    torch.optim.Optimizer.load_state_dict = load_state_dict


def _saved_id_to_live_params(
    optim: torch.optim.Optimizer, state_dict: Mapping[str, Any]
) -> dict[Any, torch.Tensor]:
    """Map saved integer param ids to live Parameters by group order.

    Mirrors the mapping the native ``Optimizer.load_state_dict`` builds:
    ``saved_groups`` and live ``param_groups`` are zipped in order (never object
    identity), so a restored optimizer with differently-ordered groups still
    lands state on the right parameters.
    """
    id_map: dict[Any, torch.Tensor] = {}
    saved_groups = state_dict.get("param_groups") or []
    # strict=False mirrors the native loader, which zips groups in order and
    # truncates on length mismatch rather than raising.
    for saved_group, live_group in zip(saved_groups, optim.param_groups, strict=False):
        for saved_id, live in zip(
            saved_group.get("params", []), live_group["params"], strict=False
        ):
            id_map.setdefault(saved_id, live)
    return id_map


def _dtype_spec(value: Any) -> Any:
    """Record only dtypes, mirroring nested Mapping/list/tuple structure."""
    if isinstance(value, torch.Tensor):
        return value.dtype if value.is_floating_point() else None
    if isinstance(value, Mapping):
        return {key: _dtype_spec(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dtype_spec(item) for item in value]
    return None


def _collect_state_specs(
    state_dict: Mapping[str, Any]
) -> dict[Any, dict[Any, Any]]:
    saved_states = state_dict.get("state") or {}
    specs: dict[Any, dict[Any, Any]] = {}
    for saved_id, saved_state in saved_states.items():
        if not isinstance(saved_state, Mapping):
            continue
        per_key: dict[Any, Any] = {}
        for key, value in saved_state.items():
            if key == "step":
                # Parity with the native API: the step tensor policy (kept for
                # non-fused/non-capturable groups, fp32 otherwise) is unchanged
                # by preserve_dtype, and torch <= 2.15 already implements it.
                continue
            spec = _dtype_spec(value)
            if spec is not None:
                per_key[key] = spec
        if per_key:
            specs[saved_id] = per_key
    return specs


def _restore_value_dtype(live: Any, spec: Any) -> Any:
    if spec is None:
        return live
    if isinstance(spec, torch.dtype):
        if isinstance(live, torch.Tensor) and live.is_floating_point() and live.dtype != spec:
            # Device follows the original implementation's placement; only the
            # dtype is reverted. The supported same-precision and widening
            # round-trips are value-exact. A lossy saved-state -> lower-precision
            # parameter cast cannot recover information and is not a supported
            # numerical parity claim.
            return live.to(dtype=spec)
        return live
    if isinstance(spec, dict):
        if not isinstance(live, Mapping):
            return live
        rebuilt = {
            key: _restore_value_dtype(live[key], sub)
            for key, sub in spec.items()
            if key in live
        }
        try:
            return type(live)(rebuilt)
        except Exception:
            return rebuilt
    if isinstance(spec, (list, tuple)):
        if not isinstance(live, (list, tuple)) or len(live) != len(spec):
            return live
        rebuilt = [
            _restore_value_dtype(item, sub) for item, sub in zip(live, spec, strict=True)
        ]
        return type(live)(rebuilt)
    return live


def _restore_optimizer_state_dtypes(
    optim: torch.optim.Optimizer,
    id_map: Mapping[Any, torch.Tensor],
    specs: Mapping[Any, Mapping[Any, Any]],
) -> None:
    state = optim.state
    for saved_id, per_key in specs.items():
        param = id_map.get(saved_id)
        if param is None:
            continue
        live_state = state.get(param)
        if not live_state:
            continue
        for key, spec in per_key.items():
            if spec is None or key not in live_state:
                continue
            live_state[key] = _restore_value_dtype(live_state[key], spec)
