"""Convert typed RL callbacks to the paths consumed by remote rollout workers."""

from __future__ import annotations

import re
import sys
from inspect import CO_ASYNC_GENERATOR, CO_COROUTINE, CO_GENERATOR, CO_ITERABLE_COROUTINE, CO_VARARGS, getattr_static
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, Annotated

from pydantic import BeforeValidator

_TRUSTED_IMPORT_PATH = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    r":[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)


def _accepts_pair(fn: FunctionType) -> bool:
    """Check the worker's two positional arguments without evaluating annotations or signature hooks."""
    code = fn.__code__
    positional = code.co_argcount
    if positional - len(fn.__defaults__ or ()) > 2 or (positional < 2 and not code.co_flags & CO_VARARGS):
        return False
    keyword_only = code.co_varnames[positional : positional + code.co_kwonlyargcount]
    return all(name in (fn.__kwdefaults__ or {}) for name in keyword_only)


def _function_path(value: object) -> str:
    """Inspect only already loaded definitions. Leave string resolution to the worker."""
    if isinstance(value, str):
        return value
    if type(value) is not FunctionType:
        raise ValueError("expected a trusted 'module:attr' path or an importable Python function")
    module_name, qualname = value.__module__, value.__qualname__
    if (
        not isinstance(module_name, str)
        or module_name in {"__main__", "__mp_main__"}
        or value.__closure__
        or value.__code__.co_qualname != qualname
        or not _TRUSTED_IMPORT_PATH.fullmatch(f"{module_name}:{qualname}")
    ):
        raise ValueError("use an importable function or static method outside __main__, without lambdas or closures")

    # An alias at the call site is harmless. A stale binding in the defining
    # module would select another function when the worker follows the path.
    module = sys.modules.get(module_name)
    spec = getattr_static(module, "__spec__", None)
    if not isinstance(module, ModuleType) or spec is None or spec.name != module_name or spec.loader is None:
        raise ValueError(f"function module {module_name!r} must be importable in a fresh worker")
    target = module
    for part in qualname.split("."):
        target = getattr_static(target, part, None)
    if "." in qualname:
        if type(target) is not staticmethod:
            raise ValueError(f"{module_name}:{qualname} must be a static method or a module-level function")
        target = target.__func__
    if target is not value:
        raise ValueError(f"{module_name}:{qualname} must resolve to the supplied function")
    if not _accepts_pair(value):
        raise ValueError(f"{module_name}:{qualname} must accept two positional arguments")

    # Gym task pairs and historical manifests bind the public package path.
    # Use its declared exports independently of which lazy attributes ran.
    if module_name in {"titaninfra.rl.gym.scoring", "titaninfra.rl.gym.image_qa"}:
        gym = sys.modules.get("titaninfra.rl.gym")
        if qualname in getattr_static(gym, "__all__", ()):
            if getattr_static(gym, qualname, value) is not value:
                raise ValueError(f"titaninfra.rl.gym:{qualname} must resolve to the supplied function")
            module_name = "titaninfra.rl.gym"
    return f"{module_name}:{qualname}"


def _rollout_or_reward_path(value: object) -> str:
    """Rollouts and message rewards can return awaitables, including generator-based coroutines."""
    path = _function_path(value)
    if type(value) is FunctionType:
        flags = value.__code__.co_flags
        if flags & CO_ASYNC_GENERATOR or (flags & CO_GENERATOR and not flags & CO_ITERABLE_COROUTINE):
            raise ValueError(f"{path} must return a result or awaitable, not a generator")
    return path


def _reward_term_path(value: object) -> str:
    """Both composite scorers consume their term results immediately."""
    path = _function_path(value)
    if type(value) is FunctionType and value.__code__.co_flags & (CO_COROUTINE | CO_GENERATOR | CO_ASYNC_GENERATOR):
        raise ValueError(f"{path} must return composite reward term results synchronously")
    return path


def _vector_factory_path(value: object) -> str:
    """The bound actor constructs one engine synchronously from (device, capacity)."""
    path = _function_path(value)
    if path.partition(":")[0] in {"__main__", "__mp_main__"}:
        raise ValueError("environment.factory needs an importable module outside the launching process")
    if type(value) is FunctionType and value.__code__.co_flags & (CO_COROUTINE | CO_GENERATOR | CO_ASYNC_GENERATOR):
        raise ValueError("environment.factory must return a VectorEnv synchronously")
    return path


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    from titaninfra.rl.environments.function import RewardFn, RolloutFn
    from titaninfra.rl.environments.message import RewardFn as MessageRewardFn
    from titaninfra.rl.environments.vector import VectorEnv
    from titaninfra.rl.types import Rollout, RubricOutput

    RolloutReference = str | RolloutFn
    RewardReference = str | RewardFn | MessageRewardFn
    RewardTermReference = str | RewardFn
    GroupRewardReference = str | Callable[[Any, Sequence[Rollout]], Sequence[float | RubricOutput | None]]
    VectorFactoryReference = str | Callable[[str, int], VectorEnv]
else:
    # Pydantic stores a string even in memory. JSON schema, copies, checkpoint
    # identities and worker payloads never depend on Python callable objects.
    RolloutReference = RewardReference = Annotated[str, BeforeValidator(_rollout_or_reward_path)]
    RewardTermReference = GroupRewardReference = Annotated[str, BeforeValidator(_reward_term_path)]
    VectorFactoryReference = Annotated[str, BeforeValidator(_vector_factory_path)]
