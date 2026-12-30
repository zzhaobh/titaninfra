# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve training and conversion against the same local model families."""

import importlib
import inspect
from types import ModuleType
from typing import TYPE_CHECKING

# Preserve imports used by private model families without registering the built-ins twice.
from titaninfra.models.moe_balance import MoEBalanceSpec as MoEBalanceSpec
from titaninfra.models.moe_balance import register_moe_balance as register_moe_balance

if TYPE_CHECKING:
    from torchtitan.models.base.model import BaseModel

# Explicit names let CLI and checkpoint tools discover available families
# without importing unrelated kernels or their optional dependencies.
_FAMILY_MODULES: tuple[str, ...] = (
    "deepseek_v3",
    "deepseek_v4",
    "flux",
    "gemma4",
    "gpt_oss",
    "inkling2",
    "inkling2_loop",
    "kimi_k2_7",
    "kimi_k3",
    "kimi_k3_1",
    "kimi_vl",
    "llama3",
    "muse_glimmer",
    "muse_glimmer1_5",
    "muse_spark",
    "qwen2_5",
    "qwen3",
    "qwen3_5",
    "qwen3_6",
    "qwen3_8",
    "qwen3_8_flash_next",
    "qwen4",
)
_SUPPORTED_FAMILIES: set[str] = set(_FAMILY_MODULES)


def register_family(family: str) -> None:
    """Add a model family to the TitanInfra-supported set."""
    _SUPPORTED_FAMILIES.add(family)


def is_supported(family: str) -> bool:
    """Return whether TitanInfra maintains this model family."""
    return family in _SUPPORTED_FAMILIES


def load_family_module(family: str) -> ModuleType:
    """Import only the selected local module. Preserve dependency failures."""
    if family not in _SUPPORTED_FAMILIES:
        raise ValueError(
            f"不支持的模型系列 '{family}' 不在 TitanInfra 维护列表中。\n"
            f"已注册系列：{sorted(_SUPPORTED_FAMILIES)}\n"
            f"请通过 register_family('{family}') 注册。"
        )

    try:
        return importlib.import_module(f"titaninfra.models.{family}")
    except ImportError as e:
        raise ImportError(
            f"无法加载 titaninfra.models.{family}：{e}\n"
            f"请检查模块是否存在。"
        ) from e


def load_model_spec(
    family: str,
    flavor: str,
    *,
    parallelism=None,
    attn_backend: str | None = None,
    seq_len: int | None = None,
) -> "BaseModel.Config":
    """Load a model config from a TitanInfra family.

    Forward topology, attention and context length to the family constructor
    when supported. It owns the flavor-specific context limit and rotary caches.
    """
    module = load_family_module(family)
    factory = getattr(module, "model_registry", None) or module.build_model_config
    base_flavor, _is_titaninfra = strip_titaninfra_suffix(flavor)

    requested = {"parallelism": parallelism}
    if attn_backend is not None:
        requested["attn_backend"] = attn_backend
    if seq_len is not None:
        requested["seq_len"] = seq_len
    parameters = inspect.signature(factory).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if not accepts_kwargs and "attn_backend" not in parameters and attn_backend not in (None, "flex"):
        raise ValueError(f"模型家族 {family} 不支持请求的 attn_backend={attn_backend!r}。")
    registry_kwargs = {
        name: value for name, value in requested.items() if accepts_kwargs or name in parameters
    }
    try:
        model_spec = factory(base_flavor, **registry_kwargs)
    except KeyError as e:
        configs_dict = getattr(module, "REGISTRY_FLAVORS", None) or getattr(module, f"{family}_configs", {})
        available = sorted(configs_dict.keys())
        raise KeyError(
            f"TitanInfra '{family}' 系列不支持 flavor '{flavor}'（base='{base_flavor}'），\n"
            f"可用版本：{available}"
        ) from e

    return model_spec


def strip_titaninfra_suffix(flavor: str) -> tuple[str, bool]:
    """Return (flavor_without_suffix, suffix_was_present)."""
    if flavor.endswith("_titaninfra"):
        return flavor.removesuffix("_titaninfra"), True
    return flavor, False


# Public API.
__all__ = [
    "register_family",
    "is_supported",
    "load_family_module",
    "load_model_spec",
    "strip_titaninfra_suffix",
]
