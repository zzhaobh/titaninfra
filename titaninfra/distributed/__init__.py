"""Distributed-training helpers, including MoE-safe per-submodule compilation.

Training uses TorchTitan's activation rematerialization and named compile regions.
The standalone compile helper is independent of those recipe settings.
"""

from .compile import apply_compile_moe_safe

__all__ = ["apply_compile_moe_safe"]
