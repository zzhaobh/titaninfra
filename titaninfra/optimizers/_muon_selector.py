"""Frozen MuonAdamW parameter selection for historical runs and migration comparisons."""

from collections.abc import Sequence

from torch import Tensor

# Embedding, lm_head (output), and MoE gate are 2D but should NOT use Muon:
# - Embedding/lm_head: lookup tables, not linear transformations
# - MoE gate: low-dim router, orthogonalization may disrupt softmax routing
#   (KellerJordan small-model finding). BUT Moonlight (arXiv 2502.16982) shows
#   router-under-Muon has higher SVD-entropy → benefits MoE at 16B+ scale.
#   Controlled by the `muon_include_router` flag — when True, "gate" is dropped
#   from the exclude set so the router goes to Muon.
_MUON_EXCLUDE_PATTERNS = ("tok_embeddings", "embed_tokens", "output", "lm_head", "gate")
_ROUTER_PATTERN = "gate"


def _muon_exclude_patterns(include_router: bool) -> tuple[str, ...]:
    """Exclude patterns for Muon, optionally letting the MoE router through."""
    if include_router:
        return tuple(p for p in _MUON_EXCLUDE_PATTERNS if p != _ROUTER_PATTERN)
    return _MUON_EXCLUDE_PATTERNS


# 3D MoE expert weight patterns eligible for batched Muon Newton-Schulz.
_EXPERT_PARAM_PATTERNS = ("experts.w1", "experts.w2", "experts.w3")


def _is_expert_param(name: str) -> bool:
    """Check if param name matches a 3D MoE expert weight pattern."""
    return any(pat in name for pat in _EXPERT_PARAM_PATTERNS)


def _uses_muon(name: str, param: Tensor, min_ndim_size: int, exclude_patterns: Sequence[str]) -> bool:
    if param.ndim == 2:
        return param.numel() >= min_ndim_size and not any(pattern in name for pattern in exclude_patterns)
    if param.ndim == 3:
        return param.numel() >= min_ndim_size and _is_expert_param(name)
    return (
        param.ndim == 4
        and name.endswith("routed_experts.w13.weight")
        and param.shape[1] == 2
        and param.numel() >= min_ndim_size
    )
