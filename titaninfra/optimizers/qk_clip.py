"""Optional post-step clipping using the legacy per-head weight-norm proxy.

The threshold applies to ||Wq||_F * ||Wk||_F / sqrt(width). This does
not measure attention scores. Native max-logit clipping belongs to the
attention implementation and must never be combined with this hook.
"""

import logging
import math
import re
from typing import NamedTuple

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Replicate, Shard

logger = logging.getLogger(__name__)


class _Pair(NamedTuple):
    q_name: str
    q: nn.Parameter
    k_name: str
    k: nn.Parameter
    mode: str
    width: int
    heads: int
    kv_heads: int


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(
            f"train.optimizer.muon_qk_clip_tau: {reason}. "
            "Set train.optimizer.muon_qk_clip_tau=None to disable the hook."
        )


def _mla_heads(q_rows, kv_rows, width, *, heads=None, rope=None, value=None):
    # Older standalone projections expose only the two row counts.
    choices = [
        q_rows // (width + r)
        for r in ((rope,) if rope is not None else (64, 128, 32))
        if r > 0 and q_rows > 0 and q_rows % (width + r) == 0
    ]
    valid = [
        h
        for h in choices
        if (heads is None or h == heads)
        and kv_rows % h == 0
        and kv_rows // h > width
        and (value is None or kv_rows // h == width + value)
    ]
    _require(len(valid) == 1, f"ambiguous or invalid MLA rows ({q_rows}, {kv_rows}) for NoPE width {width}")
    return valid[0]


def _find_qk_params(model_parts: list[nn.Module], head_dim: int = 128) -> list[_Pair]:
    """Bind to the owning module, even when multiple towers reuse a layer number."""
    pairs = []
    seen: dict[tuple[int, int], tuple[str, int, int, int]] = {}
    projections: set[int] = set()
    for part in model_parts:
        for path, module in part.named_modules():
            if not re.search(r"(?:^|\.)layers\.\d+(?:\.|$)", path):
                continue
            if hasattr(module, "wqkv"):
                q_key = k_key = "wqkv"
                mode = "fused"
            elif hasattr(module, "wq") and hasattr(module, "wk"):
                q_key, k_key, mode = "wq", "wk", "standard"
            elif hasattr(module, "wkv_b") or hasattr(getattr(module, "inner_attention", None), "wkv_b"):
                q_key = "wq_b" if hasattr(module, "wq_b") else "wq"
                if not hasattr(module, q_key):
                    # The inner MLA module owns only the KV up-projection.
                    continue
                k_key = "wkv_b" if hasattr(module, "wkv_b") else "inner_attention.wkv_b"
                mode = "mla"
            elif hasattr(module, "wq_b") and hasattr(module, "wkv"):
                # A shared KV projection has no separate per-head key rows.
                # Another valid layer must not hide this unsupported layout.
                _require(
                    not any(p.requires_grad for m in (module.wq_b, module.wkv) for p in m.parameters()),
                    f"no supported trainable Q/K pairs at {path} with a shared KV projection",
                )
                continue
            else:
                continue
            q = getattr(module.get_submodule(q_key), "weight", None)
            k = getattr(module.get_submodule(k_key), "weight", None)
            _require(isinstance(q, nn.Parameter) and isinstance(k, nn.Parameter), f"missing weights at {path}")
            if not q.requires_grad and not k.requires_grad:
                continue
            _require(q.requires_grad and k.requires_grad, f"partially frozen Q/K pair at {path}")
            _require(q.ndim == k.ndim == 2 and min(*q.shape, *k.shape) > 0, f"invalid projection at {path}")
            _require(q.device == k.device, f"Q/K device mismatch at {path}")
            _require(mode == "fused" or q is not k, f"aliased Q/K weights at {path}")
            for weight in (q, k):
                if isinstance(weight, DTensor):
                    _require(
                        all(type(p) is Replicate or (type(p) is Shard and p.dim in (0, 1)) for p in weight.placements),
                        f"unsupported Q/K placement {weight.placements} at {path}",
                    )
            spec = getattr(module, "config", None)
            width = getattr(module, "head_dim", getattr(spec, "head_dim", head_dim))
            heads = getattr(module, "n_heads", getattr(spec, "n_heads", None))
            kv_heads = getattr(module, "n_kv_heads", getattr(spec, "n_kv_heads", None))
            if mode == "mla":
                width = getattr(module, "qk_nope_head_dim", getattr(spec, "qk_nope_head_dim", head_dim))
            _require(type(width) is int and width > 0, f"invalid head width at {path}")
            for count in (heads, kv_heads):
                _require(count is None or (type(count) is int and count > 0), f"invalid head count at {path}")
            if mode == "mla":
                heads = kv_heads = _mla_heads(
                    q.shape[0],
                    k.shape[0],
                    width,
                    heads=heads,
                    rope=getattr(module, "qk_rope_head_dim", getattr(spec, "qk_rope_head_dim", None)),
                    value=getattr(module, "v_head_dim", getattr(spec, "v_head_dim", None)),
                )
            elif mode == "fused":
                ratio = getattr(module, "heads_per_kv", None)
                _require(type(ratio) is int and ratio > 0, f"unknown fused QKV packing at {path}")
                stride = width * (ratio + 2)
                _require(q.shape[0] % stride == 0, f"invalid grouped QKV width at {path}")
                groups = q.shape[0] // stride
                _require(
                    getattr(module, "r_dim", ratio + 2) == ratio + 2
                    and heads in (None, ratio * groups)
                    and kv_heads in (None, groups),
                    f"conflicting fused QKV packing at {path}",
                )
                kv_heads = groups
                heads = ratio * kv_heads
            else:
                if heads is None:
                    heads = q.shape[0] // width
                if kv_heads is None:
                    kv_heads = k.shape[0] // width
                _require(
                    heads > 0
                    and kv_heads > 0
                    and heads % kv_heads == 0
                    and k.shape[0] == kv_heads * width
                    and q.shape[0] in (heads * width, 2 * heads * width),
                    f"invalid Q/K rows or head grouping at {path}",
                )
                if q.shape[0] == 2 * heads * width:
                    mode = "gated"
                elif getattr(module, "wv", True) is None:
                    mode = "shared_kv"
            key = (id(q), id(k))
            layout = (mode, width, heads, kv_heads)
            if key in seen:
                # Wrappers and recurrent layers may expose one physical pair twice.
                _require(seen[key] == layout, f"conflicting Q/K layouts for shared weights at {path}")
                continue
            _require(projections.isdisjoint(key), f"overlapping Q/K pairs at {path}")
            projections.update(key)
            seen[key] = layout
            pairs.append(_Pair(f"{path}.{q_key}.weight", q, f"{path}.{k_key}.weight", k, *layout))
    return pairs


def _row_norms(weight):
    dtype = torch.float32 if weight.dtype in (torch.float16, torch.bfloat16) else weight.dtype
    norms = torch.linalg.vector_norm(weight, dim=1, dtype=dtype)
    # Only one scalar per row crosses the mesh. A storage shard may split a head.
    return norms.full_tensor() if isinstance(norms, DTensor) else norms


def _scale_rows(weight, scales):
    scales = scales.reshape(-1, 1).to(weight.dtype)
    if isinstance(weight, DTensor):
        mesh = weight.device_mesh
        placements = tuple(p if type(p) is Shard and p.dim == 0 else Replicate() for p in weight.placements)
        replicated = DTensor.from_local(scales, mesh, (Replicate(),) * mesh.ndim, run_check=False)
        scales = replicated.redistribute(placements=placements).to_local()
        weight = weight.to_local()
    weight.mul_(scales)


def _scales(gamma, width, stride, *, rotary=False):
    primary = gamma[:, None].expand(-1, width)
    if width == stride:
        return primary
    rest = gamma.square() if rotary else torch.ones_like(gamma)
    return torch.cat((primary, rest[:, None].expand(-1, stride - width)), dim=1)


def _clip_pair(pair: _Pair, tau: float) -> torch.Tensor:
    """Scale the weights in place and return the pre-clip scores."""
    _, q, _, k, mode, width, heads, groups = pair
    ratio = heads // groups
    if mode == "fused":
        # TorchTitan stores [KV group, queries..., key, value, head width].
        rows = _row_norms(q).view(groups, ratio + 2, width)
        q_norm = rows[:, :ratio].norm(dim=-1).reshape(-1)
        k_norm = rows[:, ratio].norm(dim=-1)
    else:
        q_norm = _row_norms(q).view(heads, -1)[:, :width].norm(dim=-1)
        k_norm = _row_norms(k).view(groups, -1)[:, :width].norm(dim=-1)
    scores = q_norm * k_norm.repeat_interleave(ratio) / math.sqrt(width)
    gamma = tau / scores.clamp_min(tau)
    # With shared keys apply the full scale to Q. V and gate rows stay unchanged.
    symmetric = ratio == 1 and mode != "shared_kv"
    q_scale = gamma.sqrt() if symmetric else gamma
    if mode == "fused":
        keys = q_scale if symmetric else torch.ones_like(k_norm)
        scales = torch.cat((q_scale.view(groups, ratio), keys[:, None], torch.ones_like(keys[:, None])), dim=1)
        _scale_rows(q, scales.unsqueeze(-1).expand(-1, -1, width))
    else:
        _scale_rows(q, _scales(q_scale, width, q.shape[0] // heads, rotary=mode == "mla"))
        if symmetric:
            _scale_rows(k, _scales(q_scale, width, k.shape[0] // groups))
    return scores


@torch.no_grad()
def _mla_clip_heads(q_data, k_data, head_dim, tau):
    heads = _mla_heads(q_data.shape[0], k_data.shape[0], head_dim)
    pair = _Pair("wq_b", q_data, "wkv_b", k_data, "mla", head_dim, heads, heads)
    return _qk_clip_step([pair], tau, head_dim)


@torch.no_grad()
def _qk_clip_step(qk_pairs: list[_Pair], tau: float, head_dim: int, *, collect_metrics: bool = True) -> int | None:
    """Always clip every local pair. Only scalar reporting requires a host read."""
    counts = [] if collect_metrics else None
    for pair in qk_pairs:
        scores = _clip_pair(pair, tau)
        if counts is not None:
            counts.append((scores > tau).sum())
    if counts is None:
        return None
    return int(torch.stack(counts).sum().item()) if counts else 0


def _local_pairs(optimizer, model_parts, tau, head_dim):
    _require(type(tau) in (int, float) and math.isfinite(tau) and tau > 0, "expected a finite positive threshold")
    _require(
        not any(hasattr(owner, "_qk_clip_state") for owner in (optimizer, *getattr(optimizer, "optimizers", ()))),
        "QK-Clip hook already registered",
    )
    # Check the bound attention before inspecting the projection shapes. The
    # model's own hook consumes these scores even if its list is still empty.
    for part in model_parts:
        for module in part.modules():
            if hasattr(module, "max_attention_logits_H"):
                from titaninfra.models.kimi_k2_7.qk_clip import QKClipFlexInnerAttention

                _require(not isinstance(module, QKClipFlexInnerAttention), "would duplicate native max-logit QK-Clip")
    pairs = _find_qk_params(model_parts, head_dim)
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    for pair in pairs:
        _require(id(pair.q) in owned and id(pair.k) in owned, f"optimizer does not own {pair.q_name} and {pair.k_name}")
    return pairs


def register_qk_clip_hook(
    optimizer,
    model_parts: list[nn.Module],
    tau: float,
    head_dim: int,
    *,
    parallelism_context=None,
    collect_metrics: bool = True,
    report_to_plugin: bool = True,
) -> None:
    """Bind once to the outer optimizer after validating all pipeline stages.

    Only completed container steps run this hook. DCP can initialize individual
    leaves with zero-LR steps, which must never modify projection weights.
    """
    if parallelism_context is not None and parallelism_context.pp_enabled:
        import torch.distributed as dist

        mesh = parallelism_context.get_mesh("pp")
        # Norm/head-only stages are legal. Reach consensus even if one stage
        # rejects its layout so peers don't start training with partial hooks.
        error = None
        try:
            pairs = _local_pairs(optimizer, model_parts, tau, head_dim)
        except Exception as exc:
            pairs, error = [], exc
        vote = torch.tensor([len(pairs), int(error is not None)], device=mesh.device_type)
        dist.all_reduce(vote, group=mesh.get_group())
        count, failures = vote.tolist()
        if error is not None:
            raise error
        _require(not failures, "another pipeline stage rejected Q/K clipping")
        _require(count > 0, "no supported trainable Q/K pairs found in the pipeline")
        if not pairs:
            return
    else:
        pairs = _local_pairs(optimizer, model_parts, tau, head_dim)
        _require(bool(pairs), "no supported trainable Q/K pairs found")
    # The attribute also guards against double registration when reporting is disabled.
    state = {"step": 0, "n_clipped": 0} if collect_metrics else None

    def _clip_hook(optimizer, args, kwargs):
        # RL has no scalar consumer for QK counts. Its only reader is the periodic log below.
        log_due = state is not None and (state["step"] + 1) % 100 == 0 and logger.isEnabledFor(logging.INFO)
        count = state is not None and (state.pop("requested", report_to_plugin) or log_due)
        n_clipped = _qk_clip_step(pairs, tau, head_dim, collect_metrics=count)
        if state is None:
            return
        state["step"] += 1
        state["n_clipped"] = n_clipped
        if log_due and n_clipped:
            logger.info("QK-Clip step %d: clipped %d heads (tau=%s)", state["step"], n_clipped, tau)

    optimizer.register_step_post_hook(_clip_hook)
    optimizer._qk_clip_state = state
    for leaf in getattr(optimizer, "optimizers", ()):
        # Reserve the leaves against a second installation without adding hooks.
        leaf._qk_clip_state = None
    logger.info("QK-Clip hook registered for %d Q/K pairs (tau=%s)", len(pairs), tau)
