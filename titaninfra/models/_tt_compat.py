"""Compatibility helpers for TorchTitan model construction.

get_moe_model_nparams_and_flops adapts native parameter FLOPs to the legacy estimate.
make_token_dispatcher_config selects the upstream AllToAll and HybridEP
configs and TitanInfra's group-uniform DeepEP config before a complete
Trainer.Config exists for config-tree transforms.
"""

import torch.nn as nn
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder

from titaninfra.config._pipeline import validate_deepep_hidden_dim, validate_ep_backend


def _group_uniform_deepep_config(
    *,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    num_max_tokens_per_rank: int,
):
    """Build the DeepEP dispatcher config with a group-uniform layout stride.

    Upstream's dispatcher passes the local token count as DeepEP's per-rank
    layout stride, which requires every EP rank to hold the same number of
    tokens. TitanInfra's dispatcher keeps the stride at the configured
    (group-uniform) bound instead, which DeepEP v2 accepts as an upper bound
    and which needs no dummy tokens.
    """
    from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher

    return GroupUniformDeepEPTokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
    )


def make_token_dispatcher_config(
    *,
    num_experts: int,
    top_k: int,
    comm_backend: str,
    hidden_dim: int,
    num_max_tokens_per_rank: int | None = None,
    non_blocking_capacity_factor: float | None = None,
):
    """Build a token-dispatcher ``Config`` from titaninfra's ``ep_backend`` string.

    ``comm_backend`` maps to the three ``ModelConfig.ep_backend`` choices.

    - ``"standard"``: ``AllToAllTokenDispatcher`` — plain NCCL all-to-all,
      no RDMA/GIN hardware requirement. Default for EP>1 without DeepEP.
    - ``"deepep"``: ``GroupUniformDeepEPTokenDispatcher`` keeps DeepEP v2's
      ``ElasticBuffer`` stride constant across ranks. Requires NCCL GIN hardware and
      ``num_max_tokens_per_rank`` (hard per-rank buffer-size bound; the
      caller must compute it from the actual training topology — model
      construction time does not know batch size/seq_len, so callers at
      that layer must pass a value computed elsewhere, or this raises).
    - ``"hybridep"``: ``HybridEPTokenDispatcher`` — same buffer-sizing
      requirement as DeepEP, plus the optional
      ``non_blocking_capacity_factor`` knob.

    DeepEP and HybridEP additionally require the model hidden dimension to be
    a multiple of 256 (``combine.cuh`` / ``hybrid_combine.cuh`` static assert);
    disallowed sizes raise ``ValueError`` before buffer construction.

    Raises ``ValueError`` for an unrecognized ``comm_backend`` string (no
    silent fallback to a different backend — a typo must not quietly
    degrade a training run's communication pattern).
    """
    from torchtitan.models.common.moe.token_dispatcher import (
        AllToAllTokenDispatcher,
        HybridEPTokenDispatcher,
    )

    if comm_backend == "standard":
        return AllToAllTokenDispatcher.Config(num_experts=num_experts, top_k=top_k)
    if comm_backend == "deepep":
        validate_deepep_hidden_dim(hidden_dim, comm_backend)
        if num_max_tokens_per_rank is None:
            raise ValueError(
                "ep_backend='deepep' requires num_max_tokens_per_rank (DeepEP "
                "preallocates its communication buffer at construction time). "
                "This must be computed from the actual training topology "
                "(local_batch_size * seq_len, or tighter with CP/TP division) "
                "and threaded through by the caller — model-definition time "
                "alone cannot know it."
            )
        return _group_uniform_deepep_config(
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
        )
    if comm_backend == "hybridep":
        validate_deepep_hidden_dim(hidden_dim, comm_backend)
        if num_max_tokens_per_rank is None:
            raise ValueError(
                "ep_backend='hybridep' requires num_max_tokens_per_rank for "
                "the same reason as 'deepep' (see that branch's error)."
            )
        return HybridEPTokenDispatcher.Config(
            num_experts=num_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
        )
    raise ValueError(
        f"Unknown comm_backend={comm_backend!r}; expected one of "
        "'standard', 'deepep', 'hybridep' (ModelConfig.ep_backend's Literal "
        "values)."
    )


def validate_expert_dispatchers(
    model_spec: Module.Config, backend: str, *, ep: int | None, tp: int, capacity: int
) -> None:
    """Check every MoE branch, including ones outside the decoder's main layer list."""
    from torchtitan.models.common.moe import MoE
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher, HybridEPTokenDispatcher

    expected: type
    if backend == "standard":
        expected = AllToAllTokenDispatcher.Config
    elif backend == "deepep":
        from titaninfra.models._deepep_group_uniform import GroupUniformDeepEPTokenDispatcher

        expected = GroupUniformDeepEPTokenDispatcher.Config
    elif backend == "hybridep":
        expected = HybridEPTokenDispatcher.Config
    else:
        raise ValueError(f"Unknown model.ep_backend={backend!r}")

    # Match torchtitan.config.validation.validate_model_training_config.
    if ep is not None:
        validate_ep_backend(ep, backend)
    decoder_ep = ep if isinstance(model_spec, Decoder.Config) else None
    if decoder_ep is not None and decoder_ep < tp:
        raise ValueError(f"MoE decoders require model.ep={ep} >= model.tp={tp}. Reduce model.tp or increase model.ep.")
    for path, moe, _, _ in model_spec.traverse(MoE.Config):
        if decoder_ep is not None and moe.num_experts % decoder_ep:
            raise ValueError(
                f"{path}.num_experts={moe.num_experts} must be divisible by model.ep={ep}. "
                "Choose an expert parallel degree that divides the expert count."
            )
        dispatcher = getattr(moe.routed_experts, "token_dispatcher", None)
        if not isinstance(dispatcher, expected):
            raise ValueError(
                f"model.ep_backend={backend!r} requires {expected.__qualname__} at "
                f"{path}.routed_experts.token_dispatcher, got {type(dispatcher).__qualname__}. "
                "Rebuild the model spec with the requested backend."
            )
        if backend != "standard" and (
            dispatcher.hidden_dim != moe.routed_experts.w13.in_features
            or dispatcher.num_max_tokens_per_rank != capacity
        ):
            raise ValueError(
                f"model.ep_backend={backend!r} at {path} requires hidden_dim={moe.routed_experts.w13.in_features} "
                f"and num_max_tokens_per_rank={capacity}. Rebuild the model spec for the selected batch layout."
            )


def get_moe_model_nparams_and_flops(
    model_config: Decoder.Config,
    model: nn.Module,
    n_heads: int,
    head_dims: int,
    seq_len: int,
) -> tuple[int, int]:
    """Return unique parameters and the legacy full-context FLOP estimate.

    Use native parameter ownership for tied heads and each routed branch's
    top-k fraction. Vision work depends on the supplied images and is excluded
    from this text estimate. Packed training uses build_flops_estimator instead.
    """
    from torchtitan.models.common.flops import active_parameter_flops_per_token

    nparams = sum(param.numel() for param in model.parameters())
    parameter_flops = active_parameter_flops_per_token(
        model, excluded_submodules=(getattr(model, "vision_encoder", None),)
    )
    # Legacy hybrid decoders left attention unset on linear layers. Newer
    # decoders expose a kernel contract even for sliding attention and GDN.
    full_layers = 0
    for layer in model_config.layers:
        attention = getattr(layer, "attention", None)
        if attention is None:
            continue
        inner = getattr(attention, "inner_attention", None)
        if getattr(inner, "is_full_attention", True):
            full_layers += 1
    return nparams, parameter_flops + 6 * full_layers * n_heads * head_dims * seq_len


def resolve_max_context_length(config) -> int:
    """Prefer the decoder's declared context over legacy per-layer RoPE bounds."""
    for field in ("max_context_length", "max_seq_len"):
        length = getattr(config, field, None)
        if length is not None:
            return length
    for field in ("first_full_attention", "first_attention"):
        rope = getattr(getattr(config, field, None), "rope", None)
        if rope is not None:
            return rope.max_context_length
    raise ValueError(
        f"Cannot resolve max_context_length for {type(config).__name__}: "
        "no top-level context length and no layer carries attention.rope."
    )
