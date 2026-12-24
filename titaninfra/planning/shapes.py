"""Static decoder geometry and physical parameter layouts, without building a model."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

from titaninfra.config._decoder import DecoderShape, decoder_shape
from titaninfra.config._inkling2 import MODEL_FLAVORS
from titaninfra.config._pipeline import (
    resolve_dp_degree,
    validate_deepep_hidden_dim,
    validate_ep_backend,
    validate_inkling2_parallelism,
    validate_pipeline_stages,
)

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig
    from titaninfra.config._inkling2 import _Shape

type _Dims = tuple[int, ...]
type _Ranges = tuple[tuple[int, int], ...]
type _Inventory = dict[str, tuple[_Dims, str]]


class ParameterLayout(NamedTuple):
    """Physical FQNs sharing shape and placements, in one DP replica.

    Each range is half open in global coordinates, indexed by dp_shard rank.
    Stacked linears may additionally shard dimension -2. Unlisted dimensions
    stay whole. muon_matrix_shape is the required *compute* unit for a Mini
    candidate. Its leading axes index separate matrices, including gate/up.
    Dense owners must gather the entire matrix before Newton–Schulz.
    """

    names: tuple[str, ...]
    shape: _Dims
    first_axis: _Ranges
    matrix_rows: _Ranges
    muon_matrix_shape: _Dims

    def local_shape(self, rank: int) -> _Dims:
        start, stop = self.first_axis[rank]
        dims = [stop - start, *self.shape[1:]]
        if self.matrix_rows:
            start, stop = self.matrix_rows[rank]
            dims[-2] = stop - start
        return tuple(dims)


@dataclass(frozen=True, slots=True)
class ShapeReport:
    """Parameter counts include frozen weights and exclude padding and buffers.

    Local counts follow dp_shard order and repeat in every replica. An empty
    tuple means the placement is unknown. experts_per_rank is the number of
    experts a dispatcher serves after EDP all-gather, before routing top_k.
    """

    global_parameters: int | None = None
    local_parameters: _Dims = ()
    global_vision_parameters: int | None = None
    local_vision_parameters: _Dims = ()
    num_layers: int | None = None
    effective_layers: int | None = None
    hidden_size: int | None = None
    num_heads: int | None = None
    num_kv_heads: int | None = None
    head_dim: int | None = None
    num_experts: int | None = None
    experts_per_rank: int | None = None
    top_k: int | None = None
    tied_embeddings: bool | None = None
    aliases: tuple[tuple[str, str], ...] = ()
    layouts: tuple[ParameterLayout, ...] = ()
    pending: tuple[str, ...] = ()


# Role names are also consumed by the Mini DistMuon meta inventory.
_DENSE = "dist_muon_dense_candidate"
_EXPERT = "dist_muon_routed_expert_candidate"
_QUERY = "adamw_pending_small_matrix_storage_validation"
_ADAMW = "adamw_existing"
_VISION = "adamw_vision_inactive_for_text_only"


def mini_language_inventory() -> _Inventory:
    """Return a fresh copy of the Mini text shapes and first-stage optimizer roles."""
    return _inkling_language(MODEL_FLAVORS["Mini"])


def _inkling_language(s: _Shape) -> _Inventory:
    d, h, e, f = s.dim, s.num_heads, s.num_experts, s.expert_hidden_dim
    q, kv = h * s.head_dim, s.num_kv_heads * s.head_dim
    kernel = 4  # inkling2_loop.flavors._CONV_KERNEL
    weights: _Inventory = {
        "tok_embeddings.weight": ((s.vocab_size, d), _ADAMW),
        "lm_head.weight": ((s.output_vocab_size, d), _ADAMW),
        "embed_norm.weight": ((d,), _ADAMW),
        "norm.weight": ((d,), _ADAMW),
        "final_query": ((d,), _ADAMW),
        "message_query": ((s.loop.end - s.loop.start, 4, d), _ADAMW),
    }
    for i in range(s.num_layers):
        full = (i + 1) % s.full_attention_every == 0
        block: _Inventory = {
            "attention.wq.weight": ((q, d), _DENSE),
            "attention.wk.weight": ((kv, d), _DENSE),
            "attention.wv.weight": ((kv, d), _DENSE),
            "attention.wo.weight": ((d, q), _DENSE),
            "attention.wr.weight": ((h * s.d_rel, d), _DENSE),
            "attention.wsink.weight": ((h, d), _DENSE),
            "attention.wgate.weight": ((q, d), _ADAMW),
            "attention.q_scale": ((h, s.head_dim), _ADAMW),
            "attention.rel_scale": ((h, s.d_rel), _ADAMW),
            "attention.rel_proj": ((s.d_rel, s.rel_extent if full else s.sliding_window), _DENSE),
            "attention_norm.weight": ((d,), _ADAMW),
            "ffn_norm.weight": ((d,), _ADAMW),
            "mlp_query": ((d,), _ADAMW),
            "attention_conv": ((d, 1, kernel), _ADAMW),
            "ffn_conv": ((d, 1, kernel), _ADAMW),
            "feed_forward.router.gate.weight": ((e, d), _ADAMW),
            "feed_forward.routed_experts.w13.weight": ((e, 2, f, d), _EXPERT),
            "feed_forward.routed_experts.w2.weight": ((e, d, f), _EXPERT),
        }
        for key in ("k", "v"):
            block[f"attention.{key}_conv_weight"] = ((kernel, kv), _DENSE) if full else ((kv, 1, kernel), _ADAMW)
            if full:
                block[f"attention.w{key}_taps.weight"] = ((s.num_kv_heads * kernel, d), _DENSE)
                block[f"{key}_norm.weight"] = ((d,), _ADAMW)
        if i:
            block["attn_query"] = ((3, d), _QUERY) if full else ((d,), _ADAMW)
        if s.loop.start <= i < s.loop.end:
            for branch in ("q", "k", "v", "mlp"):
                prefix = f"message_gates.{branch}"
                block[f"{prefix}.down_proj.weight"] = ((s.message_gate_rank, 2 * d), _ADAMW)
                for gate in ("forget_gate_proj", "message_gate_proj"):
                    block[f"{prefix}.{gate}.weight"] = ((d, s.message_gate_rank), _ADAMW)
        weights.update((f"layers.{i}.{name}", spec) for name, spec in block.items())
    return weights


def _inkling_vision(text_dim: int, *, debug: bool) -> _Inventory:
    # inkling2_loop.vision_encoder.vision_config uses 20x20 RGB patches,
    # a 32x32 position grid and a bias-free 2x2 patch merger.
    d, depth = (64, 2) if debug else (1024, 23)
    dims: dict[str, _Dims] = {
        "class_embedding": (d,),
        "cls_position_embedding": (d,),
        "position_embedding": (32**2, d),
        "patch_embed.weight": (d, 20 * 20 * 3),
        "pre_layernorm.weight": (d,),
        "pre_layernorm.bias": (d,),
        "merger.linear_fc1.weight": (4 * d, 4 * d),
        "merger.linear_fc2.weight": (text_dim, 4 * d),
    }
    for i in range(depth):
        prefix = f"layers.{i}."
        for j in (1, 2):
            dims[prefix + f"lambda_{j}"] = (d,)
            dims[prefix + f"norm{j}.weight"] = (d,)
            dims[prefix + f"norm{j}.bias"] = (d,)
        for key in ("wq", "wk", "wv", "proj"):
            dims[prefix + f"attn.{key}.weight"] = (d, d)
            dims[prefix + f"attn.{key}.bias"] = (d,)
        dims[prefix + "mlp.linear_fc1.weight"] = (4 * d, d)
        dims[prefix + "mlp.linear_fc1.bias"] = (4 * d,)
        dims[prefix + "mlp.linear_fc2.weight"] = (d, 4 * d)
        dims[prefix + "mlp.linear_fc2.bias"] = (d,)
    return {f"vision_encoder.{name}": (shape, _VISION) for name, shape in dims.items()}


def _qwen3_inventory(s: DecoderShape, vocab: int) -> _Inventory:
    # TorchTitan 0.5 make_gqa_config and make_ffn_config fuse QKV and gate/up.
    assert s.head_dim is not None and s.kv_heads is not None
    d, h, f, e = s.dim, s.head_dim, s.ffn, s.experts
    weights: _Inventory = {"tok_embeddings.weight": ((vocab, d), "dense"), "norm.weight": ((d,), "dense")}
    if not s.tied:
        weights["lm_head.weight"] = ((vocab, d), "dense")
    block: _Inventory = {
        "attention.qkv_linear.wqkv.weight": (((s.heads + 2 * s.kv_heads) * h, d), "dense"),
        "attention.wo.weight": ((d, s.heads * h), "dense"),
        "attention.q_norm.weight": ((h,), "dense"),
        "attention.k_norm.weight": ((h,), "dense"),
        "attention_norm.weight": ((d,), "dense"),
        "ffn_norm.weight": ((d,), "dense"),
    }
    if e:
        block["feed_forward.router.gate.weight"] = ((e, d), "dense")
        block["feed_forward.routed_experts.w13.weight"] = ((e, 2, f, d), "expert")
        block["feed_forward.routed_experts.w2.weight"] = ((e, d, f), "expert")
    else:
        block["feed_forward.w13.weight"] = ((2, f, d), "stacked")
        block["feed_forward.w2.weight"] = ((d, f), "dense")
    for i in range(s.layers):
        weights.update((f"layers.{i}.{name}", spec) for name, spec in block.items())
    return weights


def _chunk(size: int, parts: int, rank: int, *, offset: int = 0) -> tuple[int, int]:
    """Match torch.chunk plus empty shards, including truncated final offsets."""
    width = (size + parts - 1) // parts
    return offset + min(size, rank * width), offset + min(size, (rank + 1) * width)


def _layout(names: list[str], shape: _Dims, role: str, shard: int, ep: int) -> ParameterLayout:
    # TorchTitan 0.5 distributed.fsdp.apply_fsdp_to_decoder. EP runs first,
    # then FSDP shards the local expert block on the orthogonal EDP axis.
    rows: _Ranges = ()
    if role in (_EXPERT, "expert"):
        per_ep = shape[0] // ep
        edp = shard // ep
        if shard > shape[0]:
            first = tuple(_chunk(shape[0], ep, rank % ep) for rank in range(shard))
            rows = tuple(_chunk(shape[-2], edp, rank // ep) for rank in range(shard))
        else:
            first = tuple(_chunk(per_ep, edp, rank // ep, offset=(rank % ep) * per_ep) for rank in range(shard))
    elif role == "stacked":
        first = ((0, shape[0]),) * shard
        rows = tuple(_chunk(shape[-2], shard, rank) for rank in range(shard))
    else:
        first = tuple(_chunk(shape[0], shard, rank) for rank in range(shard))
    matrix = shape[-2:] if role in (_DENSE, _EXPERT) else ()
    return ParameterLayout(tuple(names), shape, first, rows, matrix)


def _trace(report: ShapeReport, inventory: _Inventory, shard: int, ep: int) -> ShapeReport:
    groups: dict[tuple[_Dims, str], list[str]] = {}
    for name, spec in inventory.items():
        groups.setdefault(spec, []).append(name)
    local = [0] * shard
    vision = [0] * shard
    layouts = []
    total = 0
    for (shape, role), names in groups.items():
        layout = _layout(names, shape, role, shard, ep)
        layouts.append(layout)
        total += prod(shape) * len(names)
        for rank in range(shard):
            count = prod(layout.local_shape(rank)) * len(names)
            local[rank] += count
            if role == _VISION:
                vision[rank] += count
    return replace(
        report,
        global_parameters=total,
        local_parameters=tuple(local),
        global_vision_parameters=sum(vision),
        local_vision_parameters=tuple(vision),
        layouts=tuple(layouts),
    )


def inspect_shapes(model: ModelConfig, *, dp_shard: int, layouts: bool = True) -> ShapeReport:
    """Check one proposed shard degree. Geometry alone needs no parameter inventory."""
    if type(dp_shard) is not int or dp_shard < 1:
        raise ValueError(f"model.dp_shard={dp_shard!r} is unresolved. Supply the positive trainer shard size.")
    world = dp_shard * model.dp_replicate * model.cp * model.tp * model.pp
    resolve_dp_degree(model, world, source="proposed trainer ranks")
    validate_ep_backend(model.ep, model.ep_backend)
    family = model.family
    flavor = model.flavor.removesuffix("_titaninfra")
    mini = MODEL_FLAVORS.get(flavor) if family == "inkling2_loop" else None
    extra_layers = 0
    s = decoder_shape(model)
    if mini is not None:
        validate_inkling2_parallelism(
            tp=model.tp, cp=model.cp, pp=model.pp, ep=model.ep, dp_shard=dp_shard, num_experts=mini.num_experts
        )
        extra_layers = (mini.loop.end - mini.loop.start) * (mini.loop.passes - 1)
    if s is None:
        return ShapeReport(pending=(f"model.name={model.name!r} needs registered decoder dimensions and shard rules.",))

    # Qwen3 uses fused KV groups. Local Qwen3.5 reshapes the sharded K/V
    # projections into complete heads in local_head_split. MLA has no GQA split.
    for field, heads in (("num_heads", s.heads), ("num_kv_heads", s.kv_heads)):
        if heads is not None and heads % model.tp:
            raise ValueError(
                f"model.tp={model.tp} must divide {field}={heads} for model.name={model.name!r}. "
                "Choose a common head divisor or set model.tp=1."
            )
    if s.experts and model.ep < model.tp:
        raise ValueError(f"MoE requires model.ep={model.ep} >= model.tp={model.tp}. Reduce model.tp to 1.")
    if s.experts % model.ep:
        raise ValueError(
            f"model.ep={model.ep} must divide num_experts={s.experts} for model.name={model.name!r}. "
            "Choose a divisor of both the expert count and the trainer shard group."
        )
    if model.moe_top_k is not None and model.moe_top_k > s.experts:
        raise ValueError(f"model.moe_top_k={model.moe_top_k} exceeds num_experts={s.experts}. Omit model.moe_top_k.")
    if model.ep_backend != "standard":
        validate_deepep_hidden_dim(s.dim, model.ep_backend)
    validate_pipeline_stages(model, SimpleNamespace(enable_weight_tying=s.tied, layers=range(s.layers)))
    report = ShapeReport(
        num_layers=s.layers,
        effective_layers=s.layers + extra_layers,
        hidden_size=s.dim,
        num_heads=s.heads,
        num_kv_heads=s.kv_heads,
        head_dim=s.head_dim,
        num_experts=s.experts,
        experts_per_rank=s.experts // model.ep,
        top_k=model.moe_top_k or s.top_k,
        tied_embeddings=s.tied,
        aliases=(("lm_head.weight", "tok_embeddings.weight"),) if s.tied else (),
    )
    if not layouts:
        return report
    if model.lora_rank is not None:
        return replace(report, pending=("model.lora_rank needs resolved adapter targets and parameter shapes.",))
    if mini is not None:
        inventory = _inkling_language(mini) | _inkling_vision(mini.dim, debug=flavor != "Mini")
    elif family == "qwen3" and model.tp == model.cp == model.pp == 1:
        inventory = _qwen3_inventory(s, vocab=2048 if flavor.startswith("debugmodel") else 151936)
    else:
        return replace(
            report,
            pending=(
                f"model.name={model.name!r} with model.tp={model.tp}, model.cp={model.cp}, model.pp={model.pp} "
                "needs the physical parameter layouts for this mesh.",
            ),
        )
    return _trace(report, inventory, dp_shard, model.ep)
