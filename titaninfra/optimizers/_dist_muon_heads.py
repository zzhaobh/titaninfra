"""Logical attention projections before storage sharding or NS scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from operator import attrgetter
from typing import TYPE_CHECKING

from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torchtitan.distributed.flex_shard import BlockShard

if TYPE_CHECKING:
    from torchtitan.models.common.attention import Attention


@dataclass(frozen=True, slots=True)
class HeadBlocks:
    """One repeated row pattern, including interleaved projections of unequal widths."""

    count: int
    widths: tuple[int, ...]
    columns: int

    def __post_init__(self):
        if not self.widths or any(type(n) is not int or n < 1 for n in (self.count, self.columns, *self.widths)):
            raise ValueError("Muon requires positive head counts and projection widths")

    @property
    def shape(self) -> tuple[int, int]:
        return self.count * sum(self.widths), self.columns

    def views(self, matrix: Tensor) -> tuple[Tensor, ...]:
        """Take views of an entire local or owned weight. Never infer counts from a shard."""
        if isinstance(matrix, DTensor) or tuple(matrix.shape) != self.shape:
            raise ValueError(f"Expected complete logical heads in matrix {self.shape}")
        return matrix.unflatten(0, (self.count, sum(self.widths))).split(self.widths, dim=1)

    def block_shard(self) -> BlockShard:
        """Native FlexShard plan for row-split projections, including heterogeneous MLA heads."""
        return BlockShard(dim=0, block_sizes=self.widths)


def _axis(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"Invalid attention {name}")
    return value


def declared_head_blocks(attention: nn.Module | Attention.Config) -> dict[str, HeadBlocks]:
    """Resolve the same axes from a factory config and from its physical parameters.

    Block order is the order of rows in storage. Frozen weights retain their
    geometry here. The optimizer's ownership plan decides which weights to update.
    """
    heads = _axis(getattr(attention, "n_heads", None), "head count")
    width = getattr(attention, "head_dim", None)
    blocks: dict[str, HeadBlocks] = {}
    owners: dict[int, HeadBlocks] = {}

    def add(path: str, count: int, *widths: int, columns: int | None = None) -> None:
        try:
            projection = attrgetter(path)(attention)
        except AttributeError as error:
            raise ValueError(f"Missing declared projection {path!r}") from error
        if projection is None:
            raise ValueError(f"Missing declared projection {path!r}")
        # Absorbed KV weights may have no linear forward. In that case the
        # latent axis is supplied by the attention declaration.
        inputs = getattr(projection, "in_features", columns)
        spec = HeadBlocks(count, widths, columns if columns is not None else inputs)
        if (
            getattr(projection, "num_linears", 1) != 1
            or inputs != spec.columns
            or getattr(projection, "out_features", spec.shape[0]) != spec.shape[0]
        ):
            raise ValueError(f"Invalid {path} head boundaries, expected {spec.shape}")
        if isinstance(attention, nn.Module):
            weight = getattr(projection, "weight", None)
            if not isinstance(weight, nn.Parameter) or tuple(weight.shape) != spec.shape:
                raise ValueError(f"Invalid {path} head boundaries, expected {spec.shape}")
            if owners.setdefault(id(weight), spec) != spec:
                raise ValueError(f"Shared weight {path} has incompatible head boundaries")
        blocks[f"{path}.weight"] = spec

    if hasattr(attention, "wkv_a"):
        # A latent and its shared RoPE key occur once per layer. The query
        # can be a direct projection or the second factor of a latent query.
        nonrope = _axis(getattr(attention, "qk_nope_head_dim", None), "non-RoPE width")
        rope = _axis(getattr(attention, "qk_rope_head_dim", None), "RoPE width")
        latent = _axis(getattr(attention, "kv_lora_rank", None), "KV latent width")
        value = _axis(getattr(attention, "v_head_dim", None), "value width")
        inner = getattr(attention, "inner_attention", None)
        if getattr(inner, "packed_kv_head_dim", nonrope + value) != nonrope + value:
            raise ValueError("Invalid packed MLA key/value head boundaries")
        query = "wq" if getattr(attention, "wq", None) is not None else "wq_b"
        if query == "wq" and getattr(attention, "wq_b", None) is not None:
            raise ValueError("Ambiguous direct and latent MLA query projections")
        down = getattr(attention, "wq_a", None)
        add(query, heads, nonrope, rope, columns=getattr(down, "out_features", None))
        add("wkv_a", 1, latent, rope, columns=getattr(attention, "dim", None))
        kv_path = "wkv_b" if getattr(attention, "wkv_b", None) is not None else "inner_attention.wkv_b"
        add(kv_path, heads, nonrope, value, columns=latent)
        if getattr(attention, "gate", None) is not None:
            add("gate", heads, value, columns=blocks["wkv_a.weight"].columns)
    elif hasattr(attention, "wkv") and hasattr(attention, "wo_a"):
        groups = _axis(getattr(attention, "n_groups", None), "output group count")
        width = _axis(width, "head width")
        if heads % groups:
            raise ValueError("Invalid grouped output projection boundaries")
        add("wq_b", heads, width)
        add("wkv", 1, width)
        add("wo_a", groups, attention.o_lora_rank, columns=heads * width // groups)
        indexer = getattr(attention, "indexer", None)
        if indexer is not None:
            projection = "q_b_proj" if hasattr(indexer, "q_b_proj") else "wq_b"
            add(f"indexer.{projection}", indexer.num_index_heads, indexer.head_dim)
    elif hasattr(attention, "forget_b"):
        width = _axis(width, "head width")
        inner = getattr(attention, "inner_attention", None)
        if getattr(inner, "head_dim", width) != width:
            raise ValueError("Invalid KDA recurrence head boundaries")
        add("q_proj", heads, width)
        for name in ("k_proj", "v_proj", "forget_b", "output_gate"):
            if name == "forget_b":
                columns = getattr(getattr(attention, "forget_a", None), "out_features", None)
            else:
                columns = blocks["q_proj.weight"].columns
            add(name, heads, width, columns=columns)
    else:
        kv = getattr(attention, "n_kv_heads", None)
        kv = heads if kv is None else kv
        if type(kv) is not int or kv < 1 or heads % kv:
            raise ValueError("Invalid grouped-query head counts")
        dim = getattr(attention, "dim", None)
        if width is None and type(dim) is int and not dim % heads:
            width = dim // heads
        width = _axis(width, "head width")
        value = getattr(attention, "v_head_dim", width)
        qkv = getattr(attention, "qkv_linear", None)
        if qkv is not None:
            # TorchTitan stores [KV groups, queries per group + K + V, width].
            # Every projected key and value participates exactly once.
            ratio = heads // kv
            if (
                value != width
                or getattr(qkv, "head_dim", None) != width
                or getattr(qkv, "heads_per_kv", ratio) != ratio
                or getattr(qkv, "r_dim", ratio + 2) != ratio + 2
                or getattr(qkv, "n_heads", heads) != heads
                or getattr(qkv, "n_kv_heads", kv) != kv
            ):
                raise ValueError("Fused QKV layout differs from declared shared KV heads")
            add("qkv_linear.wqkv", heads + 2 * kv, width, columns=dim)
        else:
            q, k, v = ("wq", "wk", "wv") if hasattr(attention, "wq") else ("q_proj", "k_proj", "v_proj")
            add(q, heads, width, columns=dim)
            columns = blocks[f"{q}.weight"].columns
            add(k, kv, width, columns=columns)
            add(v, kv, value, columns=columns)
    return blocks
