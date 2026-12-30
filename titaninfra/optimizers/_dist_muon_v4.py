"""DeepSeek-V4 Algorithm 1 on the existing complete-matrix optimizer transports.

See https://arxiv.org/html/2606.19348v1#S2.SS4 and §4.1. The momentum
wire, NS schedule and logical matrix scaling belong to the same recipe.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.distributed.parallelism_context import ParallelismContext

from titaninfra.config._decoder import v4_matrix_layout
from titaninfra.config._optimizer_manifest import V4_DIST_MUON_KEY
from titaninfra.optimizers._dist_muon_heads import declared_head_blocks
from titaninfra.optimizers._dist_muon_matrix import (
    MatrixPlan,
    MatrixSpec,
    _parameter_role,
    _projection,
    build_matrix_plan,
)
from titaninfra.optimizers._dist_muon_state import _digest, _parameter_identity
from titaninfra.optimizers._matrix_update import ShardedMatrixDistMuon, matrix_factory
from titaninfra.optimizers.dist_muon_container import DistMuonContainer
from titaninfra.optimizers.dist_muon_core import LocalMatrixDistMuon

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig
    from titaninfra.models.deepseek_v4.model import DeepSeekV4Model


HYBRID_COEFFICIENTS = ((3.4445, -4.7750, 2.0315),) * 8 + ((2.0, -1.5, 0.5),) * 2
_SCALE = 0.18


@dataclass(frozen=True, slots=True)
class V4Plan:
    matrix: MatrixPlan
    logical_rows: dict[str, int]

    def signature(self) -> str:
        return _digest((self.matrix.signature(), self.logical_rows))


def _v4_role(
    module: nn.Module, parent: nn.Module | None, path: str, field: str, parameter: nn.Parameter
) -> MatrixSpec | str:
    if field in ("hc_attn_fn", "hc_ffn_fn", "hc_head_fn", "hc_fn", "position_bias", "ape"):
        if parameter.ndim != 2 or min(parameter.shape) < 1:
            raise ValueError(f"{path}.{field} requires a V4 matrix")
        rows, cols = parameter.shape
        if field in ("position_bias", "ape"):
            if (rows, cols) != (module.compress_ratio, module.wkv.out_features):
                raise ValueError(f"{path} compressor position bias shape mismatch")
        else:
            prefix = field.removesuffix("fn")
            base, scale = getattr(module, prefix + "base", None), getattr(module, prefix + "scale", None)
            is_mix = field in ("hc_attn_fn", "hc_ffn_fn")
            if (
                not isinstance(base, nn.Parameter)
                or not isinstance(scale, nn.Parameter)
                or base.shape != (rows,)
                or scale.shape != (3 if is_mix else 1,)
            ):
                raise ValueError(f"{path} invalid mHC static bias or gating factors")
            if is_mix and (rows, cols) != ((2 + module.hc_mult) * module.hc_mult, module.hc_mult * module.dim):
                raise ValueError(f"{path} invalid mHC mixing axes")
            if not is_mix and cols % rows:
                raise ValueError(f"{path} invalid mHC head axes")
        return MatrixSpec((rows, cols), (rows, cols))

    role = _parameter_role(module, parent, path, field, parameter)
    # Route scores use a learned projection even when a hash table fixes
    # expert IDs. The table and load-balancing buffers are not parameters.
    return _projection(module, path) if role == "router" else role


def validate_v4_spec(model: ModelConfig, spec: DeepSeekV4Model.Config) -> None:
    """Check the live factory before either Grain or the optimizer can bind to it."""
    from torchtitan.models.common.moe import MoE

    from titaninfra.models.deepseek_v4.attention import DeepSeekV4Attention
    from titaninfra.models.deepseek_v4.moe import DeepSeekV4Router

    shape = v4_matrix_layout(model)
    if (
        shape is None
        or getattr(spec, "released_layout", False) is not True
        or (spec.dim, spec.vocab_size, spec.hc_mult) != (shape.dim, shape.vocab, 4)
        or len(spec.layers) != len(shape.compression)
        or spec.mtp_layers
    ):
        raise ValueError("V4 hybrid DistMuon requires the released mHC and expert layout without MTP")
    for i, (layer, ratio) in enumerate(zip(spec.layers, shape.compression, strict=True)):
        attn, ff = layer.attention, layer.feed_forward
        if (
            not isinstance(attn, DeepSeekV4Attention.Config)
            or (attn.n_heads, attn.head_dim, attn.n_groups) != (shape.heads, shape.head_dim, shape.groups)
            or attn.compress_ratio != ratio
            or attn.wo_a.in_features * shape.groups != shape.heads * shape.head_dim
            or attn.wo_a.out_features != attn.o_lora_rank * shape.groups
            or not isinstance(ff, MoE.Config)
            or not isinstance(ff.router, DeepSeekV4Router.Config)
            or (ff.num_experts, ff.router.top_k, ff.router.n_hash_layers)
            != (shape.experts, shape.top_k, shape.hash_layers)
            or (ff.router.vocab_size, ff.router.layer_id) != (shape.vocab, i)
        ):
            raise ValueError(f"V4 hybrid DistMuon projection or router layout changed at layer {i}")


def build_v4_plan(model: nn.Module) -> V4Plan:
    """Bind the declared V4 mHC, attention and expert axes on meta or materialized parameters."""
    if not hasattr(model, "hc_head_fn") or not hasattr(model, "layers"):
        raise ValueError("V4 hybrid Muon requires the mHC decoder structure")
    if getattr(model, "_skip_mtp", False) and any(p.requires_grad for p in model.mtp.parameters()):
        raise ValueError("V4 hybrid Muon cannot train inactive MTP placeholders")
    matrix = build_matrix_plan(model, role_for=_v4_role, muon_min_ndim_size=1)
    declared = {}
    for path, module in model.named_modules(remove_duplicate=False):
        if not hasattr(module, "hc_attn_fn"):
            continue
        attention = module.attention
        indexer = getattr(attention, "indexer", None)
        if indexer is not None and any(p.requires_grad for p in indexer.parameters()):
            if (
                getattr(attention, "use_gather_kernel", False)
                or getattr(attention.inner_attention, "aux_loss", None) is None
            ):
                raise ValueError(f"{path} trainable V4 indexer requires auxiliary loss")
        for suffix, head in declared_head_blocks(attention).items():
            path_name = canonical_fqn(f"{path}.attention.{suffix}")
            name = matrix.aliases.get(path_name, path_name)
            if name in matrix.frozen:
                continue
            if name not in matrix.matrices or matrix.matrices[name].shape != head.shape:
                raise ValueError(f"Missing V4 matrix owner for {name!r}")
            (height,) = head.widths
            declared[path_name] = height
    if not any(hasattr(layer, "hc_attn_fn") for layer in model.layers.children()):
        raise ValueError("V4 hybrid Muon requires declared V4 attention projections")
    for alias, owner in matrix.aliases.items():
        if owner in matrix.matrices:
            physical = matrix.matrices[owner].matrix_shape[0]
            if declared.get(alias, physical) != declared.get(owner, physical):
                raise ValueError(f"V4 projection {owner!r} has incompatible shared head widths")
    return V4Plan(matrix, {name: height for name, height in declared.items() if name not in matrix.aliases})


@torch.no_grad()
def hybrid_direction_(matrices: Tensor) -> None:
    """Compute eight fast and two stabilizing iterations with one norm per complete matrix."""
    if isinstance(matrices, DTensor) or matrices.ndim < 2:
        raise ValueError("V4 hybrid NS requires complete plain matrices")
    if not matrices.numel():
        return
    # Use the same BF16 operand as FlexShard. Normalize in FP32 and keep
    # exactly zero gradients at zero without a second normalization at step 8.
    operand = matrices.bfloat16().float()
    # Keep the smaller axis first. On a square head or mHC map both Gram
    # products cost the same, but their BF16 iterates round differently.
    transpose = operand.shape[-2] > operand.shape[-1]
    if transpose:
        operand = operand.mT
    norm = torch.linalg.vector_norm(operand, dim=(-2, -1), keepdim=True)
    x = (operand / norm.masked_fill(norm == 0, 1.0)).bfloat16()
    for a, b, c in HYBRID_COEFFICIENTS:
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    matrices.copy_(x.mT if transpose else x)


def _prepare(gradient: Tensor, momentum: Tensor, out: Tensor, mu: float) -> Tensor:
    # Algorithm 1 stores the raw momentum sum. A lerp buffer would not
    # preserve the state or its Nesterov input on restart.
    momentum.mul_(mu).add_(gradient)
    return out.copy_(gradient).add_(momentum, alpha=mu)


def _apply(weight: Tensor, direction: Tensor, group: dict[str, Any], rows: int, cols: int) -> None:
    lr = group["lr"]
    weight.mul_(1 - lr * group["weight_decay"])
    weight.add_(direction.view_as(weight), alpha=-lr * _SCALE * math.sqrt(max(rows, cols)))


class _Hybrid:
    dist_muon_layout = "v4_hybrid"

    @staticmethod
    def _matrix_settings(steps: int) -> dict[str, Any]:
        if steps != len(HYBRID_COEFFICIENTS):
            raise ValueError("V4 hybrid NS requires its full 8+2 schedule")
        return dict(adjust_lr_fn=None, ns_coefficients=HYBRID_COEFFICIENTS, eps=0.0)

    def _direction(self, matrices: Tensor, steps: int) -> None:
        if steps != len(HYBRID_COEFFICIENTS):
            raise ValueError("V4 hybrid NS schedule changed")
        hybrid_direction_(matrices)
        if self._observed_kernels is not None:
            self._observed_kernels.add("_dist_muon_v4.hybrid_direction_")


class _LocalHybrid(_Hybrid, LocalMatrixDistMuon):
    def __init__(self, entries, *, logical_rows: dict[str, int], **kwargs):
        self._rows = {id(p): logical_rows[name] for name, p in entries if name in logical_rows}
        super().__init__(entries, **kwargs)

    def _prepare_direction(self, param: Tensor, momentum: Tensor, group: dict[str, Any]) -> Tensor:
        full = _prepare(param.grad, momentum, torch.empty_like(param), group["momentum"])
        if (rows := self._rows.get(id(param))) is not None:
            return full.unflatten(0, (-1, rows))
        return full

    @staticmethod
    def _write_direction(param: Tensor, direction: Tensor, group: dict[str, Any]) -> None:
        _apply(param, direction, group, *direction.shape[-2:])


class _ShardedHybrid(_Hybrid, ShardedMatrixDistMuon):
    """Preserve the native optimizer step and its full-matrix transport and validation."""

    def __init__(self, entries, *, logical_rows: dict[str, int], **kwargs):
        self._rows = logical_rows
        super().__init__(entries, **kwargs)

    def _prepare_local(self, item, out: Tensor) -> None:
        grad, momentum, state, group = self._local_gradient_and_momentum(item)
        _prepare(grad, momentum, out, group["momentum"])
        torch.autograd.graph.increment_version(state)

    def _compute_update(self, item, compute: Tensor) -> None:
        self._validate_compute_view(item, compute)
        for view in self._matrix_views_by_fqn[item.fqn]:
            matrices = view.view_as_matrix_batch(compute)
            if (height := self._rows.get(item.fqn)) is not None:
                # A physical 2-D projection always uses one Owned() rank.
                matrices = matrices.unflatten(0, (-1, height))
            self._direction(matrices, self._group(item)["ns_steps"])

    def _apply_update(self, item, direction: Tensor) -> None:
        rows, cols = item.lr_reference_shape
        _apply(item.param.to_local().detach(), direction, self._group(item), self._rows.get(item.fqn, rows), cols)
        torch.autograd.graph.increment_version(item.param)


class V4DistMuonContainer(DistMuonContainer):
    """Explicitly bound hybrid recipe. A ten-step general Muon remains a general Muon."""

    dist_muon_layout = "v4_hybrid"
    _label = "V4 hybrid"
    _checkpoint_key = V4_DIST_MUON_KEY

    @dataclass(kw_only=True, slots=True)
    class Config(DistMuonContainer.Config):
        muon_ns_steps: int = 10
        muon_scale_factor: float = _SCALE
        muon_min_ndim_size: int = 1
        ns_backend: str = "titaninfra"
        max_nccl_ctas_for_comms: int = 0
        matrix_signature: str | None = None

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        parallelism_context: ParallelismContext | None = None,
        enable_accelerator_graph: bool = False,
    ):
        self._validate_config(config, model_parts, enable_accelerator_graph)
        if (
            config.muon_ns_steps != len(HYBRID_COEFFICIENTS)
            or config.muon_scale_factor != _SCALE
            or config.muon_nesterov is not True
            or config.ns_backend != "titaninfra"
            or type(config.muon_min_ndim_size) is not int
            or config.muon_min_ndim_size != 1
            or type(config.max_nccl_ctas_for_comms) is not int
            or config.max_nccl_ctas_for_comms != 0
            or config.layer_lr_overrides
        ):
            raise ValueError("V4 hybrid Muon requires eager 8+2 NS, Nesterov, scale 0.18 and all declared matrices")
        model = model_parts[0]
        plan = build_v4_plan(model)
        signature = plan.signature()
        if config.matrix_signature is not None and config.matrix_signature != signature:
            raise ValueError("V4 hybrid Muon projection ownership changed after sharding")
        super().__init__(
            config,
            model_parts=model_parts,
            parallelism_context=parallelism_context,
            groups=plan.matrix.groups,
            make_muon=matrix_factory(
                plan.matrix,
                parallelism_context,
                local_leaf=partial(_LocalHybrid, logical_rows=plan.logical_rows),
                sharded_leaf=partial(_ShardedHybrid, logical_rows=plan.logical_rows),
            ),
            ns_backend=config.ns_backend,
            compile_ns=False,
            merge_equal_rates=False,
        )
        self._checkpoint_digest = _digest(
            (
                self.dist_muon_layout,
                "raw-momentum-sum",
                HYBRID_COEFFICIENTS,
                asdict(replace(config, matrix_signature=signature)),
                self._layouts,
                {canonical_fqn(name): _parameter_identity(p) for name, p in model.named_parameters()},
            )
        )
