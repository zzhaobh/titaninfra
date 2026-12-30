"""Optional Inkling Mini expert computation with FP32 route weights before W2."""

from dataclasses import dataclass, fields, replace

import torch
import torch.distributed as dist
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from .moe import expert_activation

_SITU = expert_activation().build()


def weighted_situ(gate_up, scores):
    """Apply one route weight after FP32 SiTU-GLU, with a single output cast."""
    if (
        gate_up.ndim != 3
        or gate_up.shape[1] != 2
        or scores.shape != (gate_up.shape[0],)
        or not gate_up.is_floating_point()
        or not scores.is_floating_point()
        or gate_up.device != scores.device
    ):
        raise ValueError("pre-W2 expects expert-major [rows, 2, features] and one live score per row")
    if gate_up.dtype == torch.float64:
        # The independent numerical gradcheck needs double precision. The live
        # expert path accepts only BF16 and FP32 and uses the native operation.
        gate, up = gate_up.unbind(1)
        beta, linear_beta = _SITU.beta, _SITU.linear_beta
        assert linear_beta is not None
        activated = (beta * torch.tanh(gate / beta) * torch.sigmoid(gate)) * (
            linear_beta * torch.tanh(up / linear_beta)
        )
    else:
        # Use the pointwise body without the fused_binary_activation region:
        # pre-W2 weights the FP32 result before the single cast to storage dtype.
        activated = _SITU._activation_fn(*gate_up.float().unbind(1))
    return (activated * scores.to(activated.dtype).unsqueeze(-1)).to(gate_up.dtype)


def _send_scores(dispatcher, sorted_scores, permutation, input_splits, output_splits, group):
    import spmd_types as spmd
    from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh
    from torchtitan.models.common.moe.token_dispatcher import _PermuteRows

    # TorchTitan sorts scores alongside the tokens before the EP exchange.
    outgoing = sorted_scores.reshape(-1, 1).float()
    with maybe_set_sparse_mesh():
        if spmd.is_type_checking():
            outgoing = spmd.reinterpret_mesh(outgoing, spmd.current_mesh())
        received = dispatcher._dispatch_token_exchange(outgoing, group, output_splits, input_splits)
        return _PermuteRows.apply(received, permutation).squeeze(-1)


def _validate_route_inputs(x, scores, ids, route_map, padding):
    if (
        x.ndim != 2
        or x.shape[1] != 2304
        or x.dtype not in (torch.bfloat16, torch.float32)
        or scores.shape != (x.shape[0], 8)
        or scores.dtype != torch.float32
        or ids.shape != scores.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or route_map.shape != (x.shape[0], 128)
        or route_map.dtype != torch.bool
        or any(tensor.device != x.device for tensor in (scores, ids, route_map))
        or padding is not None
        and (padding.shape != (x.shape[0],) or padding.dtype != torch.bool or padding.device != x.device)
    ):
        raise ValueError("pre-W2 requires Mini BF16/FP32 hidden rows, FP32 top-8 scores and native route tensors")


def _check_parallelism(context):
    if (context.dp_replicate, context.dp_shard, context.ep, context.tp, context.cp, context.pp, context.world_size) != (
        1,
        8,
        8,
        1,
        1,
        1,
        8,
    ):
        raise ValueError("pre-W2 is restricted to one eight-rank DP shard group and standard EP8")


def _expert_forward(expert, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE, *, padding_mask_T=None):
    import torch_remat as remat
    from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_dense_mesh
    from torchtitan.models.common.moe.token_dispatcher import AllToAllDispatchMetadata, _ep_process_group

    # Standard TorchTitan dispatch includes padding; the existing R3 router
    # and loss mask retain responsibility for which rows affect training.
    _validate_route_inputs(x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE, padding_mask_T)
    group = _ep_process_group()
    dense_mesh = spmd_dense_mesh()
    if (
        not dist.is_initialized()
        or dist.get_world_size() != 8
        or group is None
        or group.size() != 8
        or dense_mesh.mesh.numel() != 8
        or dense_mesh.mesh_dim_names is None
        or any(
            axis in ("tp", "cp", "pp", "dp_replicate") and degree != 1
            for axis, degree in zip(dense_mesh.mesh_dim_names or (), dense_mesh.shape, strict=True)
        )
    ):
        raise ValueError("trainable pre-W2 requires the active standard EP8 group")
    dispatcher = expert.token_dispatcher
    routed, counts, metadata = dispatcher.dispatch(x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE)
    if type(metadata) is not AllToAllDispatchMetadata:
        raise ValueError("expected standard AllToAll dispatch metadata")
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    sorted_scores = metadata.topk_scores_experts_sorted_N
    remat.recompute_needs_tensor(sorted_scores, metadata.permuted_indices)

    def send(scores, permutation):
        return _send_scores(
            dispatcher, scores, permutation, metadata.input_splits, metadata.output_splits, group
        )

    owner_scores = remat.region(
        send,
        dispatcher.remat_region_name("pre_w2_scores"),
        recompute=dispatcher.remat_should_recompute("dispatch"),
    )(sorted_scores, metadata.permuted_indices)
    with maybe_set_sparse_mesh():
        remat.recompute_needs_tensor(routed)
        gate_up = expert.w13(routed.bfloat16(), offsets)
        remat.recompute_needs_tensor(gate_up, owner_scores)
        activated = weighted_situ(gate_up, owner_scores)
        down = expert.w2(activated, offsets)
        if down.dtype != routed.dtype:
            remat.recompute_needs_tensor(down)
            down = down.to(routed.dtype)

    # Scores have already been applied before W2. Preserve the release's
    # native inverse exchange, deterministic scatter and recomputation policy.
    unweighted = replace(metadata, topk_scores_experts_sorted_N=torch.ones_like(sorted_scores))
    return dispatcher.combine(down, unweighted, x_TD)


class Inkling2PreW2Experts(RoutedExperts):
    """A config-selected alternative preserving the native parameter and sharding names."""

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        def __post_init__(self):
            super(Inkling2PreW2Experts.Config, self).__post_init__()
            if type(self.token_dispatcher) is not AllToAllTokenDispatcher.Config:
                raise ValueError(
                    "pre-W2 score exchange needs standard AllToAll dispatch permutations and split sizes. "
                    "Set model.ep_backend='standard' or disable inkling2_pre_w2."
                )
            if (
                type(self.w13) is not GroupedLinear.Config
                or type(self.w2) is not GroupedLinear.Config
                or self.token_dispatcher.num_experts != 128
                or self.token_dispatcher.top_k != 8
                or self.activation_fn != expert_activation()
                or (self.w13.group_size, self.w13.in_features, self.w13.out_features) != (128, 2304, 1152)
                or self.output_postprocess is not None
                or self.sharding_config is None
                or not self.sharding_config.local_spmd
            ):
                raise ValueError("pre-W2 requires the native Mini grouped experts")

    def _parallelize(self, parallelism_context):
        _check_parallelism(parallelism_context)
        super()._parallelize(parallelism_context)

    def forward(self, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE, *, padding_mask_T=None):
        return _expert_forward(
            self, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE, padding_mask_T=padding_mask_T
        )


def pre_w2_experts_config(native: RoutedExperts.Config) -> Inkling2PreW2Experts.Config:
    """Convert a native Mini expert spec while retaining its state layout."""
    if type(native) is not RoutedExperts.Config:
        raise ValueError("expected the original standard routed-expert spec")
    return Inkling2PreW2Experts.Config(
        **{field.name: getattr(native, field.name) for field in fields(native) if field.init}
    )


def configure_mini_pre_w2(spec):
    """Select the guarded implementation on each physical Mini decoder layer."""
    from .model import Inkling2Mini

    if not isinstance(spec, Inkling2Mini.Config) or len(spec.layers) != 24:
        raise ValueError("pre-W2 requires the complete Mini model spec")
    return replace(
        spec,
        layers=[
            replace(
                layer,
                feed_forward=replace(
                    layer.feed_forward,
                    routed_experts=pre_w2_experts_config(layer.feed_forward.routed_experts),
                ),
            )
            for layer in spec.layers
        ],
    )


def assert_configured_mini_pre_w2(model):
    """Verify the actual configured experts and physical EP8 state after initialization."""
    from .model import Inkling2Mini

    if not isinstance(model, Inkling2Mini):
        raise ValueError("expected the configured Mini model")
    experts = [layer.feed_forward.routed_experts for layer in model.layers.values()]
    if len(experts) != 24 or not all(type(expert) is Inkling2PreW2Experts for expert in experts):
        raise ValueError("expected pre-W2 class on all 24 physical layers")
    _check_model_experts(model)


def _check_model_experts(model):
    from torch.distributed.tensor import DTensor, Shard

    expected = {
        f"layers.{layer}.feed_forward.routed_experts.{projection}.weight": shape
        for layer in range(24)
        for projection, shape in (("w13", (128, 2, 1152, 2304)), ("w2", (128, 2304, 1152)))
    }
    found = {name: value for name, value in model.named_parameters() if ".routed_experts." in name}
    if found.keys() != expected.keys():
        raise ValueError("pre-W2 requires all 48 Mini expert weight identities")
    for name, shape in expected.items():
        param = found[name]
        if (
            not isinstance(param, DTensor)
            or tuple(param.shape) != shape
            or tuple(param.to_local().shape) != (16, *shape[1:])
        ):
            raise ValueError(f"{name}: expected complete local EP8 experts")
        mesh = param.device_mesh
        active = [(axis, placement) for axis, placement in enumerate(param.placements) if mesh.shape[axis] > 1]
        if (
            len(active) != 1
            or mesh.mesh_dim_names is None
            or mesh.mesh_dim_names[active[0][0]] != "ep"
            or mesh.shape[active[0][0]] != 8
            or not isinstance(active[0][1], Shard)
            or active[0][1].dim != 0
        ):
            raise ValueError(f"{name}: expected expert-axis-only EP8 placement")
