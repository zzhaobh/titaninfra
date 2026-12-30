"""Training-only predictors. Geometry stays available without importing Torch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from titaninfra.config import _mtp_layout
from titaninfra.config._decoder import DecoderShape
from titaninfra.config.mtp import prediction_depth

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig, TrainConfig

    from .shapes import ShapeReport, _Inventory


def decoder_geometry(model: ModelConfig, base: DecoderShape | None) -> DecoderShape:
    """Use the same predictor declaration for admission and shape planning."""
    return _mtp_layout.prediction_layout(model, base).decoder


def training_inventory(
    model: ModelConfig, train: TrainConfig, rl: RLConfig | None, report: ShapeReport
) -> tuple[_Inventory, int]:
    """Trace the transformed decoder without initializing weights, a device or a process group."""
    try:
        import torch
        from torchtitan.distributed.fsdp import linear_param_shard_placements

        from titaninfra.engine.pretrain import build_model_spec
    except ImportError as exc:
        raise ValueError("Physical predictor layouts require the installed TorchTitan training stack.") from exc

    from .shapes import _VISION

    spec = (
        build_model_spec(model, train, stage="rl", rl_mtp=rl.mtp)
        if rl is not None else build_model_spec(model, train)
    )
    mtp = rl.mtp if rl is not None else train.mtp
    depth = prediction_depth(spec) if mtp is not None and not mtp.detached else 0
    if (
        len(spec.layers) != report.num_layers
        or spec.dim != report.hidden_size
        or spec.enable_weight_tying != report.tied_embeddings
        or len(spec.mtp_layers or ()) != depth
    ):
        raise ValueError(f"{model.name} prediction geometry disagrees with its transformed model spec")
    with torch.device("meta"):
        decoder = spec.build()
    if len(decoder.mtp_layers or ()) != depth:
        raise ValueError(f"{model.name} did not materialize all configured prediction layers")
    if depth:
        from titaninfra.config.mtp import validate_prediction_updates

        validate_prediction_updates(train, decoder, rl=rl is not None)
    params = dict(decoder.named_parameters(remove_duplicate=False))
    for alias, owner in report.aliases:
        if params.pop(alias) is not params[owner]:
            raise ValueError(f"{model.name} requires {alias} tied to {owner}")
    if len(set(params.values())) != len(params):
        raise ValueError(f"{model.name} contains an unplanned tied parameter")

    # Match apply_fsdp_to_decoder: expert sharding overrides any stacked
    # placement. Dense stacked projections keep their leading axis intact.
    placements = linear_param_shard_placements(decoder)
    inventory: _Inventory = {}
    for name, param in params.items():
        if not param.is_meta or not param.ndim:
            raise ValueError(f"Expected a non-scalar meta parameter for {name}")
        role = "dense"
        if ".routed_experts." in name:
            if param.shape[0] != report.num_experts:
                raise ValueError(f"{name} has unexpected expert dimension {param.shape[0]}")
            role = "expert"
        elif name.startswith("vision_encoder."):
            role = _VISION
        elif param in placements:
            if placements[param].dim != param.ndim - 2:
                raise ValueError(f"Unsupported stacked projection axis for {name}")
            role = "stacked"
        inventory[name] = (tuple(param.shape), role)
    return inventory, depth
