"""Slice only the verified padding suffix of each prepared Grain SFT wave."""

from dataclasses import replace

import torch
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.data.elastic_plan import StepPlan
from titaninfra.planning.inputs import place_grain_rows

_INPUT_FIELDS = {"special_tokens", "loss_kwargs", "pixel_values", "grid_thw", "mrope_positions", "block_ids"}
_LOSS_FIELDS = {"loss_weights", "block_type_ids", "stream_ids"}
_MINI_IMAGE_ID = 200054


def _token_axis(value, shape, name):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.shape != shape:
        raise ValueError(f"invalid Grain trim token axis for {name}")
    return value


def _model_prefix(kwargs, batch, size, width, patches):
    if not isinstance(kwargs, dict) or kwargs.keys() - _INPUT_FIELDS:
        raise ValueError("unsupported Grain trim model payload")
    fields = dict(kwargs)
    loss = fields.get("loss_kwargs")
    if not isinstance(loss, dict) or "loss_weights" not in loss or loss.keys() - _LOSS_FIELDS:
        raise ValueError("Grain message trim requires a supported weighted loss payload")
    loss_fields = {}
    for name, value in loss.items():
        value = _token_axis(value, (size,), name)
        if value[batch.padding_mask].ne(-1 if name == "stream_ids" else 0).any():
            raise ValueError(f"Grain trim padding retains {name}")
        loss_fields[name] = value[:width]
    fields["loss_kwargs"] = loss_fields
    special = fields.get("special_tokens", {})
    if not isinstance(special, dict) or any(type(value) is not int for value in special.values()):
        raise ValueError("unsupported Grain trim special token metadata")
    image_id = special.get("image_id", _MINI_IMAGE_ID)
    if image_id != _MINI_IMAGE_ID or batch.input[width:].eq(image_id).any():
        raise ValueError("Grain trim would discard an image placeholder")
    media = {"pixel_values", "grid_thw"} & fields.keys()
    if media or patches:
        pixels, grid = fields.get("pixel_values"), fields.get("grid_thw")
        if (
            not isinstance(pixels, torch.Tensor)
            or not isinstance(grid, torch.Tensor)
            or grid.ndim != 2
            or grid.shape[1] != 3
            or not patches
            or pixels.ndim == 0
            or pixels.shape[0] != patches
            or grid.numel() == 0
            or (grid <= 0).any()
            or int(grid.prod(dim=1).sum()) != patches
            or int(batch.input[:width].eq(image_id).sum()) != patches
        ):
            raise ValueError("Grain trim image payload differs from the assigned row")
    if "block_ids" in fields:
        value = _token_axis(fields["block_ids"], (size,), "block_ids")
        fields["block_ids"] = value[:width]
    if "mrope_positions" in fields:
        value = _token_axis(fields["mrope_positions"], (size, 3), "mrope_positions")
        fields["mrope_positions"] = value[:width]
    return fields


def _trim_batch(batch, row, *, size, width, pad_id, slots):
    if type(batch) is not TokenizedTrainingMicrobatch:
        raise ValueError("Grain trim requires an ordinary token microbatch")
    x = _token_axis(batch.input, (size,), "input")
    y = _token_axis(batch.labels, (size,), "labels")
    positions = _token_axis(batch.positions, (size,), "positions")
    mask = _token_axis(batch.padding_mask, (size,), "padding_mask")
    inputs, labels, patches = (row.input_tokens, row.loss_tokens, row.visual_patches) if row else (0, 0, 0)
    if (
        inputs > width
        or mask.dtype != torch.bool
        or not torch.equal(mask, slots >= inputs)
        or x[width:].ne(pad_id).any()
        or y[mask].ne(-100).any()
        or int(y.ne(-100).sum()) != labels
        or batch.loss_token_counts.dtype != torch.int64
        or batch.loss_token_counts.numel() != 1
        or int(batch.loss_token_counts) != labels
        or batch.routing_token_counts.dtype != torch.int64
        or batch.routing_token_counts.tolist() != [inputs]
    ):
        raise ValueError("Grain trim row placement, padding or supervision disagrees with its plan")
    fields = _model_prefix(batch.model_kwargs, batch, size, width, patches)
    if width == size:
        return batch
    return replace(
        batch,
        input=x[:width],
        labels=y[:width],
        positions=positions[:width],
        padding_mask=mask[:width],
        model_kwargs=fields,
    )


def trim_microbatch_groups(groups, *, loader, update, alignment):
    """Recover one common execution width per GAS wave from the active StepPlan.

    The caller must select ordinary Mini message SFT without MTP. The loader
    publishes the global plan before drawing any row, so every rank derives
    the same widths without changing the plan, sealed batches or denominators.
    """
    if (
        type(alignment) is not int
        or alignment < 1
        or loader.m != 1
        or loader.cp_group is not None
        or loader.cfg.pp != 1
        or loader.cfg.validation
        or loader.causal_rows
        or loader.cfg.spatial_merge_size != 1
        or not loader.cfg.streams
        or any(stream.data_type != "messages" for stream in loader.cfg.streams)
    ):
        raise ValueError("Grain trim requires Mini message SFT, CP1, PP1 and one row per rank")
    plan = loader.pending
    if (
        not isinstance(plan, StepPlan)
        or loader.info is not update
        or loader.drawn != update.gas
        or plan.step != update.step
        or plan.digest != update.plan_digest
        or plan.global_input_tokens != update.global_input_tokens
        or plan.global_loss_tokens != update.global_loss_tokens
        or len(update.rank_inputs) != loader.dp_size
        or len(update.rank_losses) != loader.dp_size
        or not 0 <= loader.dp_rank < loader.dp_size
        or update.physical_slots != loader.size * loader.dp_size * update.gas
        or len(groups) != update.gas
    ):
        raise ValueError("Grain trim requires the complete active step plan and unchanged token denominators")
    grid = place_grain_rows(
        plan, dp=loader.dp_size, local_batch_size=loader.m,
        record_batch_size=getattr(loader, "record_batch_size", None),
        repeating=getattr(loader.cfg, "mode", None) == "infinite",
    )
    if any(len(rank) != update.gas for rank in grid):
        raise ValueError("Grain trim placement GAS disagrees with the active step")
    local_slots = grid[loader.dp_rank]
    local_rows = [plan.rows[index] if index is not None else None for (index,) in local_slots]
    if update.rank_inputs[loader.dp_rank] != sum(
        row.input_tokens for row in local_rows if row is not None
    ) or update.rank_losses[loader.dp_rank] != sum(row.loss_tokens for row in local_rows if row is not None):
        raise ValueError("Grain trim placement disagrees with this rank's token denominators")
    widths = []
    for wave in zip(*grid, strict=True):
        # Every launched GAS wave from place_rows includes at least one row.
        extent = max(plan.rows[index].input_tokens for (index,) in wave if index is not None)
        if extent > loader.size:
            raise ValueError("Grain trim extent exceeds its original slot width")
        widths.append(min(loader.size, (extent + alignment - 1) // alignment * alignment))
    result = []
    offsets = torch.arange(loader.size)
    for group, sealed, row, width in zip(groups, loader.batches, local_rows, widths, strict=True):
        if len(group) != 1 or group[0] is not sealed:
            raise ValueError("Grain trim received a different batch from the one drawn for this step")
        result.append(
            [_trim_batch(sealed, row, size=loader.size, width=width, pad_id=loader.cfg.pad_id, slots=offsets)]
        )
    return result, {
        "original_slots_per_rank": loader.size * update.gas,
        "executed_slots_per_rank": sum(widths),
        "widths": widths,
    }
