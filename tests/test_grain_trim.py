"""Grain SFT packing execution widths must preserve the sealed update plan."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.data.elastic_plan import PackedRow, StepPlan, place_rows
from titaninfra.data.grain_loader import Update
from titaninfra.data.grain_trim import trim_microbatch_groups

_SIZE = 256


def _leaf(row):
    used = row.input_tokens if row else 0
    labels = row.loss_tokens if row else 0
    pad = torch.arange(_SIZE) >= used
    x = torch.full((_SIZE,), 4, dtype=torch.long)
    x[pad] = 0
    y = torch.full_like(x, -100)
    y[:labels] = 5
    block_types = y.ne(-100).to(torch.uint8)
    positions = torch.arange(_SIZE)
    positions[20:used] -= 20
    positions[pad] = -1
    kw = {"loss_kwargs": {"loss_weights": block_types.float(), "block_type_ids": block_types}}
    if row and row.visual_patches:
        x[3:7] = 200054
        kw.update(
            special_tokens={"image_id": 200054},
            grid_thw=torch.tensor([[1, 2, 2]]),
            pixel_values=torch.zeros((4, 40, 40, 3)),
            mrope_positions=positions[:, None].repeat(1, 3),
            block_ids=torch.where(pad, -1, 0),
        )
    return TokenizedTrainingMicrobatch(
        input=x,
        labels=y,
        positions=positions,
        padding_mask=pad,
        loss_token_counts=torch.tensor(labels),
        routing_token_counts=torch.tensor([used]),
        model_kwargs=kw,
    )


def _prepared():
    rows = tuple(
        PackedRow(i, "train", f"fixture-{i}", width, labels, 1, visual_patches=media)
        for i, (width, labels, media) in enumerate(((151, 60, 4), (81, 30, 0), (9, 3, 0)))
    )
    plan = StepPlan(0, rows)
    grid = place_rows(plan, dp=2)
    assigned = [tuple(rows[i] if i is not None else None for (i,) in wave) for wave in grid]
    update = Update(
        step=0,
        gas=2,
        global_input_tokens=241,
        global_loss_tokens=93,
        global_trajectories=3,
        per_stream={},
        rank_inputs=tuple(sum(r.input_tokens for r in wave if r) for wave in assigned),
        rank_losses=tuple(sum(r.loss_tokens for r in wave if r) for wave in assigned),
        physical_slots=4 * _SIZE,
        in_row_padding=3 * _SIZE - 241,
        dummy_slots=_SIZE,
        plan_digest=plan.digest,
        realized_digest="fixture",
        row_hashes=(),
    )
    cfg = SimpleNamespace(
        pp=1, validation=False, spatial_merge_size=1, pad_id=0, streams=[SimpleNamespace(data_type="messages")]
    )
    return [
        SimpleNamespace(
            cfg=cfg,
            m=1,
            cp_group=None,
            causal_rows=False,
            pending=plan,
            info=update,
            dp_size=2,
            dp_rank=rank,
            size=_SIZE,
            drawn=2,
            batches=[_leaf(row) for row in wave],
        )
        for rank, wave in enumerate(assigned)
    ]


def _trim(loader, alignment=16):
    return trim_microbatch_groups(
        [[batch] for batch in loader.batches], loader=loader, update=loader.info, alignment=alignment
    )


def test_trim_uses_same_wave_width_on_empty_rank_and_preserves_payload():
    loaders = _prepared()
    empty = 0
    for loader in loaders:
        trimmed, stats = _trim(loader)
        assert stats == {"widths": [160, 16], "original_slots_per_rank": 512, "executed_slots_per_rank": 176}
        for old, (new,), width in zip(loader.batches, trimmed, stats["widths"], strict=True):
            assert new is not old
            assert old.input.numel() == _SIZE
            for key in ("input", "labels", "positions", "padding_mask"):
                assert torch.equal(getattr(new, key), getattr(old, key)[:width])
            assert new.loss_token_counts is old.loss_token_counts
            assert new.routing_token_counts is old.routing_token_counts
            if not old.routing_token_counts.item():
                empty += 1
                assert new.padding_mask.all()
                assert new.labels.eq(-100).all()
            for name, value in old.model_kwargs["loss_kwargs"].items():
                assert torch.equal(new.model_kwargs["loss_kwargs"][name], value[:width])
            if "pixel_values" in old.model_kwargs:
                for name in ("pixel_values", "grid_thw", "special_tokens"):
                    assert new.model_kwargs[name] is old.model_kwargs[name]
                for name in ("mrope_positions", "block_ids"):
                    assert torch.equal(new.model_kwargs[name], old.model_kwargs[name][:width])
    assert empty == 1


def test_trim_preserves_ordered_records_when_the_longer_sample_is_on_rank_one():
    rows = (PackedRow(0, "train", "a", 9, 3, 1), PackedRow(1, "train", "b", 81, 30, 1))
    plan = StepPlan(0, rows)
    for rank, loader in enumerate(_prepared()):
        loader.record_batch_size = 2
        loader.drawn = 1
        loader.pending = plan
        loader.batches = [_leaf(rows[rank])]
        loader.info = replace(
            loader.info, gas=1, global_input_tokens=90, global_loss_tokens=33, global_trajectories=2,
            rank_inputs=(9, 81), rank_losses=(3, 30), physical_slots=2 * _SIZE,
            in_row_padding=2 * _SIZE - 90, dummy_slots=0, plan_digest=plan.digest,
        )
        ((batch,),), stats = _trim(loader)
        assert stats["widths"] == [96]
        assert batch.routing_token_counts.item() == rows[rank].input_tokens
        assert batch.loss_token_counts.item() == rows[rank].loss_tokens


@pytest.mark.parametrize(
    "fault",
    ["nonpad", "label", "weight", "router", "image", "mask", "stale", "wrong_total", "cp"],
)
def test_trim_rejects_unsafe_tail_or_plan(fault):
    loader = _prepared()[0]
    first = loader.batches[0]
    match = "Grain trim"
    if fault == "nonpad":
        first.input[-1] = 3
    elif fault == "label":
        first.labels[-1] = 1
    elif fault == "weight":
        first.model_kwargs["loss_kwargs"]["loss_weights"][-1] = 1
    elif fault == "router":
        first.model_kwargs["routed_experts"] = torch.zeros(_SIZE)
        match = "unsupported Grain trim model payload"
    elif fault == "image":
        first.model_kwargs["pixel_values"] = torch.zeros((1, 40, 40, 3))
    elif fault == "mask":
        first.padding_mask[-1] = False
    elif fault == "stale":
        loader.drawn = 1
    elif fault == "wrong_total":
        loader.info = replace(loader.info, global_input_tokens=240)
    elif fault == "cp":
        loader.cp_group = object()
    with pytest.raises(ValueError, match=match):
        _trim(loader)
