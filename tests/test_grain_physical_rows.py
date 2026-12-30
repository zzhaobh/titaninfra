"""Execution-only compaction must keep Grain's original record and update identities."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.models.common.attention import (
    VarlenInnerAttention,
    get_causal_mask_mod,
    get_efficient_causal_mask_mod_for_packed_document,
)

from tests.test_grain_async_prefetch import _pipeline
from tests.test_grain_record_loader import _consume, _documents, _reader, _text
from tests.test_grain_record_workers import WIDTH, _config, _png
from titaninfra.config import BlockMetricsConfig
from titaninfra.data.grain_layout import compact_record_groups, pipeline_groups
from titaninfra.data.grain_loader import _batch_id
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine.grain import model_batch
from titaninfra.models._packed_attention import short_conv_offsets


def _draw(loader, *, record_isolation=None):
    update = loader.prepare_step(record_isolation=record_isolation)
    batches = iter(loader)
    return update, pipeline_groups([next(batches) for _ in range(update.gas)], loader.pipeline_width)


def _check(original, packed):
    source, live = ~original.padding_mask, ~packed.padding_mask
    assert not live[int(source.sum()) :].any()
    assert packed.labels[~live].eq(-100).all() and packed.positions[~live].eq(-1).all()
    for key in ("input", "positions", "labels"):
        assert torch.equal(getattr(original, key)[source], getattr(packed, key)[live])
    for key, value in original.model_kwargs["loss_kwargs"].items():
        other = packed.model_kwargs["loss_kwargs"][key]
        assert torch.equal(value[source], other[live])
        assert other[~live].eq(-1 if key == "stream_ids" else 0).all()
    assert packed.routing_token_counts.tolist() == [int(live.sum())]
    assert int(packed.loss_token_counts) == int(packed.labels.ne(-100).sum())


def _gradient(batch, denom, *, chunks=1):
    labels = batch.labels.masked_fill(batch.labels.ne(-100), 0)
    logits = torch.zeros(len(labels), 2, requires_grad=True)
    inner = None
    if chunks > 1:
        inner = ChunkedLossWrapper.Config(num_chunks=chunks).build()
        inner.set_lm_head(torch.nn.Identity())
    ce, _ = WeightedCELoss(inner)(logits, labels, torch.tensor(denom), **batch.model_kwargs["loss_kwargs"])
    return ce.detach(), torch.autograd.grad(ce, logits)[0][~batch.padding_mask]


@pytest.mark.parametrize(("selection", "eos"), [("choose", 199999), ("repeat", 200006)], ids=["base", "chat"])
def test_mini_keeps_shifted_images_and_both_waves(tmp_path, selection, eos):
    cfg = _config(tmp_path / "images.parquet", selection, _png)
    if selection == "repeat":
        chat = cfg.streams[0].model_copy(update={"sft_mask_mode": "manual", "thinking_scale": 0.25})
        cfg = replace(cfg, streams=[chat], block_metrics=BlockMetricsConfig(enabled=True))
    cfg = replace(cfg, global_batch_size=4, moe=True, stream_loss_ids=("diagrams",))
    with _reader(cfg, local=2, size=WIDTH) as loader:
        before = loader.state_dict()
        update, groups = _draw(loader)
        assert update.gas == 2 and update.global_trajectories == 4
        compact = compact_record_groups(groups, loader=loader, update=update, isolation="flex")
        aligned = compact_record_groups(
            groups, loader=loader, update=update, isolation="flex", variable_length=True, loss_num_chunks=8
        )
        assert len(compact) == len(groups)
        for (original,), (packed,), (small,) in zip(groups, compact, aligned, strict=True):
            assert 2 * packed.input.numel() == original.input.numel() == 2 * WIDTH
            _check(original, packed)
            _check(original, small)
            for key in ("pixel_values", "grid_thw"):
                assert small.model_kwargs[key] is packed.model_kwargs[key] is original.model_kwargs[key]
            if selection == "repeat":
                loss = packed.model_kwargs["loss_kwargs"]
                assert loss["loss_weights"].eq(0.25).any()
                assert torch.equal(loss["block_type_ids"].ne(0), packed.labels.ne(-100))
            assert packed.labels.eq(eos).sum() == 2 and not packed.input.eq(eos).any()
            start = int((~original.padding_mask[:WIDTH]).sum())
            n = int(packed.routing_token_counts)
            assert small.input.numel() == ((n + 7) // 8) * 8 < WIDTH
            assert short_conv_offsets(small.positions, small.padding_mask, WIDTH)[:3].tolist() == [0, start, n]
            assert packed.positions[start] == 0 and packed.labels[start - 1] == eos
            ids = packed.input[:n]
            counts = packed.model_kwargs["grid_thw"].prod(1).tolist()
            assert [int(x.eq(200054).sum()) for x in (ids[:start], ids[start:])] == counts
            # Use the predicates that Flex composes at the model boundary.
            q, kv = torch.arange(n)[:, None], torch.arange(n)[None, :]
            document = get_efficient_causal_mask_mod_for_packed_document(packed.positions)
            visible = get_causal_mask_mod()(0, 0, q, kv) & document(0, 0, q, kv)
            assert visible.diag().all() and not visible[start:, :start].any()
            values = ids.float()
            context = visible.float() @ values
            values[:start] += 100
            changed = visible.float() @ values
            assert changed[0] != context[0] and torch.equal(changed[start:], context[start:])
            torch.testing.assert_close(
                _gradient(original, update.global_loss_tokens), _gradient(packed, update.global_loss_tokens)
            )
            torch.testing.assert_close(
                _gradient(original, update.global_loss_tokens), _gradient(small, update.global_loss_tokens, chunks=8)
            )
        assert sum(int(b.loss_token_counts) for (b,) in compact) == update.global_loss_tokens
        assert sum(int(b.routing_token_counts) for (b,) in compact) == update.global_input_tokens
        assert loader.state_dict() == before and [_batch_id(b) for (b,) in groups] == loader.seals
        loader.commit(update.step)
        assert loader.prepare_step() is None


@pytest.mark.parametrize("varlen", [False, True])
def test_exact_fit_and_independent_fallback_do_not_exchange_records(tmp_path, varlen):
    cfg, docs = _text(tmp_path, choose=8)
    width = sum(len(d) - 1 for d in docs[:2])
    with _reader(replace(cfg, varlen=varlen, global_batch_size=8), local=2, size=width) as loader:
        update, groups = _draw(loader)
        compact = compact_record_groups(groups, loader=loader, update=update, isolation="varlen" if varlen else "flex")
        assert update.gas == len(compact) == 4
        assert not compact[0][0].padding_mask.any()
        assert compact[2] is groups[2]  # This pair is wider than the context.
        for i, ((original,), (packed,)) in enumerate(zip(groups, compact, strict=True)):
            a, b = (len(d) - 1 for d in docs[2 * i : 2 * i + 2])
            if a + b > width:
                assert packed is original
                boundaries = [0, a, width, width + b, 2 * width]
            else:
                assert packed.input.numel() == width
                _check(original, packed)
                boundaries = [0, a, a + b] + ([width] if a + b < width else [])
            view = model_batch(packed, loader)
            if varlen:
                meta = VarlenInnerAttention.Config().build_attention_metadata(
                    view.positions, padding_mask=view.padding_mask, max_num_documents=None, max_context_length=width
                )
                assert meta.cu_seq_q.tolist() == boundaries
            else:
                assert view is packed
        loader.commit(update.step)


@pytest.mark.parametrize("chunks", [1, 2])
def test_varlen_uses_the_actual_local_extent_and_only_pads_for_loss_chunks(tmp_path, chunks):
    cfg, docs = _text(tmp_path, choose=8)
    width = sum(len(d) - 1 for d in docs[:2])
    with _reader(replace(cfg, varlen=True, global_batch_size=8), local=2, size=width) as loader:
        update, groups = _draw(loader)
        args = dict(loader=loader, update=update, isolation="varlen", loss_num_chunks=chunks)
        if width % chunks:
            assert compact_record_groups(groups, **args) is groups
        compact = compact_record_groups(groups, **args, variable_length=True)
        assert width < compact[2][0].input.numel() < 2 * width
        for i, ((original,), (packed,)) in enumerate(zip(groups, compact, strict=True)):
            a, b = (len(d) - 1 for d in docs[2 * i : 2 * i + 2])
            _check(original, packed)
            # An unchanged wave can have a padding suffix in *each* row.
            # Treating it as one flat extent would join those segments.
            with pytest.raises(ValueError, match="independent rows"):
                model_batch(original, loader, compact=True)
            extent = packed.input.numel()
            assert extent % chunks == 0 and 0 <= extent - a - b < chunks
            if extent % width:
                with pytest.raises(ValueError, match="whole"):
                    model_batch(packed, loader)
            view = model_batch(packed, loader, compact=True)
            meta = VarlenInnerAttention.Config().build_attention_metadata(
                view.positions, padding_mask=view.padding_mask, max_num_documents=None, max_context_length=width
            )
            assert meta.cu_seq_q.tolist() == [0, a, a + b] + ([extent] if extent > a + b else [])
            assert meta.max_q == meta.max_k == max(a, b) <= width
        loader.commit(update.step)


def test_balanced_placement_can_fit_a_previously_overflowing_pair(tmp_path):
    cfg, docs = _text(tmp_path, choose=8)
    cfg = replace(cfg, global_batch_size=8)
    lengths = [len(d) - 1 for d in docs]
    width = max(lengths) + min(lengths)
    with _reader(cfg, local=2, size=width) as original:
        control, groups = _draw(original)
        assert max(int(g[0].routing_token_counts) for g in groups) > width
        original.commit(control.step)
        state = original.state_dict()
    with _reader(cfg, local=2, size=width) as loader:
        update, groups = _draw(loader, record_isolation="flex")
        assert update == control
        compact = compact_record_groups(groups, loader=loader, update=update, isolation="flex")
        (waves,) = loader.record_placement
        assert sorted(i for wave in waves for i in wave) == list(range(len(docs)))
        for (before,), (packed,), ids in zip(groups, compact, waves, strict=True):
            assert packed.input.numel() == width
            _check(before, packed)
            expected = [t[0] for i in ids for t in docs[i][:-1]]
            assert packed.input[~packed.padding_mask].tolist() == expected
        loader.commit(update.step)
        assert state == loader.state_dict()


def _peers(rank, rendezvous, cfg, width, reference, final):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        # Balancing moves the unavoidable overflow from the last wave to the first.
        for isolation, overflow in ((None, 1), ("flex", 0)):
            with _reader(cfg, dp=2, rank=rank, size=width, local=2) as loader:
                update, groups = _draw(loader, record_isolation=isolation)
                args = dict(loader=loader, update=update, isolation="flex")
                compact = compact_record_groups(groups, **args)
                assert update.plan_digest == reference.plan_digest and update.row_hashes == reference.row_hashes
                assert update.gas == len(compact) == 2
                assert compact[overflow] is groups[overflow]
                other = 1 - overflow
                assert compact[other][0].input.numel() == width
                _check(groups[other][0], compact[other][0])
                assert sum(int(b.loss_token_counts) for (b,) in compact) == update.rank_losses[rank]
                assert sum(int(b.routing_token_counts) for (b,) in compact) == update.rank_inputs[rank]
                local = compact_record_groups(groups, **args, variable_length=True)
                for (original,), (packed,) in zip(groups, local, strict=True):
                    _check(original, packed)
                    assert not packed.padding_mask.any()
                if rank == 0:
                    assert local[overflow][0].input.numel() == width + 1
                else:
                    assert local[overflow][0].input.numel() <= width
                assert sum(g[0].input.numel() for g in local) == update.rank_inputs[rank]
                loader.commit(update.step)
                assert loader.state_dict() == final
    finally:
        dist.destroy_process_group()


def test_rank_with_spare_capacity_keeps_peer_shape_and_identical_cursor(tmp_path):
    cfg, docs = _text(tmp_path, choose=8)
    width = sum(len(d) - 1 for d in docs[:2])
    # Source row one is filtered. Rank zero gets rows 0/2 then 5/6,
    # differing only in the extra prompt token on row five.
    path = Path(cfg.streams[0].local)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first, reply = rows[0]["messages"]
    rows[5]["messages"] = [dict(first, content=first["content"] + " x"), reply]
    rows[6]["messages"] = rows[2]["messages"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    docs = [o.document for o in _documents(cfg, rows, width) if o.reason is None]
    cfg = replace(cfg, global_batch_size=8)
    with _reader(cfg, local=8, size=width) as control:
        reference, _ = _consume(control, docs, 0)
        final = control.state_dict()
    torch.multiprocessing.spawn(_peers, args=((tmp_path / "store").as_uri(), cfg, width, reference, final), nprocs=2)


@pytest.mark.parametrize("capacity", [1, 2])
def test_context_room_cannot_establish_isolation(tmp_path, capacity):
    cfg, docs = _text(tmp_path, choose=8)
    width = capacity * sum(len(d) - 1 for d in docs[:2])
    with _reader(cfg, local=2, size=width) as loader:
        update, groups = _draw(loader)
        assert compact_record_groups(groups, loader=loader, update=update, isolation=None) is groups
        compact = compact_record_groups(groups, loader=loader, update=update, isolation="flex")
        assert compact[0][0].input.numel() == width
        loader.commit(update.step)


def test_reject_mixed_updates_and_keep_unverified_layouts(tmp_path):
    cfg, _ = _text(tmp_path, choose=8)
    with _reader(cfg, local=2) as loader:
        first, old = _draw(loader)
        loader.commit(first.step)
        update, groups = _draw(loader)
        assert compact_record_groups(groups, loader=loader, update=update) is groups
        with pytest.raises(ValueError, match="bound attention backend"):
            compact_record_groups(groups, loader=loader, update=update, isolation="varlen")
        with pytest.raises(ValueError, match="active"):
            compact_record_groups(groups, loader=loader, update=first, isolation="flex")
        with pytest.raises(ValueError, match="different microbatch"):
            compact_record_groups(old, loader=loader, update=update, isolation="flex")
        (waves,) = loader.record_placement
        loader.record_placement = (waves[::-1],)
        with pytest.raises(ValueError, match="active"):
            compact_record_groups(groups, loader=loader, update=update, isolation="flex", variable_length=True)
        loader.record_placement = (waves,)
        loader.causal_rows = True
        assert compact_record_groups(groups, loader=loader, update=update, isolation="flex") is groups
        loader.causal_rows = False
        loader.visual = (None, 2, True)
        assert compact_record_groups(groups, loader=loader, update=update, isolation="flex") is groups


def test_keep_one_row_and_prefetched_consumer_independent(tmp_path):
    cfg, _ = _text(tmp_path, choose=8)
    with _reader(cfg, local=1) as loader:
        update, groups = _draw(loader)
        assert update.gas == 4
        assert compact_record_groups(groups, loader=loader, update=update, isolation="flex") is groups
        loader.commit(update.step)
    with _reader(cfg, local=2) as loader, _pipeline(loader) as pipe:
        update = pipe.prepare_step()
        batches = iter(pipe)
        groups = [[next(batches)] for _ in range(update.gas)]
        assert compact_record_groups(groups, loader=pipe, update=update, isolation="flex") is groups
        pipe.commit(update.step)
