"""Stream ownership must follow the real row order without changing replay."""

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from titaninfra.config import StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_trim import _trim_batch
from titaninfra.data.multimodal.mm_collate import MMCollator
from titaninfra.data.token_collators import attach_stream_ids

_IDS = ("z", "a")  # Deliberately different from sorted order.


class _Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def _streams(path, *, short=False):
    streams = []
    for sid, text in zip(_IDS, ("ABC", "xyzab"), strict=True):
        file = path / f"{sid}.parquet"
        pq.write_table(pa.table({"text": [text] * (1 if short else 24)}), file)
        streams.append(
            StreamConfig(
                local=str(file),
                stream_id=sid,
                tokenizer_name="test",
                add_bos_eos=False,
                pack_strategy="no_pack" if short else "hard_truncate",
                proportion=0.5,
            )
        )
    return streams


def _build(cfg, *, rows=2, rank=0, dp=1):
    args = dict(
        dp_world_size=dp, dp_rank=rank, tokenizer=_Text(), max_context_length=5, num_tokens_per_microbatch=rows * 5
    )
    if isinstance(cfg, GrainLoader.Config):
        return closing(cfg.build(vision_processor=None, **args))
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    return closing(TokenTextDataLoader(cfg, **args))


def _check(batch):
    ids = batch.as_input_dict()["loss_kwargs"]["stream_ids"]
    assert ids.dtype == torch.int32 and ids.shape == batch.labels.shape
    # Every uppercase token is from z, every lowercase token from a.
    expected = batch.input.ge(ord("a")).int().masked_fill(batch.padding_mask, -1)
    assert torch.equal(ids, expected)
    valid = batch.labels.ne(-100)
    assert torch.equal(ids[valid], batch.labels[valid].ge(ord("a")).int())
    return ids[valid]


def _grain(streams):
    return GrainLoader.Config(
        streams=streams,
        processors=[_Text, _Text],
        asset_files=[(__file__,)] * 2,
        label_vocab_size=256,
        steps=2,
        shuffle=True,
        lookahead=1,
        stream_loss_ids=_IDS,
    )


def test_grain_mixed_ledger_seals_and_cursor(tmp_path):
    cfg = _grain(_streams(tmp_path))
    with _build(cfg) as tracked, _build(replace(cfg, stream_loss_ids=())) as plain:
        for _ in range(2):
            update = tracked.prepare_step()
            assert plain.prepare_step() == update
            observed = []
            left, right = iter(tracked), iter(plain)
            for _ in range(update.gas):
                batch, original = next(left), next(right)
                assert torch.equal(batch.labels, original.labels) and torch.equal(batch.input, original.input)
                assert "stream_ids" not in original.model_kwargs.get("loss_kwargs", {})
                observed.append(_check(batch))
            counts = torch.bincount(torch.cat(observed).long(), minlength=2)
            assert counts.tolist() == [update.per_stream[s].loss_tokens for s in _IDS]
            for loader in (tracked, plain):
                loader.commit(update.step)
            assert tracked.state_dict() == plain.state_dict()


def test_grain_validation_reorders_and_pads_rows(tmp_path):
    cfg = _grain(_streams(tmp_path, short=True)).for_validation(-1)
    with _build(cfg, rows=3) as loader:
        update = loader.prepare_step()
        batch = next(iter(loader))
        assert _check(batch).tolist() == [1] * 4 + [0] * 2
        assert update.dummy_slots == 5 and update.global_loss_tokens == 6


def test_grain_stream_ids_are_sealed(tmp_path):
    with _build(_grain(_streams(tmp_path))) as loader:
        loader.prepare_step()
        loader.batches[0].model_kwargs["loss_kwargs"]["stream_ids"].fill_(-1)
        with pytest.raises(ValueError):
            next(iter(loader))


@pytest.mark.parametrize("rank", [0, 1])
def test_preload_true_dp_draw_short_rows_and_restore(tmp_path, rank):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    cfg = TokenTextDataLoader.Config(
        streams=_streams(tmp_path, short=True),
        mix_unit="row",
        shuffle_seed=1,
        stream_loss_ids=_IDS,
    )
    with _build(cfg, rank=rank, dp=2) as tracked, _build(replace(cfg, stream_loss_ids=()), rank=rank, dp=2) as plain:
        batch = next(tracked)
        other = next(plain)
        assert torch.equal(batch.labels, other.labels) and "stream_ids" not in other.model_kwargs.get("loss_kwargs", {})
        expected = [0, 0, 1, 1, 1, 1] if rank == 0 else [1, 1, 1, 1, 0, 0]
        assert _check(batch).tolist() == expected
        saved = plain.state_dict()
        assert saved == tracked.state_dict()
        expected_next = _check(next(tracked))
        tracked.load_state_dict(saved)
        assert torch.equal(_check(next(tracked)), expected_next)


@pytest.mark.parametrize("ids", [("a", "z"), ("a", "a"), ("z",)])
def test_grain_rejects_inconsistent_display_order_before_read(tmp_path, ids):
    streams = [StreamConfig(local=str(tmp_path / sid), stream_id=sid, proportion=0.5) for sid in _IDS]
    cfg = replace(_grain(streams), stream_loss_ids=ids)
    with pytest.raises(ValueError, match="stream_loss_ids"):
        _build(cfg)


def test_multimodal_trim_preserves_shifted_ids_and_ignored_prompt():
    tokenizer = SimpleNamespace(get_vocab=lambda: {"<|unused_200054|>": 200054})
    collate = MMCollator(
        tokenizer,
        num_tokens_per_microbatch=8,
        max_context_length=8,
        pad_id=0,
        spatial_merge_size=1,
        build_mrope_positions=False,
    )
    item = dict(
        input=torch.tensor([1, 200054, 4]),
        positions=torch.arange(3),
        grid_thw=[(1, 1, 1)],
        pixel_values=torch.zeros((1, 40, 40, 3)),
        loss_weights=torch.tensor([0.0, 0.0, 0.5]),
    )
    batch = collate([(item, torch.tensor([-100, -100, 9]))])
    attach_stream_ids(batch, [(1, 3)])
    row = SimpleNamespace(input_tokens=3, loss_tokens=1, visual_patches=1)
    trimmed = _trim_batch(batch, row, size=8, width=4, pad_id=0, slots=torch.arange(8))
    loss = trimmed.model_kwargs["loss_kwargs"]
    assert loss["stream_ids"].tolist() == [1, 1, 1, -1]
    assert loss["loss_weights"].tolist() == [0.0, 0.0, 0.5, 0.0]
    batch.model_kwargs["loss_kwargs"]["stream_ids"][-1] = 0
    with pytest.raises(ValueError, match="stream_ids"):
        _trim_batch(batch, row, size=8, width=4, pad_id=0, slots=torch.arange(8))
