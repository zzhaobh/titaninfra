"""Ordered finite message batches through the real Grain workers and collators."""

import io
import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
from PIL import Image

from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_sources import RawRow
from titaninfra.engine.grain import Processor

_SIZE = 128
_ASSETS = Path(__file__).parent / "fixtures/tokenizers"


def _text(tmp_path, **quota):
    path = tmp_path / "messages.jsonl"
    # Filter the oversized second example before counting complete records.
    lengths = (36, 512, 1, 13, 5, 48, 2, 23, 4)
    rows = [
        dict(
            id=f"row-{i}",
            messages=[
                dict(role="user", content=" x" * n),
                dict(role="assistant", content=" yes" * (1 + i % 4)),
            ],
        )
        for i, n in enumerate(lengths)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stream = StreamConfig(
        stream_id="chat",
        local=str(path),
        family="qwen3",
        tokenizer_name="qwen3",
        data_type="messages",
        pack_strategy="no_pack",
        **quota,
    )
    root = _ASSETS / "qwen3"
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(root), True)],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=152064,
        global_batch_size=4,
        mode="strict",
        budget_policy="cumulative",
        shuffle=False,
        window=2,
    )
    gold = _documents(cfg, rows, _SIZE)
    assert [o.reason for o in gold] == [None, "overlength"] + [None] * 7
    return cfg, [o.document for o in gold if o.reason is None]


def _documents(cfg, rows, size):
    return process_window(
        [RawRow("independent", i, row) for i, row in enumerate(rows)],
        cfg.streams[0],
        cfg.processors[0](),
        seq_len=size,
        epoch=0,
        start_ordinal=0,
    )


def _reader(cfg, *, dp=1, rank=0, local=4, size=_SIZE):
    return closing(
        cfg.build(
            dp_world_size=dp,
            dp_rank=rank,
            tokenizer=cfg.processors[0]() if cfg.streams[0].resolution_policy is not None else None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=local * size,
        )
    )


def _consume(reader, docs, step):
    """Verify each shifted label and each input in its source slot, even for unequal lengths."""
    before = reader.state_dict()
    update = reader.prepare_step()
    assert update.step == step and update.gas == 1
    assert update.global_trajectories == len(docs)
    assert update.physical_slots == reader.size * len(docs) and update.dummy_slots == 0
    assert update.in_row_padding == update.physical_slots - update.global_input_tokens > 0
    batch = next(iter(reader))
    assert reader.state_dict() == before
    start = reader.dp_rank * reader.m
    for i, doc in enumerate(docs[start : start + reader.m]):
        tokens = getattr(doc, "tokens", doc)
        length = len(tokens) - 1
        pad = reader.size - length
        part = slice(i * reader.size, (i + 1) * reader.size)
        assert batch.input[part].tolist() == [t[0] for t in tokens[:-1]] + [reader.cfg.pad_id] * pad
        assert batch.labels[part].tolist() == [t[1] for t in tokens[1:]] + [-100] * pad
        assert batch.positions[part].tolist() == list(range(length)) + [-1] * pad
        assert batch.padding_mask[part].tolist() == [False] * length + [True] * pad
        weights = [t[2] if len(t) == 3 else float(t[1] != -100) for t in tokens[1:]]
        assert batch.model_kwargs["loss_kwargs"]["loss_weights"][part].tolist() == weights + [0.0] * pad
    assert int(batch.loss_token_counts) == update.rank_losses[reader.dp_rank]
    assert int((~batch.padding_mask).sum()) == update.rank_inputs[reader.dp_rank]
    assert update.global_loss_tokens == sum(sum(t[1] != -100 for t in getattr(d, "tokens", d)[1:]) for d in docs)
    assert update.global_input_tokens == sum(len(getattr(d, "tokens", d)) - 1 for d in docs)
    reader.commit(step)
    return update, batch


@pytest.mark.parametrize("quota", [{"choose": 8}, {"repeat": 1.5}])
def test_ordered_records_real_labels_and_repeat_restore(tmp_path, quota):
    cfg, admitted = _text(tmp_path, **quota)
    expected = admitted if "choose" in quota else admitted + admitted[:4]
    with _reader(cfg) as loader:
        assert loader.main_steps == len(expected) // 4
        data = json.loads(loader.state_dict()["data_plan"])
        lengths = [len(doc) - 1 for doc in expected]
        assert data["record_batch_size"] == 4 and data["finite_budget"] == [sum(lengths), max(lengths)]
        _consume(loader, expected[:4], 0)
        for step in range(1, loader.main_steps):
            state = loader.state_dict()
            step_docs = expected[step * 4 : step * 4 + 4]
            with _reader(replace(cfg, num_workers=1)) as resumed:
                resumed.load_state_dict(state)
                reference, _ = _consume(loader, step_docs, step)
                actual, _ = _consume(resumed, step_docs, step)
                assert actual == reference
                assert resumed.state_dict() == loader.state_dict()
        assert loader.prepare_step() is None


def _mutate(state, **fields):
    data = json.loads(state["data_plan"])
    del data["checksum"]
    for name, value in fields.items():
        if value is ...:
            del data[name]
        else:
            data[name] = value
    data["checksum"] = digest(data)
    return {"data_plan": json.dumps(data, sort_keys=True, separators=(",", ":")).encode()}


def test_cursor_marker_is_mandatory_only_for_record_batches(tmp_path):
    cfg, docs = _text(tmp_path, choose=8)
    with _reader(cfg) as loader:
        _consume(loader, docs[:4], 0)
        state = loader.state_dict()
        for marker in (..., None, 2, 4.0, True):
            with pytest.raises(ValueError, match="record_batch_size"):
                loader.load_state_dict(_mutate(state, record_batch_size=marker))
            assert loader.state_dict() == state
        total, longest = json.loads(state["data_plan"])["finite_budget"]
        with pytest.raises(ValueError, match="drift"):
            loader.load_state_dict(_mutate(state, finite_budget=[total + 1, longest]))
        _consume(loader, docs[4:], 1)

    stream = StreamConfig.model_validate({**cfg.streams[0].model_dump(), "pack_strategy": "full_sample"})
    with _reader(replace(cfg, streams=[stream])) as legacy:
        old = legacy.state_dict()
        assert "record_batch_size" not in json.loads(old["data_plan"])
        with pytest.raises(ValueError, match="record_batch_size"):
            legacy.load_state_dict(_mutate(old, record_batch_size=4))
        legacy.load_state_dict(old)
        assert old == legacy.state_dict()


def test_rejects_partial_or_unsupported_batches(tmp_path):
    cfg, _ = _text(tmp_path, choose=7)
    for count in (4, 8):
        with pytest.raises(ValueError, match="complete record batches"), _reader(replace(cfg, global_batch_size=count)):
            pytest.fail("an incomplete tail was accepted")
    for changes in (
        {"global_batch_size": 6},
        {"global_batch_size": -1},
        {"global_batch_size": -1, "saved_target": 4 * _SIZE},
        {"shuffle": True},
        {"calibration": 1},
        {"mode": "infinite"},
        {"causal_rows": True},
        {"prefix": cfg},
    ):
        with pytest.raises(ValueError, match="finite no_pack"), _reader(replace(cfg, **changes)):
            pytest.fail(f"unsupported combination {changes.keys()} was accepted")


def _ordered_peers(rank, store, cfg, docs, saved, expected_hashes, final):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with _reader(cfg, dp=2, rank=rank, local=2) as loader:
            loader.load_state_dict(saved)
            actual, _ = _consume(loader, docs, 1)
            assert actual.row_hashes == expected_hashes
            assert loader.state_dict() == final
            assert loader.prepare_step() is None
    finally:
        dist.destroy_process_group()


def test_dp1_checkpoint_to_dp2_contiguous_slices(tmp_path):
    cfg, docs = _text(tmp_path, choose=8)
    with _reader(cfg) as loader:
        _consume(loader, docs[:4], 0)
        saved = loader.state_dict()
        expected, _ = _consume(loader, docs[4:], 1)
        final = loader.state_dict()
    torch.multiprocessing.spawn(
        _ordered_peers,
        args=((tmp_path / "store").as_uri(), cfg, docs[4:], saved, expected.row_hashes, final),
        nprocs=2,
    )


def test_mini_base_repeat_keeps_both_image_waves_before_commit(tmp_path):
    from tests.test_grain_record_workers import WIDTH, _advance, _config, _png
    from titaninfra.data.grain_loader import _batch_id

    cfg = replace(_config(tmp_path / "base.parquet", "choose", _png), num_workers=0, moe=True)
    # The one-wave control checks real Base pixels, placeholders, EOS and loss masks.
    with _reader(cfg, local=2, size=WIDTH) as baseline:
        expected = [_advance(baseline)[-1] for _ in range(2)]
        assert expected[0] != expected[1]
    stream = cfg.streams[0].model_copy(update={"choose": None, "repeat": 4})
    with _reader(replace(cfg, streams=[stream], global_batch_size=4), local=2, size=WIDTH) as loader:
        assert loader.main_steps == 4
        for step in range(loader.main_steps):
            saved = loader.state_dict()
            update = loader.prepare_step()
            assert (update.step, update.gas, update.global_trajectories, update.dummy_slots) == (step, 2, 4, 0)
            batches = iter(loader)
            inputs = labels = 0
            for expected_id in expected:
                batch = next(batches)
                assert _batch_id(batch) == expected_id
                inputs += int((~batch.padding_mask).sum())
                labels += int(batch.labels.ne(-100).sum())
                assert loader.state_dict() == saved
            assert (update.global_input_tokens, update.global_loss_tokens) == (inputs, labels)
            loader.commit(step)
        assert loader.prepare_step() is None


def test_inkling_images_remain_attached_to_owned_record_across_workers(tmp_path):
    from recipes.inkling2_mini.sft import model
    from titaninfra.config._grain_inputs import grain_inputs

    rows = []
    for i, color in enumerate(("red", "blue", "green", "orange")):
        buf = io.BytesIO()
        Image.new("RGB", (80, 40), color).save(buf, format="PNG")
        image = {"type": "image", "source": {"type": "bytes", "data": buf.getvalue()}}
        rows.append(
            {
                "messages": [
                    {"role": "user", "blocks": [image, {"type": "text", "text": "Count the sides."}]},
                    {
                        "role": "assistant",
                        "blocks": [
                            {"type": "thinking", "text": "A triangle."},
                            {"type": "text", "text": "3" * (i + 1)},
                        ],
                    },
                ]
            }
        )
    path = tmp_path / "images.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    inputs = grain_inputs(model)
    stream = inputs.bind(
        StreamConfig(
            local=str(path),
            stream_id="images",
            data_type="messages",
            pack_strategy="no_pack",
            repeat=1,
            resolution_policy=inputs.native_resolution(),
            sft_mask_mode="manual",
            thinking_scale=0.25,
        )
    )
    root = _ASSETS / "inkling2_loop"
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(root), True)],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=200058,
        pad_id=199999,
        spatial_merge_size=1,
        global_batch_size=2,
        budget_policy="cumulative",
        shuffle=False,
        moe=True,
    )
    docs = [row.document for row in _documents(cfg, rows, 512)]
    assert not torch.equal(docs[0].images[0], docs[1].images[0])
    with _reader(cfg, local=2, size=512) as loader:
        _, batch = _consume(loader, docs[:2], 0)
        assert torch.equal(batch.model_kwargs["pixel_values"], torch.cat([d.images[0] for d in docs[:2]]))
        state = loader.state_dict()
        reference, _ = _consume(loader, docs[2:], 1)
    with _reader(replace(cfg, num_workers=1), local=2, size=512) as resumed:
        resumed.load_state_dict(state)
        update, batch = _consume(resumed, docs[2:], 1)
        assert update == reference
        assert torch.equal(batch.model_kwargs["pixel_values"], torch.cat([d.images[0] for d in docs[2:]]))
        assert batch.model_kwargs["grid_thw"].tolist() == [[1, 1, 2]] * 2
        assert resumed.prepare_step() is None
    with pytest.raises(ValueError, match="image no_pack"), _reader(cfg.for_validation(-1), local=2, size=512):
        pytest.fail("unsupported image validation was accepted")
