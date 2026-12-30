"""Finite message rows must survive a change between serial and split Grain workers."""

from contextlib import closing
from dataclasses import replace
from functools import partial
from io import BytesIO

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from transformers import PreTrainedTokenizerFast

from tests.data.test_split_decode import (
    INKLING2_ROOT,
    _binary_image_block,
    _inkling_tokenizer,
    _jpeg,
    _vision_tokenizer,
)
from titaninfra.config import Inkling2ImageBudgetConfig, PackStrategy, ResolutionPolicy, StreamConfig
from titaninfra.data import grain_workers
from titaninfra.data.cpu_affinity import available_cpus
from titaninfra.data.grain_loader import GrainLoader, _batch_id
from titaninfra.data.grain_workers import _stream_task_kinds, processor_key, streams
from titaninfra.data.inkling2_base import RECIPE

WIDTH = 512


def _base_processor():
    # Exercise the template-free wire with the shared local vocabulary.
    return PreTrainedTokenizerFast(
        tokenizer_file=str(INKLING2_ROOT / "tokenizer.json"),
        eos_token="<|endoftext|>",
        pad_token="<|unused|>",
        message_recipe=RECIPE,
    )


def _tagged_processor(recipe):
    processor = _vision_tokenizer()
    processor.init_kwargs["message_recipe"] = recipe
    return processor


def _stream(path, family="inkling2_loop", **quota):
    return StreamConfig(
        local=str(path),
        stream_id="diagrams",
        tokenizer_name=family,
        family=family,
        data_type="messages",
        pack_strategy="no_pack",
        resolution_policy=ResolutionPolicy(min_pixels=1),
        add_bos_eos=False,
        **quota,
    )


@pytest.mark.parametrize("family", ["inkling2_loop", "qwen3_5"])
def test_split_requires_independent_text_and_image_stages(family):
    for quota in ({"choose": 4}, {"repeat": 2.0}):
        stream = _stream("fixture", family, **quota)
        assert _stream_task_kinds(stream) == ("tokenize", "decode")
        assert _stream_task_kinds(stream.model_copy(update={"resolution_policy": None})) == ("tokenize",)
        with pytest.raises(ValueError, match="finite no_pack messages with choose/repeat"):
            stream.model_copy(update={"choose": None, "repeat": None})


@pytest.mark.parametrize("family", ["inkling2_loop", "qwen3_5"])
@pytest.mark.parametrize("proportion", [None, 1.0])
def test_unchecked_image_stream_without_quota_cannot_split(family, proportion):
    stream = _stream("fixture", family, choose=4)
    with pytest.raises(ValueError, match="finite no_pack messages with choose/repeat"):
        _stream("fixture", family, proportion=proportion)
    # Simulate damaged metadata outside the normal validated constructor and copy path.
    unchecked = StreamConfig.model_construct(**(dict(stream) | {"choose": None, "proportion": proportion}))
    assert _stream_task_kinds(unchecked) == ("multimodal_legacy",)


def test_changed_recipe_cannot_reopen_a_pinned_worker(tmp_path):
    path = tmp_path / "source.parquet"
    pq.write_table(pa.table({"messages": ["[]"]}), path)
    cfg = GrainLoader.Config(
        streams=[_stream(path, "qwen3_5", choose=1)],
        processors=[partial(_tagged_processor, "first")],
        asset_files=[(__file__,)],
        label_vocab_size=128,
    )
    original = streams(cfg)["diagrams"]
    changed = replace(cfg, pinned=(original.identity,), processors=[partial(_tagged_processor, "second")])
    with pytest.raises(ValueError, match="processor identity drift"):
        streams(changed)
    plain = _vision_tokenizer()
    key = processor_key(plain)
    plain.init_kwargs["message_recipe"] = "first"
    assert processor_key(plain) != key
    del plain.init_kwargs["message_recipe"]
    assert processor_key(plain) == key


def _png(color):
    buf = BytesIO()
    Image.new("RGBA", (64, 32), color).save(buf, format="PNG")
    return buf.getvalue()


def _config(path, selection, image=_jpeg):
    colors = ["red", "blue", "green", "yellow"]
    if selection == "repeat":
        colors = colors[:2]
    rows = [
        {
            "id": color,
            "messages": [
                {
                    "role": "user",
                    "blocks": [_binary_image_block(image(color)), {"type": "text", "text": "What color?"}],
                },
                {
                    "role": "assistant",
                    "blocks": [{"type": "thinking", "text": "Look at the image."}, {"type": "text", "text": color}],
                },
            ],
        }
        for color in colors
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    stream = _stream(path, **({"choose": 4} if selection == "choose" else {"repeat": 2.0}))
    return GrainLoader.Config(
        streams=[stream],
        processors=[_base_processor if selection == "choose" else _inkling_tokenizer],
        asset_files=[(str(INKLING2_ROOT / "tokenizer.json"),)],
        label_vocab_size=200058,
        pad_id=199998 if selection == "choose" else 199999,
        spatial_merge_size=1,
        budget_policy="cumulative",
        mode="strict",
        global_batch_size=2,
        shuffle=False,
        prefetch=2,
        worker_cpu_cores=2,
    )


def _open(cfg, tokenizer, workers):
    return closing(
        replace(cfg, num_workers=workers).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=tokenizer,
            vision_processor=None,
            max_context_length=WIDTH,
            num_tokens_per_microbatch=2 * WIDTH,
        )
    )


def _advance(loader):
    before = loader.state_dict()
    step = loader.prepare_step()
    assert step.gas == 1 and step.global_trajectories == len(step.row_hashes) == 2
    batch = next(iter(loader))
    assert loader.state_dict() == before
    grid = batch.model_kwargs["grid_thw"]
    pixels = batch.model_kwargs["pixel_values"]
    assert grid.shape == (2, 3)
    lengths = grid.prod(dim=1)
    first, second = pixels.split(lengths.tolist())
    assert not torch.equal(first, second)
    tokens = batch.input.view(2, WIDTH)
    assert tokens.eq(200054).sum(dim=1).tolist() == lengths.tolist()
    # The last EOS is shifted into labels, never copied into the next document.
    eos = 199999 if loader.cfg.pad_id == 199998 else 200006
    assert not tokens.eq(eos).any()
    assert (batch.labels.view(2, WIDTH).eq(eos).sum(dim=1) == 1).all()
    assert batch.input[batch.padding_mask].eq(loader.cfg.pad_id).all()
    assert batch.labels[batch.padding_mask].eq(-100).all()
    assert batch.labels.view(2, WIDTH).ne(-100).any(dim=1).all()
    assert int(batch.labels.ne(-100).sum()) == step.global_loss_tokens
    assert int((~batch.padding_mask).sum()) == step.global_input_tokens
    result = step.plan_digest, step.row_hashes, step.realized_digest, _batch_id(batch)
    loader.commit(step.step)
    return result


def _check_dispatch(loader, workers):
    stats = loader.worker_stats
    assert all(p["requested_workers"] == workers for p in stats["pools"].values())
    if workers == 0:
        assert not loader.workers.split_enabled
        assert all(p["reason"] == "explicit_inline" for p in stats["pools"].values())
        assert stats["stages"]["_run"]["completed"] > 0
        return
    if workers is None:
        assert all(p["reason"] == "auto_split" for p in stats["pools"].values())
    assert loader.workers.split_streams == {"diagrams"}
    assert loader.workers.pool is not loader.workers.multimodal_pool
    assert set(loader.workers.normal_cpus).isdisjoint(loader.workers.multimodal_cpus)
    assert stats["tasks"]["multimodal_legacy"]["submitted"] == 0
    for stage in ("_split_text_run", "_split_image_run", "_split_finish_run"):
        assert stats["stages"][stage]["completed"] > 0
        assert not stats["stages"][stage]["failed"]


@pytest.mark.skipif(len(available_cpus()) < 2, reason="two distinct worker CPU domains required")
@pytest.mark.parametrize(
    "selection,workers,resumed_workers",
    [
        ("choose", 0, 1),
        ("repeat", 1, 0),
        pytest.param("choose", None, None, marks=pytest.mark.skipif(
            len(available_cpus()) < 3, reason="automatic split leaves one core for training",
        )),
    ],
)
def test_record_resume_across_serial_and_split_pools(tmp_path, monkeypatch, selection, workers, resumed_workers):
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    cfg = _config(tmp_path / "images.parquet", selection, image=_png if workers is None else _jpeg)
    if workers is None:
        cfg = replace(cfg, worker_cpu_cores=3)
    tokenizer = cfg.processors[0]()
    with _open(cfg, tokenizer, workers) as original:
        assert original.main_steps == 2
        first = _advance(original)
        cursor = original.state_dict()
        expected = _advance(original)
        # One row per record even when both documents easily fit a single row.
        assert (first[-1] == expected[-1]) == (selection == "repeat")
        final = original.state_dict()
        _check_dispatch(original, workers)
    if resumed_workers is None:
        monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
    with _open(cfg, tokenizer, resumed_workers) as resumed:
        resumed.load_state_dict(cursor)
        assert resumed.state_dict() == cursor
        assert _advance(resumed) == expected
        assert resumed.state_dict() == final
        if resumed_workers is None:
            assert resumed.workers.pool is None and resumed.workers.multimodal_pool is None
            for pool in resumed.worker_stats["pools"].values():
                assert pool["reason"] == "memory_limit" and pool["requested_workers"] is None
        else:
            _check_dispatch(resumed, resumed_workers)


@pytest.mark.skipif(len(available_cpus()) < 2, reason="two distinct worker CPU domains required")
def test_packed_png_probe_delivers_once_on_the_same_decode_worker(tmp_path, monkeypatch):
    cfg = _config(tmp_path / "diagrams.parquet", "choose", image=_png)
    stream = cfg.streams[0].model_copy(update={"pack_strategy": PackStrategy.FULL_SAMPLE})
    budgeted = stream.model_copy(update={
        "image_budget": Inkling2ImageBudgetConfig(max_tokens_per_image=1, max_tokens_total=1),
    })
    assert _stream_task_kinds(budgeted) == ("multimodal_legacy",)
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    cfg = replace(cfg, streams=[stream], global_batch_size=1)
    tokenizer = cfg.processors[0]()

    def delivery(workers):
        with closing(replace(cfg, num_workers=workers).build(
            dp_world_size=1, dp_rank=0, tokenizer=tokenizer, vision_processor=None,
            max_context_length=WIDTH, num_tokens_per_microbatch=WIDTH,
        )) as loader:
            assert loader.main_steps == 1
            before = loader.worker_stats["cache"][stream.stream_id]
            if workers:
                assert before["records"] == 4 and 0 < before["resident_bytes"] <= before["capacity_bytes"]
            else:
                assert before["records"] == before["capacity_bytes"] == 0
            step = loader.prepare_step()
            assert step.gas == len(step.row_hashes) == 1 and step.global_trajectories == 4
            batch = next(iter(loader))
            assert batch.model_kwargs["grid_thw"].tolist() == [[1, 1, 2]] * 4
            assert batch.input.eq(200054).sum().item() == 8
            assert batch.labels.ne(-100).sum().item() == step.global_loss_tokens
            loader.commit(step.step)
            _check_dispatch(loader, workers)
            after = loader.worker_stats["cache"][stream.stream_id]
            assert after["materialization"] == "streaming" and not after["prepared_rows"]
            assert after["hits"] == (4 if workers else 0)
            assert after["resident_bytes"] == after["records"] == 0
            if workers:
                assert after["misses"] == before["misses"]
            return step.plan_digest, step.realized_digest, _batch_id(batch), loader.state_dict()

    assert delivery(0) == delivery(1)
