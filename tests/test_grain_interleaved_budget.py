"""Fixed-step interleaved pretraining, alone and mixed with hard-truncated text."""

import json
from contextlib import closing
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tests.data.test_split_decode import _jpeg, _vision_tokenizer
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.config._grain_inputs import GrainInputs
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_plan import Planner
from titaninfra.data.grain_processors import processor_for, tokenizer_assets
from titaninfra.data.grain_workers import streams as open_streams

WIDTH = 16


def _config(root, mixed):
    # Use the Qwen processor and merge geometry with a small, EOS-only vocabulary.
    assets = root / "assets"
    hf = _vision_tokenizer()
    hf.bos_token = None
    hf.add_tokens(["<|video_pad|>"])
    hf.save_pretrained(assets)
    inputs = GrainInputs("qwen3_5", "qwen3_5")
    files, tokenizer = tokenizer_assets(inputs, assets)
    images = root / "images.parquet"
    rows = [
        dict(id=i, text_segments=["q", "a"], images=[_jpeg(color)], image_positions=[1])
        for i, color in enumerate(("red", "blue", "red", "blue"))
    ]
    pq.write_table(pa.Table.from_pylist(rows), images)
    streams = [StreamConfig(
        local=str(images), stream_id="vlm", family="qwen3_5", tokenizer_name="qwen3_5",
        resolution_policy=ResolutionPolicy(min_pixels=256, max_pixels=1048576),
        pack_strategy="full_sample", proportion=0.5 if mixed else None,
    )]
    if mixed:
        # Each pass contributes 13 + 13 image inputs and 16 + 10 plain ones.
        text = root / "text.jsonl"
        text.write_text(json.dumps({"text": " ".join(["q"] * 27)}) + "\n")
        streams.append(StreamConfig(
            local=str(text), stream_id="deepseek", family="qwen3_5", tokenizer_name="qwen3_5",
            pack_strategy="hard_truncate", proportion=0.5,
        ))
    cfg = GrainLoader.Config(
        streams=streams, processors=[processor_for(s, inputs, assets) for s in streams],
        asset_files=[files] * len(streams), label_vocab_size=len(tokenizer),
        stream_loss_ids=tuple(s.resolve_stream_id() for s in streams),
        steps=15, global_batch_size=2, mode="infinite", budget_policy="cumulative", shuffle=False,
    )
    return cfg, tokenizer


def _open(cfg, tokenizer):
    return closing(cfg.build(
        dp_rank=0, dp_world_size=1, tokenizer=tokenizer, max_context_length=WIDTH, num_tokens_per_microbatch=WIDTH,
    ))


def _consume(loader, tokenizer):
    before = loader.state_dict()
    update = loader.prepare_step()
    refs = loader.planner.refs
    for ref in refs:
        if ref.row.stream_id == "vlm":
            assert [(s.start, s.stop) for s in ref.spans] == [(0, 7), (0, 7)]
    counts = {sid: [0, 0, 0] for sid in loader.cfg.stream_loss_ids}
    iterator = iter(loader)
    for _ in range(update.gas):
        batch = next(iterator)
        kw = batch.model_kwargs
        keep = ~batch.padding_mask
        owners = kw["loss_kwargs"]["stream_ids"]
        assert torch.equal(owners.eq(-1), batch.padding_mask)
        (index,) = owners[keep].unique().tolist()
        sid = loader.cfg.stream_loss_ids[index]
        counts[sid][0] += int(keep.sum())
        counts[sid][1] += int(batch.labels.ne(-100).sum())
        if sid == "vlm":
            ids = tokenizer.get_vocab()
            start, pad, end = (ids[t] for t in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
            tokens = [ids["q"], start, pad, pad, end, ids["a"], tokenizer.eos_token_id] * 2
            labels = [ids["q"], -100, -100, -100, -100, ids["a"], tokenizer.eos_token_id] * 2
            assert batch.input[keep].tolist() == tokens[:-1]
            assert batch.labels[keep].tolist() == labels[1:]
            assert batch.positions[keep].tolist() == [*range(7), *range(6)]
            assert kw["mrope_positions"].shape == (WIDTH, 3)
            assert kw["grid_thw"].tolist() == [[1, 2, 4]] * 2
            pixels = kw["pixel_values"]
            assert len(pixels) == 16 and not torch.equal(pixels[:8], pixels[8:])
        else:
            assert "pixel_values" not in kw and "grid_thw" not in kw
            assert torch.equal(batch.labels.ne(-100), keep)
    assert update.per_stream == {sid: tuple(values) for sid, values in counts.items()}
    assert update.global_input_tokens == sum(x for x, _, _ in counts.values())
    assert update.global_loss_tokens == sum(y for _, y, _ in counts.values())
    assert not update.global_trajectories and loader.state_dict() == before
    loader.commit(update.step)
    return update, refs


@pytest.mark.parametrize("mixed", [False, True], ids=["pretrain37", "pretrain38"])
def test_whole_images_and_shifted_input_budget_survive_epoch_and_resume(tmp_path, monkeypatch, mixed):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg, tokenizer = _config(tmp_path, mixed)
    with _open(cfg, tokenizer) as live:
        assert live.planner.mix_unit == ("input_tokens" if mixed else "row")
        total = 0
        sizes = set()
        for step in range(1, 16):
            saved = live.state_dict()
            update, refs = _consume(live, tokenizer)
            total += update.global_input_tokens
            sizes.add(update.global_input_tokens)
            assert -WIDTH <= 2 * (total - step * cfg.global_batch_size * WIDTH) < WIDTH
            if mixed and step == 1:
                assert update.per_stream == {"vlm": (13, 5, 0), "deepseek": (16, 16, 0)}
                assert json.loads(live.state_dict()["data_plan"])["occurrences"]["deepseek"]["partial_tokens"] == 17
            if step in (2, 15):
                with _open(replace(cfg, window=1, lookahead=1), tokenizer) as restored:
                    restored.load_state_dict(saved)
                    assert _consume(restored, tokenizer) == (update, refs)
                    assert restored.state_dict() == live.state_dict()
        assert live.prepare_step() is None and len(sizes) > 1
        if mixed:
            trained = live.planner.trained
            assert abs(trained["vlm"].input_tokens - trained["deepseek"].input_tokens) <= WIDTH
            assert trained["vlm"].loss_tokens < trained["deepseek"].loss_tokens


def test_interleaved_cumulative_rows_require_fixed_infinite_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg, _ = _config(tmp_path, True)
    visual, text = open_streams(cfg).values()
    plain = replace(text, config=text.config.model_copy(update={"pack_strategy": "full_sample"}))
    finite = replace(visual, config=visual.config.model_copy(update={"proportion": None, "choose": 1}))
    options = dict(seq_len=WIDTH, target=2 * WIDTH, steps=15, mode="infinite", budget_policy="cumulative")
    for streams, change in (
        ([visual], dict(mode="strict")),
        ([visual], dict(steps=None)),
        ([visual], dict(calibration=1)),
        ([visual, plain], {}),
        ([text], {}),
        ([finite], dict(steps=None, mode="strict")),
    ):
        with pytest.raises(ValueError, match="invalid cumulative budget"):
            Planner(streams, **(options | change))
