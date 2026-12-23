"""Exercise the in-memory loader at TorchTitan 0.5's multimodal boundary."""

from types import SimpleNamespace

import pytest
import torch

from titaninfra.config.data import StreamConfig
from titaninfra.data import token_dataloader

_QWEN = {"<|vision_start|>": 10, "<|image_pad|>": 11, "<|vision_end|>": 12, "<|video_pad|>": 13}
_KIMI = {"<|media_start|>": 10, "<|media_pad|>": 11}


@pytest.mark.parametrize(
    "vocab,override,expect_mrope",
    [
        pytest.param(_QWEN, None, True, id="qwen35-auto"),
        pytest.param(_QWEN, False, False, id="qwen35-disabled"),
        pytest.param(_QWEN, True, True, id="qwen35-enabled"),
        pytest.param(_KIMI, None, False, id="kimi-auto"),
        pytest.param(_KIMI, True, False, id="kimi-no-vision-start"),
    ],
)
def test_image_positions_from_token_loader(monkeypatch, vocab, override, expect_mrope):
    # A 4x4 grid with spatial merge 2 occupies four tokens. A second
    # packed document starts after the image and resets all three axes.
    tokens = torch.tensor([10, 11, 11, 11, 11, 12, 7, 8])
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])
    patches = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
    item = {"input": tokens, "positions": positions, "pixel_values": patches, "grid_thw": [(1, 4, 4)]}
    monkeypatch.setattr(token_dataloader, "load_stream_rows", lambda stream: [object()])
    monkeypatch.setattr(token_dataloader, "pack_stream_pool", lambda *args, **kwargs: [(item, tokens.clone())])
    config = token_dataloader.TokenTextDataLoader.Config(
        streams=[StreamConfig(local="packed", stream_id="image")], shuffle=False,
    )
    options = {} if override is None else {"build_mrope_positions": override}
    loader = config.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=SimpleNamespace(get_vocab=lambda: vocab),
        max_context_length=8,
        num_tokens_per_microbatch=8,
        **options,
    )
    try:
        batch = next(iter(loader))
    finally:
        loader.close()
    assert torch.equal(batch.input, tokens)
    assert torch.equal(batch.positions, positions)
    assert torch.equal(batch.model_kwargs["pixel_values"], patches)
    assert batch.model_kwargs["grid_thw"].tolist() == [[1, 4, 4]]
    if expect_mrope:
        assert batch.model_kwargs["mrope_positions"].tolist() == [
            [0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1],
            [1, 2, 2], [3, 3, 3], [0, 0, 0], [1, 1, 1],
        ]
    else:
        assert "mrope_positions" not in batch.model_kwargs
