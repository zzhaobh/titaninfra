"""A5: check shuffled document order across independent Grain loaders."""

import json
from contextlib import closing

import pytest
import torch

from tests.test_grain_loader import config
from titaninfra.config.data import StreamConfig


@pytest.fixture
def stream(tmp_path):
    path = tmp_path / "order.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for i in range(20):
            text = chr(65 + i) + "ab" * 256
            print(json.dumps({"text": text}), file=out)
    return StreamConfig(
        local=str(path), stream_id="order", tokenizer_name="test", add_bos_eos=False, pack_strategy="hard_truncate"
    )


def _batches(stream, seed):
    cfg = config(stream, seed=seed, shuffle=True, steps=10, global_batch_size=2)
    batches = []
    seen = []
    with closing(
        cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=512, num_tokens_per_microbatch=1024)
    ) as loader:
        it = iter(loader)
        for step in range(10):
            update = loader.prepare_step()
            assert update.step == step and update.gas == 1
            assert update.global_input_tokens == update.global_loss_tokens == 1024
            batch = next(it)
            assert not batch.padding_mask.any() and int(batch.loss_token_counts) == 1024
            assert batch.positions.equal(torch.arange(512).repeat(2))
            inputs = batch.input.view(2, 512).tolist()
            labels = batch.labels.view(2, 512).tolist()
            for x, y in zip(inputs, labels, strict=True):
                seen.append(x[0])
                assert x[1:] == y[:-1] and y == [97, 98] * 256
            batches.append((inputs, labels))
            loader.commit(step)
            assert loader.index == step + 1
    assert sorted(seen) == list(range(65, 85))
    return batches


class TestA5DataOrder:
    def test_deterministic_with_same_seed(self, stream):
        assert _batches(stream, 42) == _batches(stream, 42)

    def test_different_seed_different_order(self, stream):
        first = _batches(stream, 42)
        second = _batches(stream, 99)
        assert any(a[0] != b[0] for a, b in zip(first[:5], second[:5], strict=True))
