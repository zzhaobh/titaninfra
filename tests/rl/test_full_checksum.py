"""Byte parity for the optional complete vLLM worker checksum."""

import hashlib

import pytest
import torch

from titaninfra.rl.backends.vllm.full_checksum import MAX_BUFFER_BYTES, _checksum_items, full_checksum


def _reference(weights, prefix):
    return {
        prefix + name: hashlib.sha256(weight.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()).hexdigest()
        for name, weight in weights
    }


def test_profiles_exact_stock_bytes_order_and_inventory():
    raw = torch.tensor([0, -(1 << 31), 0x7FC00001, 0x7FC00002, 0x3F800000, 0x3F800001], dtype=torch.int32)
    weights = [
        ("z", raw.view(torch.float32).view(2, 3).transpose(0, 1)),
        ("scalar", torch.tensor(2, dtype=torch.bfloat16)),
        ("empty", torch.empty((0, 4), dtype=torch.float16)),
        ("bytes", torch.arange(31, dtype=torch.uint8)),
    ]
    prefix = "dp0:pp0:pcp0:tp0:"
    expected = _reference(weights, prefix)
    digests, timings = _checksum_items(iter(weights), prefix=prefix)
    assert digests == expected
    assert list(digests) == list(expected)
    assert timings["tensor_bytes"] == 57
    assert timings["tensors"] == 4
    assert timings["pinned_host_bytes"] == 0
    assert timings["blocking_copy_seconds"] >= 0
    assert timings["host_layout_seconds"] >= 0
    assert timings["cpu_hash_seconds"] >= 0


def test_pinned_mode_uses_exact_cpu_fallback():
    initial = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
    before, _ = _checksum_items([("model.weight", initial)], mode="profile")
    actual, stats = _checksum_items([("model.weight", initial)], mode="pinned", buffer_bytes=3)
    assert actual == before
    assert stats["pinned_tensors"] == stats["pinned_host_bytes"] == 0
    assert stats["copy_batches"] == 0


@pytest.mark.parametrize("size", [False, 0, -1, 1.0, MAX_BUFFER_BYTES + 1])
def test_rejects_invalid_or_unbounded_staging_size(size):
    with pytest.raises(ValueError, match="buffer_bytes"):
        _checksum_items([], mode="pinned", buffer_bytes=size)


def test_full_inventory_rejects_duplicate_leaf_keys():
    tensor = torch.zeros(1)
    with pytest.raises(ValueError, match="duplicate full checksum key: x"):
        _checksum_items([("x", tensor), ("x", tensor)])


def test_stock_vllm_inventory_and_byte_digests_when_available(monkeypatch):
    upstream = pytest.importorskip("vllm.model_executor.model_loader.weight_checksum")
    parameter = pytest.importorskip("vllm.model_executor.parameter")
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Linear(5, 2, bias=False))
    model.register_parameter("transposed", torch.nn.Parameter(torch.ones(3, 2).t()))
    shared = parameter.SharedWeightParameter(weight_loader=lambda *args: None)
    shared.partitions.update({0: torch.nn.Parameter(torch.ones(2)), 2: torch.nn.Parameter(torch.zeros(3))})
    model.register_parameter("shared", shared)
    expected = upstream.compute_tensor_digests(model)
    assert {"shared.0", "shared.2"} <= expected.keys()
    prefix = "dp0:pp0:pcp0:tp0:"
    actual, _ = full_checksum(model, prefix=prefix)
    assert list(actual) == [prefix + key for key in expected]
    assert actual == {prefix + key: digest for key, digest in expected.items()}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="staged D2H requires CUDA")
def test_staged_cuda_matches_stock_for_cross_slab_and_strided_leaves():
    original = torch.arange(45, dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        original.add_(1)
        weights = [
            ("large", original),
            ("small", original[:3].view(torch.uint8)),
            ("bits", torch.tensor([0, -(1 << 31), 0x7FC00001], device="cuda", dtype=torch.int32).view(torch.float32)),
            ("strided", original.view(5, 9).t()),
            ("scalar", original[0]),
            ("empty", original[:0]),
            ("cpu", torch.tensor([3, 4], dtype=torch.bfloat16)),
        ]
        actual, stats = _checksum_items(weights, prefix="rank:", mode="pinned", buffer_bytes=13)
        expected = _reference(weights, "rank:")
        assert actual == expected
        assert list(actual) == list(expected)
        assert stats["pinned_host_bytes"] == 26
        assert stats["pinned_tensors"] == 4
        assert stats["copy_batches"] > stats["pinned_tensors"]
        assert original[-1].item() == 45

        original.view(torch.uint8)[-1].bitwise_xor_(1)
        changed, _ = _checksum_items(weights, prefix="rank:", mode="pinned", buffer_bytes=13)
    assert changed["rank:large"] != actual["rank:large"]
    assert changed["rank:small"] == actual["rank:small"]
