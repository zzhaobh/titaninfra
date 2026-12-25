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


@pytest.mark.parametrize("mode", ["pinned", "paired"])
@pytest.mark.parametrize("size", [False, 0, -1, 1.0, MAX_BUFFER_BYTES + 1])
def test_rejects_invalid_or_unbounded_staging_size(mode, size):
    with pytest.raises(ValueError, match="buffer_bytes"):
        _checksum_items([], mode=mode, buffer_bytes=size)


@pytest.mark.parametrize("mode", ["profile", "pinned", "paired"])
def test_full_inventory_rejects_duplicate_leaf_keys(mode):
    tensor = torch.zeros(1)
    with pytest.raises(ValueError, match="duplicate full checksum key: x"):
        _checksum_items([("x", tensor), ("x", tensor)], mode=mode)


def test_reject_unknown_full_checksum_implementation_before_iteration():
    def weights():
        pytest.fail("invalid mode must fail before the first leaf")
        yield

    with pytest.raises(ValueError, match="unknown full checksum mode"):
        _checksum_items(weights(), mode="unknown")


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
    for mode in ("profile", "pinned", "paired"):
        options = {} if mode == "profile" else {"mode": mode}
        actual, stats = full_checksum(model, prefix=prefix, **options)
        assert list(actual) == [prefix + key for key in expected]
        assert actual == {prefix + key: digest for key, digest in expected.items()}
        assert stats["mode"] == mode
        if mode == "paired":
            assert stats["paired_bytes"] == stats["paired_batches"] == 0
        else:
            assert "paired_bytes" not in stats and "paired_batches" not in stats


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


def test_paired_cpu_fallback_consumes_one_leaf_at_a_time(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from titaninfra.rl.backends.vllm import full_checksum as mod

    def no_dispatch(*args, **kwargs):
        pytest.fail("CPU-only input must not dispatch work")

    monkeypatch.setattr(ThreadPoolExecutor, "submit", no_dispatch)
    original = mod._blocking_digest
    digested = []

    def observe(x, stats):
        digested.append(id(x))
        return original(x, stats)

    monkeypatch.setattr(mod, "_blocking_digest", observe)
    leaves = [("w13", torch.arange(8).view(2, 4).t()), ("w2", torch.empty(0)), ("z", torch.tensor(-0.0))]

    def weights():
        for key, x in leaves:
            yield key, x
            assert digested[-1] == id(x)

    actual, stats = _checksum_items(weights(), mode="paired", prefix="rank:", buffer_bytes=3)
    assert stats["mode"] == "paired"
    assert list(actual.items()) == list(_reference(leaves, "rank:").items())
    assert stats["paired_bytes"] == stats["paired_batches"] == stats["pinned_host_bytes"] == 0


def test_paired_full_checksum_forwards_mode_and_preserves_cpu_order_without_vllm(monkeypatch):
    import sys
    from types import SimpleNamespace

    model = torch.nn.Linear(2, 3)
    # Stub only the vLLM leaf iterator, leaving both checksum entry points intact.
    module = SimpleNamespace(_weights=lambda model: model.named_parameters())
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.weight_checksum", module)
    actual, stats = full_checksum(model, prefix="tp0:", mode="paired")
    assert list(actual.items()) == list(_reference(model.named_parameters(), "tp0:").items())
    assert stats["mode"] == "paired"
    assert stats["pinned_host_bytes"] == stats["paired_batches"] == stats["paired_bytes"] == 0


@pytest.mark.parametrize("fail_primary", [False, True])
def test_paired_join_on_digest_failure_preserves_primary(fail_primary):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from titaninfra.rl.backends.vllm.full_checksum import _PairedReadback, _PairTimings

    finished = []

    class Broken:
        def __init__(self, name):
            self.name = name

        def update(self, value):
            finished.append(self.name)
            raise ArithmeticError(self.name)

    staging = object.__new__(_PairedReadback)
    staging.stats = _PairTimings()
    staging.hashes = {"a": Broken("primary") if fail_primary else hashlib.sha256(), "b": Broken("helper")}
    staging.results = {"a": None, "b": None}
    slab = SimpleNamespace(pieces=[("a", 0, 2048, True), ("b", 2048, 4096, True)], used=4096)
    with ThreadPoolExecutor(max_workers=1) as staging.helper:
        with pytest.raises(ArithmeticError, match="primary" if fail_primary else "helper"):
            staging._hash_slab(slab, memoryview(bytes(4096)))
        assert "helper" in finished
        assert all(value is None for value in staging.results.values())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="expert readback requires CUDA")
def test_paired_expert_sequence_keeps_whole_key_order_and_exact_bytes():
    # Scale each W1139 BF16 axis by 1/16 and the 16 MiB slab by 1/4096.
    # W13 and W2 still occupy 162 and 81 half-slabs across all 24 layers.
    prefix = "dp0:pp0:pcp0:tp0:"
    weights = []
    for layer in range(24):
        for suffix, cols in (("w13_weight", 144), ("w2_weight", 72)):
            bits = torch.arange(8 * 144 * cols, dtype=torch.int32, device="cuda")
            bits = (bits + len(weights) * 101).to(torch.int16)
            headers = bits[::2048]
            headers.copy_(torch.arange(headers.numel(), device="cuda") + 0x4100 + len(weights) * 96)
            weights.append((f"model.layers.{layer}.mlp.experts.{suffix}", bits.view(torch.bfloat16).view(8, 144, cols)))

    expected = _reference(weights, prefix)
    actual, stats = _checksum_items(iter(weights), mode="paired", prefix=prefix, buffer_bytes=4096)
    assert list(actual.items()) == list(expected.items())
    assert stats["mode"] == "paired"
    assert stats["pinned_tensors"] == stats["tensors"] == 48
    assert stats["paired_bytes"] == stats["tensor_bytes"] == 48_922_361_856 // 4096
    assert stats["paired_batches"] == stats["copy_batches"] == 2916
    assert stats["pinned_host_bytes"] == 8192

    # Flip one bit in the short last block. Its equal-size neighbor must not change.
    tail = [weights[-3], weights[-1]]
    tail[-1][1].view(torch.int16).view(-1)[40 * 2048].bitwise_xor_(1)
    changed, _ = _checksum_items(tail, mode="paired", prefix=prefix, buffer_bytes=4096)
    assert list(changed.items()) == list(_reference(tail, prefix).items())
    assert [key for key in changed if changed[key] != actual[key]] == [prefix + tail[-1][0]]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed CUDA and blocking paths")
@pytest.mark.parametrize("size", [3, 4097])
def test_paired_mixed_lazy_producer_streams_and_odd_slab(size):
    old = torch.arange(8193, device="cuda", dtype=torch.int32)
    originally_zero = torch.zeros(4099, device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    first = ("w13", old if size > 3 else old[:9])
    second = ("w2", originally_zero if size > 3 else originally_zero[:7])
    small = old[:2]
    others = [
        ("small", small),
        ("cpu", torch.tensor([True])),
        ("noncontiguous", old[:12].view(3, 4).t()),
        ("empty", old[:0]),
        ("after", first[1]),
    ]

    def weights():
        yield first
        with torch.cuda.stream(stream):
            second[1].fill_(321)
            yield second
        yield from others

    actual, stats = _checksum_items(weights(), mode="paired", buffer_bytes=size)
    stream.synchronize()
    assert list(actual.items()) == list(_reference([first, second, *others], "").items())
    assert stats["pinned_host_bytes"] == 2 * size
    assert stats["pinned_tensors"] == 4
    assert (stats["paired_batches"] > 0) == (size > 3)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="queued copy abort")
def test_paired_duplicate_and_iterator_error_abort_without_lookahead(monkeypatch):
    from titaninfra.rl.backends.vllm.full_checksum import _PairedReadback

    stopped = []
    abort = _PairedReadback.abort

    def observed(self):
        abort(self)
        stopped.append(self.stream.query())

    monkeypatch.setattr(_PairedReadback, "abort", observed)
    leaf = torch.arange(1024, dtype=torch.int32, device="cuda")

    def weights(duplicate):
        yield "held", leaf
        if duplicate:
            yield "held", leaf
            pytest.fail("iterator over-consumed")
        yield "right", leaf
        raise LookupError("late iterator failure")

    with pytest.raises(ValueError, match="duplicate full checksum key: held"):
        _checksum_items(weights(True), mode="paired", buffer_bytes=4096)
    with pytest.raises(LookupError, match="late iterator failure"):
        _checksum_items(weights(False), mode="paired", buffer_bytes=4096)
    assert stopped == [True, True]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="paired readback requires CUDA")
@pytest.mark.parametrize("boundary", ["none", "cpu", "strided", "empty"])
def test_paired_carries_across_small_cuda_leaves_but_drains_before_fallback(boundary):
    # The first large key needs two partners. Small keys separate both halves.
    first = torch.arange(1024, dtype=torch.int32, device="cuda")
    second = torch.zeros(512, dtype=torch.int32, device="cuda")
    third = torch.arange(512, dtype=torch.int32, device="cuda") + 128
    rows = [("z", first), ("small1", first[:1]), ("b", second), ("small2", first[1:2])]
    if boundary == "cpu":
        rows.append(("cpu", torch.tensor([False])))
    elif boundary == "strided":
        rows.append(("strided", first[:12].view(3, 4).t()))
    elif boundary == "empty":
        rows.append(("empty", first[:0]))
    rows.append(("a", third))
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())

    def weights():
        for name, value in rows:
            if name == "b":
                with torch.cuda.stream(producer):
                    value.fill_(321)
                    yield name, value
            else:
                yield name, value

    actual, stats = _checksum_items(weights(), mode="paired", prefix="r:", buffer_bytes=4096)
    producer.synchronize()
    assert list(actual.items()) == list(_reference(rows, "r:").items())
    pairs = 2 if boundary == "none" else 1
    assert stats["pinned_tensors"] == 5
    assert stats["paired_batches"] == pairs
    assert stats["paired_bytes"] == pairs * 4096
    assert stats["pinned_host_bytes"] == 8192
