"""Measure real packed-row construction and fail closed on stale SFT inputs."""

import json
import os
from collections import Counter

import pytest
import torch

from tests.test_grain_unified_mix import ASSETS, build
from titaninfra.config import StreamConfig
from titaninfra.data import grain_workers
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Stream
from titaninfra.engine.grain import Processor

_WIDTH = 128
_LENGTHS = (74, 1, 2, 1, 3, 78)
_PROMPT = "question marker"
_SID = "math"


@pytest.fixture(params=["no_pack", "full_sample"])
def repeated(request, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    source = tmp_path / "sft.jsonl"
    # Long bookends cannot share a row across epochs. Interior short messages
    # exercise multiple document boundaries inside the same full_sample row.
    with source.open("w") as output:
        for i, length in enumerate(_LENGTHS):
            messages = [
                dict(role="user", blocks=[dict(type="text", text=f"{_PROMPT} {i}")]),
                dict(role="assistant", blocks=[dict(type="text", text=" answer" * length)], weight=0.5),
            ]
            output.write(json.dumps(dict(id=i, messages=messages)) + "\n")
    stream = StreamConfig(
        local=str(source),
        stream_id=_SID,
        data_type="messages",
        tokenizer_name="qwen3",
        family="qwen3",
        sft_mask_mode="manual",
        pack_strategy=request.param,
        proportion=None if request.param == "no_pack" else 1.0,
    )
    return GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(ASSETS), True)],
        asset_files=[(str(ASSETS / "tokenizer.json"),)],
        label_vocab_size=152064,
        num_workers=0,
        shuffle=False,
        global_batch_size=1,
        steps=3 * len(_LENGTHS),
        mode="infinite",
        budget_policy="cumulative",
    )


def _payload(batch):
    weights = batch.as_input_dict()["loss_kwargs"]["loss_weights"]
    return tuple(t.tolist() for t in (batch.input, batch.labels, batch.positions, batch.padding_mask, weights))


def _step(loader):
    before = loader.state_dict()
    update = loader.prepare_step()
    iterator = iter(loader)
    batches = [next(iterator) for _ in range(update.gas)]
    assert sum(int(b.labels.ne(-100).sum()) for b in batches) == update.global_loss_tokens
    assert sum(int((~b.padding_mask).sum()) for b in batches) == update.global_input_tokens
    payloads = [_payload(batch) for batch in batches]
    assert loader.state_dict() == before
    loader.commit(update.step)
    return (update, payloads, loader.state_dict()), batches[0]


def test_committed_progress_reuses_only_the_published_cursor(repeated, monkeypatch):
    with build(repeated, width=_WIDTH) as loader:
        loader.prepare_step()
        assert loader.committed_input_tokens == 0
        assert loader.committed_stream_epochs() == {_SID: 0.0}
        (first, _, saved), _ = _step(loader)
        loads = json.loads
        trained = loads(saved["data_plan"])["occurrences"][_SID]["trained"]
        reads = []

        def count_reads(raw, *args, **kwargs):
            if raw is loader.state_dict()["data_plan"]:
                reads.append(raw)
            return loads(raw, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(json, "loads", count_reads)
            epochs = loader.committed_stream_epochs()
            assert loader.committed_input_tokens == first.global_input_tokens
            assert epochs == {_SID: trained / len(_LENGTHS)}
            assert not reads
            # A peer receives the bytes without running the leader's encoder.
            peer = bytes(bytearray(saved["data_plan"]))
            patch.setattr(loader, "_bytes", peer)
            assert loader.committed_input_tokens == first.global_input_tokens
            assert loader.committed_stream_epochs() == epochs
            assert reads == [peer]

        encode = loader._encode

        def fail_after_encoding(planner):
            encode(planner)
            raise RuntimeError("publication failed")

        with monkeypatch.context() as patch:
            patch.setattr(loader, "_encode", fail_after_encoding)
            with pytest.raises(RuntimeError, match="publication failed"):
                _step(loader)
        assert loader.state_dict() == saved
        assert loader.committed_input_tokens == first.global_input_tokens
        assert loader.committed_stream_epochs() == epochs
        loader.load_state_dict(saved)
        (second, _, _), _ = _step(loader)
        assert loader.committed_input_tokens == first.global_input_tokens + second.global_input_tokens
        loader.load_state_dict(saved)
        assert loader.committed_input_tokens == first.global_input_tokens
        assert loader.committed_stream_epochs() == epochs


def _count_builds(patch):
    calls = []
    materialize = Stream.materialize

    def counted(self, ref, *args, **kwargs):
        calls.append(tuple((span.occurrence.index, span.start, span.stop) for span in ref.spans))
        return materialize(self, ref, *args, **kwargs)

    patch.setattr(Stream, "materialize", counted)
    return calls


def test_repeated_sft_fetches_prepared_rows_instead_of_repacking(repeated, monkeypatch):
    def run(available):
        with monkeypatch.context() as patch:
            patch.setattr(grain_workers, "_available_host_bytes", lambda: available)
            builds = _count_builds(patch)
            with build(repeated, width=_WIDTH) as loader:
                initial = loader.worker_stats["cache"][_SID]
                assert len(builds) == initial["prepared_rows"] and initial["row_hits"] == 0
                trace = [_step(loader)[0] for _ in range(repeated.steps)]
                return builds, trace, loader.worker_stats["cache"][_SID]

    streamed, reference, cold = run(0)
    prepared, actual, hot = run(1 << 40)
    assert actual == reference
    assert cold["materialization"] == "streaming"
    assert cold["prepared_rows"] == cold["prepared_bytes"] == cold["row_hits"] == 0
    assert hot["materialization"] == "preload" and hot["prepared_bytes"] > 0
    assert len(streamed) == sum(len(rows) for _, rows, _ in reference) == hot["row_hits"]
    assert len(prepared) == hot["prepared_rows"] == len(set(streamed))
    assert set(prepared) == set(streamed) and min(Counter(streamed).values()) >= 3
    assert Counter(index for row in prepared for index, _, _ in row) == Counter(range(len(_LENGTHS)))
    packed = repeated.streams[0].pack_strategy.value == "full_sample"
    assert any(len(row) > 1 for row in prepared) == packed
    rows = [row for _, batch, _ in actual for row in batch]
    assert any(0.5 in weights for *_, weights in rows)
    assert any(positions.count(0) > 1 for _, _, positions, _, _ in rows) == packed


def test_repeated_fetch_hashes_private_copy_once_and_rechecks_delivery(repeated, monkeypatch):
    from titaninfra.data import grain_packing
    from titaninfra.data.grain_materialization import PreparedRows

    fetch = PreparedRows.fetch
    tensor_id = grain_packing.tensor_id
    hashes = Counter()

    def counted(tensor):
        hashes[tensor.data_ptr()] += 1
        return tensor_id(tensor)

    def corrupt_after_rebinding(pool, ref):
        if not ref.spans[0].occurrence.epoch:
            return fetch(pool, ref)
        with monkeypatch.context() as patch:
            patch.setattr(grain_packing, "tensor_id", counted)
            output, labels, seal = fetch(pool, ref)
        assert hashes == Counter(t.data_ptr() for t in (*output.values(), labels))
        assert seal == grain_packing.row_seal(ref, output, labels)
        # A write through NumPy bypasses the tensor version counter.
        output["input"].numpy()[0] += 1
        return output, labels, seal

    monkeypatch.setattr(PreparedRows, "fetch", corrupt_after_rebinding)
    with build(repeated, width=_WIDTH) as loader:
        with pytest.raises(ValueError, match="worker drift"):
            for _ in range(repeated.steps):
                before = loader.state_dict()
                _step(loader)
        assert hashes and loader.state_dict() == before


@pytest.mark.parametrize("change", ["pressure", "unused_token"])
def test_eviction_rebuilds_the_same_draw_without_overwriting_a_delivery(repeated, monkeypatch, change):
    with monkeypatch.context() as patch:
        patch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
        with build(repeated, width=_WIDTH) as control:
            reference = [_step(control)[0] for _ in range(3)]
    with build(repeated, width=_WIDTH) as loader:
        first, held = _step(loader)
        assert first == reference[0]
        before = loader.worker_stats["cache"][_SID]
        assert before["prepared_rows"] and before["row_hits"]
        if change == "pressure":
            monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
            loader.workers._last_budget_check = 0
        else:
            # A new token changes the processor binding but none of these messages.
            assert loader.local[_SID].tokenizer.add_tokens(["<unused-geometry-token>"]) == 1
        rebuilt = _count_builds(monkeypatch)
        assert [_step(loader)[0] for _ in range(2)] == reference[1:]
        assert len(rebuilt) == sum(len(rows) for _, rows, _ in reference[1:])
        assert _payload(held) == first[1][0]
        after = loader.worker_stats["cache"][_SID]
        assert after["materialization"] == "streaming"
        assert after["prepared_rows"] == after["prepared_bytes"] == 0
        assert after["row_hits"] == before["row_hits"]
        assert after["row_evictions"] >= before["prepared_rows"]


@pytest.mark.parametrize("change", ["source", "vocabulary"])
def test_prepared_hits_cannot_serve_stale_content(repeated, change, tmp_path):
    with build(repeated, width=_WIDTH) as loader:
        _step(loader)
        before = loader.state_dict()
        assert loader.worker_stats["cache"][_SID]["row_hits"] > 0
        if change == "source":
            # Preserve size and mtime while replacing the actual file identity.
            path = tmp_path / "sft.jsonl"
            stat = path.stat()
            replacement = tmp_path / "replacement"
            replacement.write_bytes(path.read_bytes().replace(b"marker", b"edited"))
            assert replacement.stat().st_size == stat.st_size
            os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            replacement.replace(path)
        else:
            tokenizer = loader.local[_SID].tokenizer
            original = tokenizer.encode(_PROMPT, add_special_tokens=False)
            tokenizer.add_tokens([_PROMPT])
            assert tokenizer.encode(_PROMPT, add_special_tokens=False) != original
        # The planner still holds the signed probes for the next row. Even
        # a newly streamed row may not silently replace their expected tokens.
        with pytest.raises(ValueError, match="drift|changed"):
            loader.prepare_step()
        assert loader.state_dict() == before


@pytest.mark.parametrize("resident", [False, True], ids=["streaming", "preload"])
def test_single_row_reuses_checked_fingerprints_and_rechecks_draw(repeated, resident, monkeypatch):
    from titaninfra.data import grain_loader
    from titaninfra.data.grain_packing import digest, tensor_id

    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40 if resident else 0)
    hashes = Counter()

    def counted(tensor):
        if tensor.numel() == _WIDTH:
            hashes[tensor.data_ptr()] += 1
        return tensor_id(tensor)

    with build(repeated, width=_WIDTH) as loader:
        before = loader.state_dict()
        monkeypatch.setattr(grain_loader, "tensor_id", counted)
        update = loader.prepare_step()
        assert (loader.worker_stats["cache"][_SID]["row_hits"] > 0) == resident
        expected = []
        for batch in loader.batches:
            weights = batch.model_kwargs["loss_kwargs"]["loss_weights"]
            fields = (batch.input, batch.positions, batch.padding_mask, batch.labels, weights)
            assert all(hashes[t.data_ptr()] == 1 for t in fields)
            expected.append(digest([tensor_id(t) for t in fields]))
        assert sorted(update.row_hashes) == sorted(expected)
        batch = loader.batches[0]
        weights = batch.as_input_dict()["loss_kwargs"]["loss_weights"]
        assert torch.count_nonzero(weights)
        weights.numpy().fill(0)
        with pytest.raises(ValueError, match="prepared batch drift"):
            next(iter(loader))
        assert hashes[weights.data_ptr()] == 2
        assert loader.state_dict() == before
