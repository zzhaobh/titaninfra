"""Bounded reuse of an inline JSONL probe by its no_pack delivery."""

import json
import os
from contextlib import closing
from hashlib import sha256

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from titaninfra.config import StreamConfig
from titaninfra.data import grain_documents, grain_workers
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Span, tensor_id
from titaninfra.data.grain_sources import IndexedSource

_WIDTH = 5


class Text:
    def __init__(self):
        self.encoder = Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="0"))
        self.encoder.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return self.encoder.encode(text, add_special_tokens=False).ids


def _config(folder):
    folder.mkdir()
    for shard in range(2):
        with (folder / f"{shard}.jsonl").open("w") as f:
            for i in range(8 * shard, 8 * (shard + 1)):
                text = f"{i} 1 2 3 4 5" if i != 3 else ""
                f.write(json.dumps(dict(id=i, text=text)) + "\n")
    stream = StreamConfig(
        local=str(folder),
        stream_id="x",
        tokenizer_name="test",
        add_bos_eos=False,
        proportion=1.0,
        pack_strategy="no_pack",
    )
    return GrainLoader.Config(
        streams=[stream],
        processors=[Text],
        asset_files=[(__file__,)],
        label_vocab_size=32,
        window=8,
        steps=15,
        global_batch_size=1,
        num_workers=0,
        shuffle=False,
    )


def _loader(cfg):
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=_WIDTH,
            num_tokens_per_microbatch=_WIDTH,
        )
    )


def _observe(monkeypatch):
    reads, encoded = [], []
    take, document = IndexedSource.take, grain_documents._document

    def count_reads(self, indices, **kwargs):
        reads.extend(indices)
        return take(self, indices, **kwargs)

    def count_encoded(data, *args, **kwargs):
        encoded.append(data["id"])
        return document(data, *args, **kwargs)

    monkeypatch.setattr(IndexedSource, "take", count_reads)
    monkeypatch.setattr(grain_documents, "_document", count_encoded)
    return reads, encoded


def _step(loader, index):
    before = loader.state_dict()
    plan = loader.prepare_step()
    batch = next(iter(loader))
    assert loader.state_dict() == before
    assert plan.gas == 1 and plan.global_input_tokens == plan.global_loss_tokens == _WIDTH
    loader.commit(index)
    return plan, batch.input.tolist(), batch.labels.tolist(), loader.state_dict()


def test_inline_planning_reads_once_and_restarts_without_cached_payload(tmp_path, monkeypatch):
    cfg = _config(tmp_path / "rows")
    with _loader(cfg) as loader:
        with monkeypatch.context() as m:
            reads, encoded = _observe(m)
            steps = [_step(loader, i) for i in range(cfg.steps)]
        assert reads == encoded == list(range(16))
        assert [row[0] for _, row, _, _ in steps] == [i for i in range(16) if i != 3]
        assert all(labels == [1, 2, 3, 4, 5] for _, _, labels, _ in steps)
        assert json.loads(steps[-1][-1]["data_plan"])["occurrences"]["x"]["excluded"] == 1

    # Use the ordinary reader as an independent control, including the
    # first update after a restore across the rejected source record.
    with monkeypatch.context() as m:
        m.setattr(grain_workers, "_INLINE_TEXT_BYTES", 0)
        with _loader(cfg) as uncached:
            reads, encoded = _observe(m)
            assert [_step(uncached, i) for i in range(cfg.steps)] == steps
            assert reads == encoded and len(reads) == 16 + 15
    with _loader(cfg) as resumed:
        resumed.load_state_dict(steps[2][-1])
        assert _step(resumed, 3) == steps[3]


def _ref(loader, start=0, count=1):
    stream = loader.remote[0]
    req = tuple(Occurrence(stream.source.digest, "x", 0, i, i) for i in range(start, start + count))
    probe = stream.probe(req, _WIDTH)[0]
    span = Span(probe.occurrence, probe.digest, 0, probe.length)
    return stream.reference(start, (span,), _WIDTH, probe.labels - probe.first, 0)


def _deliver(loader, ref):
    (result,) = loader.workers.ordered([("x", ref, _WIDTH, 0, False)])
    return result


def test_window_eviction_single_use_and_fallback(tmp_path, monkeypatch):
    cfg = _config(tmp_path / "rows")
    with _loader(cfg) as loader:
        first = _ref(loader)
        second = _ref(loader, 1)
        reads, encoded = _observe(monkeypatch)
        _deliver(loader, first)
        assert reads == encoded == [0]
        output, labels, seal = _deliver(loader, second)
        assert reads == encoded == [0]
        again, targets, check = _deliver(loader, second)
        assert reads == encoded == [0, 1]
        assert seal == check and torch.equal(labels, targets)
        assert all(torch.equal(output[key], again[key]) for key in output)


def test_binding_is_per_window_but_read_budget_is_per_job(tmp_path, monkeypatch):
    cfg = _config(tmp_path / "rows")
    # Each four-record probe has 500 bytes after worker reservation, enough
    # for either group but too small for both if admission state leaked.
    cfg.max_bytes = 4 * 256 + _WIDTH * 64 + 500
    bindings = []
    bind = grain_workers.BoundedStream.__post_init__

    def count_binding(stream):
        bindings.append(stream.sid)
        bind(stream)

    with _loader(cfg) as loader:
        monkeypatch.setattr(grain_workers.BoundedStream, "__post_init__", count_binding)
        reads, encoded = _observe(monkeypatch)
        assert _step(loader, 0)[1] == [0, 1, 2, 3, 4]
        assert reads == encoded == list(range(8))
        assert _step(loader, 1)[1] == [1, 1, 2, 3, 4]
        assert reads == encoded == [*range(8), 1]
        assert bindings == ["x"]
        # A new window must compare against the original binding even
        # if a caller changed the shared config before the probe began.
        loader.local["x"].config.add_bos_eos = True
        with pytest.raises(ValueError, match="stream config drift"):
            _ref(loader, 8)
        assert reads == encoded == [*range(8), 1]


def test_capacity_and_changed_encoder_use_normal_reads(tmp_path, monkeypatch):
    # Only one record fits. Even the next record from the same probe
    # must use ordinary admission and materialization.
    monkeypatch.setattr(grain_workers, "_INLINE_TEXT_BYTES", 2048)
    with _loader(_config(tmp_path / "rows")) as loader:
        reads, encoded = _observe(monkeypatch)
        assert _step(loader, 0)[1] == [0, 1, 2, 3, 4]
        assert reads == encoded == list(range(8))
        assert _step(loader, 1)[1] == [1, 1, 2, 3, 4]
        assert reads == encoded == [*range(8), 1]
        ref = _ref(loader, 2)
        loader.local["x"].tokenizer.encoder.enable_truncation(max_length=4)
        with pytest.raises(ValueError, match="native content drift"):
            _deliver(loader, ref)
        assert reads[-2:] == encoded[-2:] == [2, 2]


@pytest.mark.parametrize("reuse", [False, True])
def test_inline_vocab_growth_rechecks_the_probed_document(tmp_path, monkeypatch, reuse):
    if not reuse:
        monkeypatch.setattr(grain_workers, "_INLINE_TEXT_BYTES", 0)
    with _loader(_config(tmp_path / "rows")) as loader:
        reads, encoded = _observe(monkeypatch)
        ref = _ref(loader)
        encoder = loader.local["x"].tokenizer.encoder
        assert encoder.add_tokens(["0 1"]) == 1
        assert len(encoder.encode("0 1 2 3 4 5", add_special_tokens=False).ids) == 5
        with pytest.raises(ValueError, match="native content drift"):
            _deliver(loader, ref)
        assert reads == encoded == [0, 0]


@pytest.mark.parametrize("fault", ["source", "neighbor", "config", "digest", "raw", "decoded"])
def test_inline_rechecks_snapshot_configuration_digest_and_budgets(tmp_path, fault):
    folder = tmp_path / "rows"
    with _loader(_config(folder)) as loader:
        ref = _ref(loader)
        if fault in ("source", "neighbor"):
            source = folder / ("0.jsonl" if fault == "source" else "1.jsonl")
            original = source.stat()
            replacement = tmp_path / "replacement"
            replacement.write_bytes(source.read_bytes().replace(b"1 2", b"2 1"))
            os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
            replacement.replace(source)
            expected = "drift"
        elif fault == "config":
            loader.local["x"].config.add_bos_eos = True
            expected = "stream config drift"
        elif fault == "digest":
            ref = ref._replace(spans=(ref.spans[0]._replace(digest="0" * 64),))
            expected = "native content drift"
        else:
            # The raw JSONL fits in 40 bytes but the decoded values do not.
            loader.workers.max_bytes = 256 + _WIDTH * 64 + (1 if fault == "raw" else 40)
            expected = "raw JSONL bytes budget" if fault == "raw" else "raw bytes or pixels budget"
        with pytest.raises(ValueError, match=expected):
            _deliver(loader, ref)


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.bfloat16])
def test_row_hash_reads_live_bytes_and_preserves_the_original_digest(dtype):
    base = torch.arange(12).reshape(4, 3).to(dtype)
    for t in (base, base[1:], base[1, 1], base[:0], base.T):
        expected = sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()
        assert tensor_id(t) == (str(dtype), list(t.shape), expected)
    before = tensor_id(base[1:])
    base[1, 1] = 0
    assert tensor_id(base[1:]) != before
