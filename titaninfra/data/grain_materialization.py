"""Bounded preparation of naturally ordered native Grain rows."""

import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import msgspec
import torch

from titaninfra.config.data import supports_prepack
from titaninfra.data.grain_documents import (
    Occurrence,
    Outcome,
    _business_id,
    _digest,
    _validate_projection,
    _validate_window_args,
)
from titaninfra.data.grain_packing import Probe, RowRef, Stream, digest, next_row, row_seal
from titaninfra.data.grain_preparation import check_record_identity, physical_document

# Charge Python containers, indices, probes and the tensor/storage headers
# separately from variable-size IDs, encoded documents and actual CPU buffers.
_POOL_BYTES = 512
_DOCUMENT_BYTES = 1024
_ROW_BYTES = 2560
_MIN_TOKEN_BYTES = 3 * 8 + 1  # int64 inputs, positions, labels and a bool mask


class _Document(NamedTuple):
    probe: Probe
    payload: bytes

    def outcome(self, occ: Occurrence) -> Outcome:
        # The collator view drops the final input and first label and rounds
        # weights to float32. Keep the original tuples for native epoch digests.
        tokens = msgspec.msgpack.decode(self.payload, type=list[tuple])
        name = self.probe.business_id
        digest = self.probe.digest if occ == self.probe.occurrence else _digest(occ, name, None, tokens)
        return Outcome(occ, name, None, digest, tokens)


class _Row(NamedTuple):
    ref: RowRef
    output: dict[str, torch.Tensor]
    labels: torch.Tensor
    seal: str


def _key(ref: RowRef):
    return tuple((span.occurrence.index, span.start, span.stop) for span in ref.spans)


def _check_ref(
    stream: Stream, ref: RowRef, width: int,
    bind: Callable[[int, Occurrence], tuple[Probe, str] | None],
) -> bool:
    """Bind native spans to an existing draw without replanning or packing it."""
    stream.source._verify_snapshot()
    if not ref.spans:
        raise ValueError("empty prepared row")
    labels = 0
    for i, span in enumerate(ref.spans):
        bound = bind(i, span.occurrence)
        if bound is None:  # A live transform needs native materialization.
            return False
        probe, expected = bound
        if type(span.start) is not int or type(span.stop) is not int or not 0 <= span.start < span.stop <= probe.length:
            raise ValueError("illegal prepared span")
        if span.digest != expected:
            raise ValueError("native content drift")
        # As in next_row, the label shift drops only the first label of the entire row.
        if stream.rule in ("hard_truncate", "sentence_boundary"):
            if (
                probe.labels != probe.length or probe.patches
                or (i and span.start) or (i + 1 < len(ref.spans) and span.stop != probe.length)
            ):
                raise ValueError("illegal prepared continuation")
            labels += span.stop - span.start - int(not i)
        else:
            if span.start or span.stop != probe.length:
                raise ValueError("illegal prepared span")
            labels += probe.labels - (0 if i else probe.first)
    # reference() verifies the live stream config and computes the native metadata.
    if stream.reference(ref.row.row_id, ref.spans, width, labels, 0) != ref:
        raise ValueError("packed row drift")
    return True


@dataclass(frozen=True, slots=True)
class PreparedRows:
    """One verified source pass. Only the live planner owns occurrences and row IDs."""

    _stream: Stream
    _width: int
    _documents: list[_Document]
    _rows: dict[tuple, _Row]
    size_bytes: int
    # A long document can supply many consecutive rows. Retain only its
    # latest verified probe digest, never one entry per epoch or per cut.
    _latest: dict[int, tuple[Occurrence, str]] = field(default_factory=dict, compare=False)

    def __len__(self) -> int:
        return len(self._rows)

    def _document(self, occ: Occurrence) -> _Document:
        if (
            type(occ.index) is not int or not 0 <= occ.index < len(self._documents)
            or type(occ.epoch) is not int or occ.epoch < 0
            or type(occ.ordinal) is not int or occ.ordinal != occ.index
        ):
            raise ValueError("prepared occurrence drift")
        doc = self._documents[occ.index]
        if occ.snapshot != doc.probe.occurrence.snapshot or occ.stream_id != doc.probe.occurrence.stream_id:
            raise ValueError("prepared source drift")
        return doc

    def process(self, rows, config, tokenizer, *, seq_len, epoch, start_ordinal) -> list[Outcome]:
        """Serve native probes after Stream._read checks the source and admission budget."""
        if config is not self._stream.config or tokenizer is not self._stream.tokenizer or seq_len != self._width:
            raise ValueError("prepared processor drift")
        _validate_window_args(config, seq_len, epoch, start_ordinal)
        outcomes = []
        for ordinal, row in enumerate(rows, start_ordinal):
            _validate_projection(row, config)
            occ = Occurrence(row.digest, self._stream.sid, epoch, ordinal, row.index)
            doc = self._document(occ)
            check_record_identity(_business_id(row.data), doc.probe.business_id)
            outcome = doc.outcome(occ)
            if config.data_type == "text":
                self._latest[occ.index] = occ, outcome.digest
            outcomes.append(outcome)
        return outcomes

    def fetch(self, ref: RowRef) -> tuple[dict[str, torch.Tensor], torch.Tensor, str] | None:
        """Check the live reference and the independent native seal before rebinding a private copy."""
        def bind(i, occ):
            doc = self._document(occ)
            if i:
                prev = ref.spans[i - 1].occurrence
                if (occ.epoch - prev.epoch) * len(self._documents) + occ.ordinal != prev.ordinal + 1:
                    raise ValueError("prepared occurrence order drift")
            probe = doc.probe
            if occ == probe.occurrence:
                return probe, probe.digest
            if self._stream.config.data_type == "text":
                known = self._latest.get(occ.index)
                if known is None or known[0] != occ:
                    # A restored planner may already hold this occurrence,
                    # without issuing a probe in the current process.
                    known = self._latest[occ.index] = occ, doc.outcome(occ).digest
                return probe, known[1]
            return probe, doc.outcome(occ).digest

        if not _check_ref(self._stream, ref, self._width, bind):
            return None
        prepared = self._rows.get(_key(ref))
        if prepared is None:
            # A finite repeat can pack a suffix together with the next epoch.
            return None
        output = {name: value.clone() for name, value in prepared.output.items()}
        targets = prepared.labels.clone()
        seal = row_seal(ref, output, targets, prepared=(prepared.ref, prepared.seal))
        return output, targets, seal


@dataclass(slots=True)
class TextEpoch:
    """Keep one complete repeated pass of rows already delivered by the native planner.

    Long documents can span many rows and sentence cuts can roll back over
    several documents. Observe the actual span boundaries from next_row
    instead of scanning for them or re-packing a second time.
    """

    budget: int
    size_bytes: int = 0
    reason: str | None = None
    _epoch: int | None = None
    _tokens: int = 0
    _covered: int = 0
    _documents: dict[int, _Document] = field(default_factory=dict)
    _rows: dict[tuple, _Row] = field(default_factory=dict)

    def add(self, stream, ref, width, result, outcomes, *, available, encoded) -> PreparedRows | None:
        """Return a pool only at an exact source boundary. Discard an unsafe pass."""
        first = ref.spans[0]
        if first.occurrence.epoch != ref.spans[-1].occurrence.epoch:
            self.reason = "cross_epoch_row"
            return None
        if self._epoch is None:
            self._epoch = first.occurrence.epoch
            self.size_bytes = _POOL_BYTES
        # Placement reorders even a single rank by row cost. A restore can
        # start at any offset, so permit matching fragments from adjacent
        # epochs, but release a pool that cannot cover all physical records.
        if abs(first.occurrence.epoch - self._epoch) > 1:
            self.reason = "incomplete_epoch"
            return None
        key = _key(ref)
        if key in self._rows:
            return None
        output, labels, seal = result
        limit = min(self.budget, available)
        self.size_bytes += _ROW_BYTES + labels.nbytes + sum(t.nbytes for t in output.values())
        # The same physical document can occur in several row keys.
        self.size_bytes += 512 * len(ref.spans)
        if self.size_bytes > limit:
            self.reason = "budget_pressure"
            return None
        for span, outcome in zip(ref.spans, outcomes, strict=True):
            occ = span.occurrence
            if occ != outcome.occurrence or span.digest != outcome.digest:
                raise ValueError("prepared document drift")
            if occ.ordinal != occ.index:
                self.reason = "incomplete_epoch"
                return None
            if occ.index not in self._documents:
                (probe,) = stream._probe_outcomes((outcome,), ())
                if probe.patches or probe.labels != probe.length or probe.reason:
                    self.reason = "incomplete_epoch"
                    return None
                payload = encoded.get(outcome.record_id)
                if payload is None:
                    # Only the ordinary record reader has proved this entry
                    # eligible. Keep live projections and offline stores on
                    # their own checked delivery paths.
                    self.reason = "unavailable_record"
                    return None
                if _digest(occ, probe.business_id, None, outcome.document) != span.digest:
                    raise ValueError("prepared document drift")
                self.size_bytes += _DOCUMENT_BYTES + sys.getsizeof(payload) + sys.getsizeof(probe.business_id)
                if self.size_bytes > limit:
                    self.reason = "budget_pressure"
                    return None
                self._documents[occ.index] = _Document(probe, payload)
                self._tokens += probe.length
            doc = self._documents[occ.index]
            expected = doc.probe.digest if doc.probe.occurrence == occ else doc.outcome(occ).digest
            if expected != span.digest or not 0 <= span.start < span.stop <= doc.probe.length:
                raise ValueError("prepared continuation drift")
            self._covered += span.stop - span.start
        if row_seal(ref, output, labels) != seal:
            raise ValueError("prepared row seal drift")
        self._rows[key] = _Row(ref, {k: t.clone() for k, t in output.items()}, labels.clone(), seal)
        if self._covered != self._tokens or len(self._documents) != len(stream.source):
            return None
        index = offset = 0
        for spans in sorted(self._rows):
            for i, start, stop in spans:
                if (i, start) != (index, offset):
                    self.reason = "incomplete_epoch"
                    return None
                index, offset = (i + 1, 0) if stop == self._documents[i].probe.length else (i, stop)
        if (index, offset) != (len(stream.source), 0):
            self.reason = "incomplete_epoch"
            return None
        stream.check_config()
        stream.source._verify_snapshot()
        documents = [self._documents[i] for i in range(len(stream.source))]
        return PreparedRows(stream, width, documents, self._rows, self.size_bytes)


def _natural_rows(stream, seq_len, pad_id, read, fetch=None):
    """Emit only complete native rows up to the first unknown physical boundary."""
    count = len(stream.source)
    # next_row may inspect the first document of the next row. Only the
    # current row and this one lookahead need live Python token tuples.
    pending: dict[int, tuple[Outcome, Probe]] = {}
    incomplete = False

    def get(index):
        nonlocal incomplete
        if index == count:
            return None
        if index not in pending:
            occ = Occurrence(stream.source.digest, stream.sid, 0, index, index)
            (outcome,) = read((occ,), seq_len)
            if outcome is None:
                incomplete = True
                return None
            tokens = outcome.document
            if outcome.occurrence != occ or outcome.digest != _digest(occ, outcome.business_id, outcome.reason, tokens):
                raise ValueError("prepared document drift")
            if outcome.reason or not isinstance(tokens, list) or not 2 <= len(tokens) <= seq_len + 1:
                incomplete = True
                return None
            (probe,) = stream._probe_outcomes((outcome,), ())
            pending[index] = outcome, probe
        return pending[index][1], index

    def consume(request, _width):
        return [pending[occ.index][0] for occ in request]

    position = [0, 0]
    row_id = 0
    while position[0] < count:
        ref = next_row(stream, seq_len, row_id, position, get)
        if incomplete or ref is None:
            return
        result = fetch(ref) if fetch is not None else None
        if result is None:
            result = stream.materialize(ref, seq_len, pad_id=pad_id, sealed=True, read=consume)
        output, labels, seal = result
        if row_seal(ref, output, labels) != seal:
            raise ValueError("prepared row seal drift")
        yield _Row(ref, output, labels, seal), tuple(pending.pop(s.occurrence.index) for s in ref.spans)
        row_id += 1


def build_rows(
    stream: Stream,
    seq_len: int,
    pad_id: int,
    *,
    read: Callable[[tuple[Occurrence, ...], int], list[Outcome]],
    budget: int,
    fetch: Callable[[RowRef], tuple[dict[str, torch.Tensor], torch.Tensor, str] | None] | None = None,
) -> PreparedRows | None:
    """Read once in physical order. Never publish a partial pool or swallow an admission error."""
    count = len(stream.source)
    size = _POOL_BYTES + count * _DOCUMENT_BYTES
    if not count or not supports_prepack(stream.config) or size + _ROW_BYTES + _MIN_TOKEN_BYTES * seq_len > budget:
        return None
    documents: list[_Document] = []
    rows: dict[tuple, _Row] = {}
    for row, items in _natural_rows(stream, seq_len, pad_id, read, fetch):
        size += _ROW_BYTES + row.labels.nbytes + sum(value.nbytes for value in row.output.values())
        for outcome, probe in items:
            payload = msgspec.msgpack.encode(outcome.document)
            size += sys.getsizeof(payload) + sys.getsizeof(outcome.business_id)
            if size > budget:
                return None
            documents.append(_Document(probe, payload))
        rows[_key(row.ref)] = row
    if len(documents) != count:
        return None
    stream.check_config()
    stream.source._verify_snapshot()
    return PreparedRows(stream, seq_len, documents, rows, size)


def _physical_seal(ref, layout, spans, documents, output, labels):
    # Bind the native seal to physical records. The saved artifact must not
    # depend on a particular quota, epoch, global draw number or DP placement.
    content = digest((layout, spans, documents))
    physical = ref._replace(row=replace(ref.row, row_id=0, content_digest=content))
    return row_seal(physical, output, labels)


def _serialize(row: _Row, layout: list) -> dict:
    # Store the exact unpadded CPU bytes. The independent seal covers all
    # channels, including the deterministic padding restored by the reader.
    n = row.ref.row.input_tokens
    spans = [list(part) for part in _key(row.ref)]
    documents = [span.digest for span in row.ref.spans]
    seal = _physical_seal(row.ref, layout, spans, documents, row.output, row.labels)
    fields = dict(row.output, labels=row.labels)
    data = {k: v[:n].numpy().tobytes() for k, v in fields.items() if k != "padding_mask"}
    return dict(layout=layout, spans=spans, data=data, seal=seal)


def prepack(stream: Stream, seq_len: int, pad_id: int, records: Iterable[dict]) -> Iterator[dict]:
    """Attach a native packed row to its leading record, preserving the physical record sequence."""
    if not supports_prepack(stream.config):
        yield from records
        return
    ordered = zip(range(len(stream.source)), records, strict=True)
    pending = deque()

    def read(req, _width):
        (occ,) = req
        index, record = next(ordered)
        if index != occ.index:
            raise ValueError("prepared input order drift")
        pending.append(record)
        return [None if record.get("live") is True else physical_document(stream, record, index, seq_len)]

    for row, items in _natural_rows(stream, seq_len, pad_id, read):
        layout = [stream.rule, seq_len, pad_id, sys.byteorder]
        yield dict(pending.popleft(), row=_serialize(row, layout))
        for _ in range(1, len(items)):
            yield pending.popleft()
    # An exclusion or a live transform can move every subsequent boundary.
    # Leave that suffix to the live planner, including any looked-ahead item.
    yield from pending
    for _, record in ordered:
        yield record


def fetch_prepacked(
    stream: Stream, ref: RowRef, seq_len: int, pad_id: int, records: list[dict],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, str] | None:
    """Check an ordered live draw against offline rows and restore only exact layout matches."""
    if not supports_prepack(stream.config):
        return None
    if not ref.spans or len(records) != len(ref.spans):
        raise ValueError("prepared record count drift")
    documents = []

    def bind(i, occ):
        record = records[i]
        if record.get("live") is True:
            return None
        physical = physical_document(stream, record, occ.index, seq_len)
        if (
            occ.snapshot != stream.source.digest or occ.stream_id != stream.sid
            or type(occ.ordinal) is not int or occ.ordinal < 0 or type(occ.epoch) is not int or occ.epoch < 0
            or physical.reason or not isinstance(physical.document, list)
        ):
            raise ValueError("prepared document drift")
        (probe,) = stream._probe_outcomes((physical,), ())
        expected = physical.digest if occ == physical.occurrence else _digest(
            occ, physical.business_id, None, physical.document
        )
        documents.append(physical.digest)
        return probe, expected

    if not _check_ref(stream, ref, seq_len, bind) or "row" not in records[0]:
        return None
    row = records[0]["row"]
    if not isinstance(row, dict) or row.keys() != {"layout", "spans", "data", "seal"}:
        raise ValueError("invalid prepacked row")
    layout = [stream.rule, seq_len, pad_id, sys.byteorder]
    spans = [list(part) for part in _key(ref)]
    if row["layout"] != layout:
        return None
    stored = row["spans"]
    if not isinstance(stored, list) or not stored:
        raise ValueError("invalid prepacked spans")
    total = 0
    for i, part in enumerate(stored):
        if (
            not isinstance(part, list) or len(part) != 3 or any(type(n) is not int for n in part)
            or part[0] != spans[0][0] + i or part[0] >= len(stream.source)
            or part[1] != 0 or part[2] < 2
            or (i < len(spans) and spans[i][0] == part[0] and spans[i][2] != part[2])
        ):
            raise ValueError("invalid prepacked span")
        total += part[2]
    if total > seq_len + 1 or (stream.rule == "no_pack" and len(stored) != 1):
        raise ValueError("invalid prepacked row width")
    if stored != spans:
        return None
    data = row["data"]
    names = {"input", "positions", "labels"}
    if not isinstance(data, dict) or data.keys() not in (names, names | {"loss_weights"}):
        raise ValueError("invalid prepacked fields")
    n = ref.row.input_tokens
    output = {"padding_mask": torch.arange(seq_len) >= n}
    for name, raw in data.items():
        dtype = torch.float32 if name == "loss_weights" else torch.int64
        fill = {"input": pad_id, "positions": -1, "labels": -100, "loss_weights": 0}[name]
        value = torch.full((seq_len,), fill, dtype=dtype)
        if type(raw) is not bytes or n > seq_len or len(raw) != n * value.element_size():
            raise ValueError("invalid prepacked tensor size")
        memoryview(value.numpy()).cast("B")[:len(raw)] = raw
        output[name] = value
    targets = output.pop("labels")
    if row["seal"] != _physical_seal(ref, layout, spans, documents, output, targets):
        raise ValueError("prepacked row seal drift")
    return output, targets, row_seal(ref, output, targets)
