"""Prepare physical Grain records and bind them to live sampler occurrences."""

from collections.abc import Iterator, Sequence
from typing import Any

from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import (
    Occurrence,
    Outcome,
    _business_id,
    _digest,
    _validate_projection,
    _validate_window_args,
    process_window,
)
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_sources import MAX_WINDOW, RawRow, row_has_media
from titaninfra.data.packer import MMDoc


def requires_live_processing(row: RawRow, config: StreamConfig) -> bool:
    """A cached text document cannot replace media, replay or template checks."""
    return (
        config.resolution_policy is not None
        or config.validate_template_alignment
        or "rl_replay" in row.fields
        or "rl_replay" in row.data
        or row_has_media(row.data, config)
    )


def _record(row: RawRow, result: Outcome, stream: Stream, seq_len: int) -> dict:
    doc = result.document
    media = None
    if isinstance(doc, MMDoc):
        from titaninfra.data.grain_prepared_media import media_metadata

        media = media_metadata(row, stream.config, stream.tokenizer, doc, seq_len=seq_len)
    return dict(
        snapshot=row.digest,
        stream_id=result.occurrence.stream_id,
        index=row.index,
        seq_len=seq_len,
        tokens=doc.tokens if isinstance(doc, MMDoc) else doc,
        business_id=result.business_id,
        reason=result.reason,
        digest=result.digest,
        live=requires_live_processing(row, stream.config),
        media=media,
    )


def encode_records(stream: Stream, seq_len: int, *, max_bytes: int, max_pixels: int) -> Iterator[dict]:
    """Encode physical rows in source order, including every native rejection."""
    from titaninfra.data.grain_workers import Admission

    _validate_window_args(stream.config, seq_len, 0, 0)
    if type(max_bytes) is not int or max_bytes <= 0 or type(max_pixels) is not int or max_pixels < 0:
        raise ValueError("invalid preparation byte or pixel budget")
    # Bound live decoded images to a single document. Text uses a bulk read.
    width = 1 if stream.config.resolution_policy is not None else min(16, MAX_WINDOW)
    rows = []

    def capture(projected, *args, **kwargs):
        rows.extend(projected)
        return process_window(projected, *args, **kwargs)

    count = len(stream.source)
    for start in range(0, count, width):
        rows.clear()
        requests = tuple(
            Occurrence(stream.source.digest, stream.sid, 0, i, i) for i in range(start, min(start + width, count))
        )
        outcomes = stream._read(requests, seq_len, admit=Admission(max_bytes, max_pixels), process=capture)
        for row, result in zip(rows, outcomes, strict=True):
            yield _record(row, result, stream, seq_len)


def _tokens(record: dict) -> list[tuple] | None:
    """MessagePack arrays must regain their native token-pair or weighted-triple shape."""
    data = record["tokens"]
    if record["reason"] is not None:
        if data is not None or not isinstance(record["reason"], str):
            raise ValueError("invalid prepared rejection")
        return None
    if (
        not isinstance(data, list)
        or not data
        or any(not isinstance(token, (list, tuple)) or len(token) not in (2, 3) for token in data)
    ):
        raise ValueError("invalid prepared tokens")
    return list(map(tuple, data))


def _original(stream, record, index, seq_len, *, live):
    if (
        not isinstance(record, dict)
        or not {"tokens", "reason", "business_id", "media", "digest"} <= record.keys()
        or record.get("snapshot") != stream.source.digest
        or record.get("stream_id") != stream.sid
        or type(record.get("index")) is not int
        or record["index"] != index
        or type(index) is not int
        or not 0 <= index < len(stream.source)
        or type(record.get("seq_len")) is not int
        or record["seq_len"] != seq_len
        or record.get("live") is not live
    ):
        raise ValueError("prepared record identity drift")
    return Occurrence(stream.source.digest, stream.sid, 0, index, index)


def physical_document(stream: Stream, record: dict, index: int, seq_len: int) -> Outcome:
    """Check the original non-live document before packing or rebinding a draw."""
    occurrence = _original(stream, record, index, seq_len, live=False)
    if record["media"] is not None:
        raise ValueError("unexpected prepared media")
    name, reason, tokens = record["business_id"], record["reason"], _tokens(record)
    digest = _digest(occurrence, name, reason, tokens)
    if digest != record["digest"]:
        raise ValueError("prepared document digest drift")
    return Outcome(occurrence, name, reason, digest, tokens)


def _live_document(stream, record, row, seq_len, epoch, ordinal):
    original = _original(stream, record, row.index, seq_len, live=True)
    config, tokenizer = stream.config, stream.tokenizer
    if record["media"] is not None:
        from titaninfra.data.grain_prepared_media import verify_media_inputs

        verify_media_inputs(record["media"], row, config, tokenizer, seq_len=seq_len)
    (result,) = process_window([row], config, tokenizer, seq_len=seq_len, epoch=epoch, start_ordinal=ordinal)
    doc = result.document
    if record["media"] is not None or isinstance(doc, MMDoc):
        from titaninfra.data.grain_prepared_media import verify_media

        verify_media(record["media"], row, config, tokenizer, doc, seq_len=seq_len)
    if result.reason != record["reason"] or _tokens(record) != (doc.tokens if isinstance(doc, MMDoc) else doc):
        raise ValueError("prepared live content drift")
    digest = (
        result.digest if original == result.occurrence else _digest(original, result.business_id, result.reason, doc)
    )
    if digest != record["digest"]:
        raise ValueError("prepared live digest drift")
    return result


def check_record_identity(actual: object, expected: object) -> None:
    """Python numeric equality alone would accept an integer ID as a boolean."""
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError("prepared source or business ID drift")


def reuse_records(
    stream: Stream,
    records: Sequence[dict],
    rows: Sequence[RawRow],
    config: StreamConfig,
    tokenizer: Any,
    *,
    seq_len: int,
    epoch: int,
    start_ordinal: int,
) -> list[Outcome]:
    """Run inside Stream._read after snapshot checks and live Admission."""
    stream.check_config()
    _validate_window_args(config, seq_len, epoch, start_ordinal)
    if config is not stream.config or tokenizer is not stream.tokenizer or len(records) != len(rows):
        raise ValueError("prepared processor or window drift")
    results = []
    for ordinal, (row, record) in enumerate(zip(rows, records, strict=True), start_ordinal):
        _validate_projection(row, config)
        name = _business_id(row.data)
        if not isinstance(record, dict) or row.digest != stream.source.digest:
            raise ValueError("prepared source or business ID drift")
        check_record_identity(name, record.get("business_id"))
        if requires_live_processing(row, config):
            results.append(_live_document(stream, record, row, seq_len, epoch, ordinal))
            continue
        result = physical_document(stream, record, row.index, seq_len)
        current = Occurrence(row.digest, stream.sid, epoch, ordinal, row.index)
        if current != result.occurrence:
            digest = _digest(current, name, result.reason, result.document)
            result = Outcome(current, name, result.reason, digest, result.document)
        results.append(result)
    return results
