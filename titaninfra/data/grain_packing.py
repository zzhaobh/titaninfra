"""Native probe metadata and rank-local realization of ordered row references."""

import json
import math
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, NamedTuple

import torch

from titaninfra.config.data import PackStrategy, StreamConfig
from titaninfra.data.elastic_plan import PackedRow
from titaninfra.data.grain_documents import Occurrence, process_window
from titaninfra.data.grain_sources import MAX_WINDOW, IndexedSource
from titaninfra.data.packer import MMDoc, StreamingPacker, strategy_to_pack_mode


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Probe(NamedTuple):
    occurrence: Occurrence
    business_id: str | int | None
    reason: str | None
    digest: str
    length: int
    labels: int
    first: int
    cuts: tuple[int, ...]
    patches: int


class Span(NamedTuple):
    occurrence: Occurrence
    digest: str
    start: int
    stop: int


class RowRef(NamedTuple):
    row: PackedRow
    spans: tuple[Span, ...]


def document_requests(spans: tuple[Span, ...]) -> tuple[tuple[Occurrence, ...], ...]:
    """Group consecutive spans into the request windows used by ``Stream._read``."""
    groups = []
    start = 0
    while start < len(spans):
        req = [spans[start].occurrence]
        start += 1
        while start < len(spans) and len(req) < min(16, MAX_WINDOW):
            occ = spans[start].occurrence
            if occ.epoch != req[-1].epoch or occ.ordinal != req[-1].ordinal + 1:
                break
            req.append(occ)
            start += 1
        groups.append(tuple(req))
    return tuple(groups)


@dataclass(frozen=True)
class Stream:
    config: StreamConfig
    source: IndexedSource
    tokenizer: Any
    assets: str
    mix_weight: float = 1.0
    _bound_config: str = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_bound_config", digest(self.config.replay_options(mode="json")))

    def check_config(self):
        if digest(self.config.replay_options(mode="json")) != self._bound_config:
            raise ValueError("stream config drift")

    def fatal(self, probe):
        return self.rule == "no_pack" and self.config.data_type == "messages" and probe.reason == "overlength"

    @property
    def sid(self):
        return self.config.resolve_stream_id()

    @property
    def rule(self):
        return self.config.pack_strategy.value

    @property
    def identity(self):
        self.check_config()
        if not self.assets:
            raise ValueError("require tokenizer/template assets fingerprint")
        return digest(
            (
                self.sid,
                self.source.digest,
                self.assets,
                self.config.replay_options(
                    mode="json", exclude={"local", "remote", "cache_limit"}
                ),
            )
        )

    def boundaries(self):
        if self.rule != "sentence_boundary":
            return ()
        if self.config.data_type == "messages":
            raise ValueError("sentence cuts unsafe for trajectories")
        ids = []
        for text in self.config.sentence_end_tokens:
            encoded = self.tokenizer.encode(text, add_bos=False, add_eos=False)
            if len(encoded) != 1:
                raise ValueError(f"expected single token {text!r}")
            ids.extend(encoded)
        return tuple(ids)

    def _read(self, req, seq_len, *, admit=None):
        self.check_config()
        indices = tuple(x.index for x in req)
        rows = self.source.windows((indices,), max_bytes=None if admit is None else admit.remaining)[0]
        if admit is not None:
            # One admission decision per row, shared with the split path, so
            # the two can never disagree about a rejected sample.
            from titaninfra.data.grain_workers import admit_window

            _rows, fatal = admit_window(self.source, self.config, rows, admit)
            if fatal:
                raise ValueError("raw bytes or pixels budget")

        if self.rule == "no_pack" and self.config.data_type == "messages" and not self.config.truncate_at_last_segment:
            uncapped = self.config.model_copy(update={"pack_strategy": PackStrategy.FULL_SAMPLE})
            complete = process_window(
                rows, uncapped, self.tokenizer, seq_len=seq_len, epoch=req[0].epoch, start_ordinal=req[0].ordinal
            )
            return complete
        results = process_window(
            rows, self.config, self.tokenizer, seq_len=seq_len, epoch=req[0].epoch, start_ordinal=req[0].ordinal
        )
        if tuple(x.occurrence for x in results) != tuple(req):
            raise ValueError("native occurrence drift")
        return results

    def probe(
        self,
        req: tuple[Occurrence, ...],
        seq_len: int,
        *,
        repeats=None,
        read=None,
    ) -> tuple[Probe, ...]:
        boundaries = self.boundaries()
        outcomes = self._read(req, seq_len) if read is None else read(req, seq_len)
        return self._probe_outcomes(outcomes, boundaries, repeats)

    def _probe_outcomes(self, outcomes, boundaries, repeats=None) -> tuple[Probe, ...]:
        def describe(x):
            mm = isinstance(x.document, MMDoc)
            tokens = x.document.tokens if mm else x.document or []
            patches = sum(math.prod(g) for g in x.document.images[1]) if mm else 0
            cuts = tuple(i + 1 for i, t in enumerate(tokens) if t[0] in boundaries) if boundaries else ()
            return Probe(
                x.occurrence,
                x.business_id,
                x.reason,
                x.digest,
                len(tokens),
                sum(t[1] != -100 for t in tokens),
                int(bool(tokens) and tokens[0][1] != -100),
                cuts,
                patches,
            )

        if repeats is None:
            return tuple(map(describe, outcomes))
        from titaninfra.data.grain_documents import _digest

        result = []
        for item, group in zip(outcomes, repeats, strict=True):
            base = describe(item)
            if base.reason or base.patches or group[0] != base.occurrence:
                raise ValueError("repeat admission drift")
            result.append(base)
            for occ in group[1:]:
                if occ.index != base.occurrence.index:
                    raise ValueError("repeat source drift")
                result.append(base._replace(occurrence=occ, digest=_digest(occ, base.business_id, None, item.document)))
        return tuple(result)

    def reference(self, row_id, spans, seq_len, labels, patches):
        lengths = [s.stop - s.start for s in spans]
        lengths[-1] -= 1
        n = len(spans) if self.config.data_type == "messages" else 0
        key = digest(("ordered-v1", self.identity, seq_len, spans))
        return RowRef(
            PackedRow(row_id, self.sid, key, sum(lengths), labels, n, sum(i * i for i in lengths), patches),
            tuple(spans),
        )

    def packed(self, ref: RowRef, seq_len: int, *, read=None):
        packer = StreamingPacker(seq_len, strategy_to_pack_mode(self.rule), list(self.boundaries()))
        expected_tokens = []
        positions = []
        pixels = []
        grids = []
        if len({s.occurrence for s in ref.spans}) != len(ref.spans):
            raise ValueError("duplicate span")

        def documents():
            for req in document_requests(ref.spans):
                yield from (self._read(req, seq_len) if read is None else read(req, seq_len))

        for i, (span, x) in enumerate(zip(ref.spans, documents(), strict=True)):
            if x.reason or x.digest != span.digest:
                raise ValueError(f"native content drift: {span}")
            doc = x.document
            tokens, images = (doc.tokens, doc.images) if isinstance(doc, MMDoc) else (doc, None)
            if not 0 <= span.start < span.stop <= len(tokens) or (
                (images or self.rule in ("full_sample", "no_pack")) and (span.start or span.stop != len(tokens))
            ):
                raise ValueError("illegal span")
            if (i and span.start) or (i + 1 < len(ref.spans) and span.stop != len(tokens)):
                raise ValueError("illegal continuation")
            fragment = tokens[span.start : span.stop]
            expected_tokens.extend(fragment)
            positions.extend(range(len(fragment)))
            if images and images[0] is not None:
                pixels.append(images[0])
                grids.extend(images[1])
            packer.add_document(fragment, images)
        (sample,) = packer.flush_all()
        weights = None
        if any(len(t) == 3 for t in expected_tokens):
            weights = [t[2] if len(t) == 3 else float(t[1] != -100) for t in expected_tokens]
        native = ([t[0] for t in expected_tokens], [t[1] for t in expected_tokens], positions, weights, grids)
        actual = (sample.input_ids, sample.labels, sample.positions, sample.loss_weights, sample.grid_thw or [])
        if (
            digest(native) != digest(actual)
            or bool(pixels) != (sample.pixel_values is not None)
            or (pixels and not torch.equal(torch.cat(pixels), sample.pixel_values))
        ):
            raise ValueError("native realization drift")
        patches = sum(math.prod(g) for g in sample.grid_thw or [])
        expected = self.reference(
            ref.row.row_id, ref.spans, seq_len, sum(t != -100 for t in sample.labels[1:]), patches
        )
        if (
            expected != ref
            or len(sample.input_ids) != ref.row.input_tokens + 1
            or patches != (0 if sample.pixel_values is None else len(sample.pixel_values))
        ):
            raise ValueError("packed row drift")
        return sample

    def materialize(
        self,
        ref: RowRef,
        seq_len: int,
        *,
        pad_id: int,
        sealed=False,
        blocks=False,
        read=None,
        block_codes=None,
    ):
        codes = block_codes
        if blocks and self.config.data_type == "messages":
            if codes is None:
                from titaninfra.data.block_metrics import capture_segments

                with capture_segments() as captured:
                    sample = self.packed(ref, seq_len, read=read)
                codes = captured
            else:
                sample = self.packed(ref, seq_len, read=read)
            if len(codes) != len(sample.labels):
                raise ValueError("unsupported block metrics encoding")
        else:
            sample = self.packed(ref, seq_len, read=read)
        pad = seq_len - ref.row.input_tokens
        if sealed:
            expected = dict(
                input=torch.as_tensor(sample.input_ids[:-1] + [pad_id] * pad, dtype=torch.int64),
                positions=torch.as_tensor(sample.positions[:-1] + [-1] * pad, dtype=torch.int64),
                padding_mask=torch.as_tensor([False] * ref.row.input_tokens + [True] * pad),
            )
            if sample.loss_weights is not None:
                expected["loss_weights"] = torch.as_tensor(sample.loss_weights[1:] + [0.0] * pad, dtype=torch.float32)
            if sample.pixel_values is not None:
                expected.update(pixel_values=sample.pixel_values, grid_thw=sample.grid_thw)
            seal = row_seal(ref, expected, torch.as_tensor(sample.labels[1:] + [-100] * pad, dtype=torch.int64))
        output = {
            "input": torch.LongTensor(sample.input_ids[:-1] + [pad_id] * pad),
            "positions": torch.LongTensor(sample.positions[:-1] + [-1] * pad),
            "padding_mask": torch.arange(seq_len) >= ref.row.input_tokens,
        }
        if sample.loss_weights is not None:
            output["loss_weights"] = torch.tensor(sample.loss_weights[1:] + [0.0] * pad, dtype=torch.float32)
        if sample.pixel_values is not None:
            output.update(pixel_values=sample.pixel_values, grid_thw=sample.grid_thw)
        labels = torch.LongTensor(sample.labels[1:] + [-100] * pad)
        if blocks:
            ids = torch.zeros(seq_len, dtype=torch.uint8)
            if self.config.data_type == "messages":
                ids[: len(codes) - 1] = torch.frombuffer(codes, dtype=torch.uint8)[1:]
            else:
                ids[labels != -100] = 1
            output["block_type_ids"] = ids
        if sealed:
            return output, labels, seal
        return output, labels


def tensor_id(t):
    if t.device.type != "cpu" or t.layout != torch.strided:
        raise ValueError("expected dense CPU tensor")
    return str(t.dtype), list(t.shape), sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def row_seal(ref, output, labels):
    return digest(
        (
            ref.row.content_digest,
            ref.row.row_id,
            {k: tensor_id(v) if torch.is_tensor(v) else v for k, v in output.items()},
            tensor_id(labels),
        )
    )


def next_row(stream, seq_len, row_id, pos, get):
    """Advance [draw, token offset] only through the emitted prefix."""
    limit = seq_len + 1
    pieces = []
    used = 0
    cut = 0
    atomic = stream.rule in ("full_sample", "no_pack")
    ordinal, start = pos
    while used < limit:
        doc = get(ordinal)
        if doc is None:
            break
        doc, ordinal = doc
        if atomic and doc.length > limit:
            raise ValueError(f"oversized {doc.occurrence}")
        if atomic and doc.length < 2:
            raise ValueError(f"short {doc.occurrence}")
        if atomic and used + doc.length > limit:
            break
        stop = min(doc.length, start + limit - used)
        for end in reversed(doc.cuts):
            if end <= stop:
                if end > start:
                    cut = used + end - start
                break
        pieces.append((doc, start, stop, ordinal))
        used += stop - start
        ordinal += 1
        start = 0
        if stream.rule == "no_pack":
            break
    if not pieces:
        return None
    if used < 2:
        raise ValueError(f"short terminal suffix {pieces[0][0].occurrence}")
    # StreamingPacker._find_sentence_boundary uses an exclusive lower bound on token index.
    remaining = cut if used == limit and cut - 1 > max(0, limit - 100) else used
    spans = []
    labels = patches = 0
    for doc, start, stop, index in pieces:
        stop = min(stop, start + remaining)
        if atomic:
            labels += doc.labels - (0 if spans else doc.first)
        else:
            if doc.labels != doc.length or doc.patches:
                raise ValueError("unsafe masked or media cut")
            labels += stop - start - int(not spans)
        patches += doc.patches
        spans.append(Span(doc.occurrence, doc.digest, start, stop))
        remaining -= stop - start
        if not remaining:
            pos[:] = [index + 1, 0] if stop == doc.length else [index, stop]
            break
    return stream.reference(row_id, spans, seq_len, labels, patches)
