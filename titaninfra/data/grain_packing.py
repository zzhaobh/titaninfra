"""Native probe metadata and rank-local realization of ordered row references."""

import json
import logging
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, NamedTuple

import torch

from titaninfra.config import StreamConfig
from titaninfra.config.data import is_repeating_record_stream
from titaninfra.data.elastic_plan import PackedRow
from titaninfra.data.grain_documents import (
    InterleavedChunk,
    Occurrence,
    _digest,
    check_interleaved_stream,
    image_family,
    process_window,
)
from titaninfra.data.grain_sources import MAX_WINDOW, IndexedSource
from titaninfra.data.multimodal.image_processor import KIMI_IMAGE_RECIPE
from titaninfra.data.packer import MMDoc, StreamingPacker, strategy_to_pack_mode

logger = logging.getLogger(__name__)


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
    cuts: tuple[int | InterleavedChunk, ...]
    patches: int

    def valid_cuts(self, *, continuous_interleaved: bool, seq_len: int) -> bool:
        if not continuous_interleaved:
            return (
                all(type(c) is int and 0 < c <= self.length for c in self.cuts)
                and tuple(sorted(set(self.cuts))) == self.cuts
            )
        if not self.cuts:
            return self.length <= seq_len + 1
        start = labels = patches = 0
        for chunk in self.cuts:
            if (
                type(chunk) is not InterleavedChunk
                or any(type(n) is not int for n in chunk)
                or not 1 <= chunk.stop - start - 1 <= seq_len
                or not 0 <= chunk.labels <= chunk.stop - start - 1
                or (len(self.cuts) > 1 and not chunk.labels)
                or chunk.patches < 0
            ):
                return False
            start = chunk.stop
            labels += chunk.labels
            patches += chunk.patches
        return start == self.length and labels + self.first == self.labels and patches == self.patches

    def rejected(self, reason: str) -> "Probe":
        """Keep the original draw coordinates for the exclusion audit."""
        occ, name = self.occurrence, self.business_id
        return Probe(occ, name, reason, _digest(occ, name, reason, None), 0, 0, 0, (), 0)


def _prefix_digest(document_digest: str, limit: int) -> str:
    """Bind a fixed-row cut to the entire document, including the discarded suffix."""
    return digest(("no-pack-text-prefix-v1", document_digest, limit))


class Span(NamedTuple):
    occurrence: Occurrence
    digest: str
    start: int
    stop: int


class RowRef(NamedTuple):
    row: PackedRow
    spans: tuple[Span, ...]


def _chunk_at(chunks, start):
    index = bisect_right(chunks, start, key=lambda c: c.stop)
    if index == len(chunks) or start != (chunks[index - 1].stop if index else 0):
        raise ValueError("invalid interleaved chunk offset")
    return index, chunks[index]


def _chunk_data(doc, chunks, span):
    """Translate consecutive unshifted row offsets back to the original document and grids."""
    index, chunk = _chunk_at(chunks, span.start)
    if chunk.stop != span.stop:
        raise ValueError("invalid interleaved chunk boundary")
    # The preceding rows each included one lookahead token for the shift.
    start, stop = span.start - index, span.stop - index
    fragment = doc.tokens[start:stop]
    if stop == len(doc.tokens) + 1:
        # A terminal image without EOS has no next target. Keep the closing
        # marker as an input. This masked slot is never sent to the model.
        fragment.append((0, -100))
    if not chunk.patches:
        return fragment, None
    pixels, grids = doc.images
    offset = sum(c.patches for c in chunks[:index])
    selected = []
    cursor = 0
    for grid in grids:
        if cursor >= offset:
            selected.append(grid)
        cursor += math.prod(grid)
        if cursor >= offset + chunk.patches:
            break
    if cursor != offset + chunk.patches or sum(map(math.prod, selected)) != chunk.patches:
        raise ValueError("interleaved chunk grid drift")
    return fragment, (pixels[offset:cursor], selected)


def _matches_pixels(packed: torch.Tensor | None, parts: list[torch.Tensor]) -> bool:
    """Compare each document against its packed view without allocating another full row."""
    if packed is None:
        return not parts
    if not parts or not packed.ndim:
        return False
    start = 0
    for part in parts:
        stop = start + len(part)
        if part.dtype != packed.dtype or not torch.equal(packed[start:stop], part):
            return False
        start = stop
    return start == len(packed)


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
    continuous_interleaved: bool = field(default=False, kw_only=True)
    _bound_config: str = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_bound_config", digest(self.config.replay_options(mode="json")))

    def check_config(self):
        self._checked_options()

    def _checked_options(self):
        options = self.config.replay_options(mode="json")
        if digest(options) != self._bound_config:
            raise ValueError("stream config drift")
        return options

    @property
    def full_sample_text(self) -> bool:
        return self.rule == "full_sample" and self.config.data_type == "text" and self.config.resolution_policy is None

    def admit_full_sample(self, probes: tuple[Probe, ...], seq_len: int) -> tuple[Probe, ...]:
        """Apply the complete-text limit before selection, retaining source coordinates."""
        if not self.full_sample_text:
            return probes

        return tuple(p if p.length <= seq_len + 1 else p.rejected("overlength") for p in probes)

    @property
    def _no_pack_text(self) -> bool:
        return self.config.data_type == "text" and is_repeating_record_stream(self.config)

    def admit_no_pack_text(self, probes: tuple[Probe, ...], seq_len: int) -> tuple[Probe, ...]:
        """Count one shifted prefix per plain-text record in fixed-step record batches."""
        if not self._no_pack_text:
            return probes
        limit = seq_len + 1

        def admit(probe: Probe) -> Probe:
            if probe.reason:
                return probe
            if probe.length < 2:
                return probe.rejected("too_short")
            if probe.length <= limit:
                return probe
            if probe.labels != probe.length or probe.first != 1 or probe.patches or probe.cuts:
                raise ValueError("unsafe no_pack text cut")
            return probe._replace(length=limit, labels=limit, digest=_prefix_digest(probe.digest, limit))

        return tuple(map(admit, probes))

    def warn_overlength(self, probe: Probe, seq_len: int) -> None:
        messages = self.config.data_type == "messages"
        if (probe.reason == "overlength" and (messages or self.full_sample_text)) or (
            messages and probe.reason == "image_budget"
        ):
            occ = probe.occurrence
            logger.warning(
                "Grain %s dropping overlength %s sample stream=%s epoch=%d index=%d seq_len=%d reason=%s",
                self.rule,
                "SFT" if messages else "text",
                occ.stream_id,
                occ.epoch,
                occ.index,
                seq_len,
                probe.reason,
            )

    @property
    def sid(self):
        return self.config.resolve_stream_id()

    @property
    def rule(self):
        return self.config.pack_strategy.value

    @property
    def identity(self):
        options = self._checked_options()
        if not self.assets:
            raise ValueError("require tokenizer/template assets fingerprint")
        # Check live paths and limits before excluding them from the portable identity.
        for key in ("local", "remote", "cache_limit"):
            options.pop(key, None)
        if self.config.resolution_policy is not None and image_family(self.config) == "kimi_vl":
            options["image_recipe"] = KIMI_IMAGE_RECIPE
        if self.continuous_interleaved:
            check_interleaved_stream(self.config)
            options["continuous_interleaved"] = "chunks-v1"
        return digest((self.sid, self.source.digest, self.assets, options))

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

    def _read(self, req, seq_len, *, admit=None, process=None):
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

        # Workers may reuse encoded documents only after source and admission checks.
        encode = process_window if process is None else process
        results = encode(
            rows,
            self.config,
            self.tokenizer,
            seq_len=seq_len,
            epoch=req[0].epoch,
            start_ordinal=req[0].ordinal,
            **({"continuous_interleaved": True} if self.continuous_interleaved else {}),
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
            if x.chunks and not self.continuous_interleaved:
                raise ValueError("unexpected interleaved chunk plan")
            return Probe(
                x.occurrence,
                x.business_id,
                x.reason,
                x.digest,
                x.chunks[-1].stop if x.chunks else len(tokens),
                sum(t[1] != -100 for t in tokens),
                int(bool(tokens) and tokens[0][1] != -100),
                x.chunks or cuts,
                patches,
            )

        if repeats is None:
            return tuple(map(describe, outcomes))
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
            doc = x.document
            if x.reason or doc is None:
                raise ValueError(f"native content drift: {span}")
            tokens, images = (doc.tokens, doc.images) if isinstance(doc, MMDoc) else (doc, None)
            length = len(tokens)
            if x.digest != span.digest:
                # Only fixed-step plain-text admission can issue this cut. An
                # ordinary exact reference still requires the whole document.
                if (
                    not self._no_pack_text
                    or isinstance(doc, MMDoc)
                    or length <= seq_len + 1
                    or span.digest != _prefix_digest(x.digest, seq_len + 1)
                ):
                    raise ValueError(f"native content drift: {span}")
                length = seq_len + 1
            if x.chunks:
                if not self.continuous_interleaved or len(ref.spans) != 1:
                    raise ValueError("unexpected interleaved chunk plan")
                fragment, images = _chunk_data(doc, x.chunks, span)
            elif not 0 <= span.start < span.stop <= length or (
                (images or self.rule in ("full_sample", "no_pack")) and (span.start or span.stop != length)
            ):
                raise ValueError("illegal span")
            elif (i and span.start) or (i + 1 < len(ref.spans) and span.stop != len(tokens)):
                raise ValueError("illegal continuation")
            else:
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
        if digest(native) != digest(actual) or not _matches_pixels(sample.pixel_values, pixels):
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
        # Shift and pad each field once. Keep the reference conversion
        # independent so the seal still catches a corrupted delivery.
        tokens = sample.input_ids[:-1] + [pad_id] * pad
        positions = sample.positions[:-1] + [-1] * pad
        targets = sample.labels[1:] + [-100] * pad
        weights = sample.loss_weights[1:] + [0.0] * pad if sample.loss_weights is not None else None
        if sealed:
            expected = dict(
                input=torch.as_tensor(tokens, dtype=torch.int64),
                positions=torch.as_tensor(positions, dtype=torch.int64),
                padding_mask=torch.as_tensor([False] * ref.row.input_tokens + [True] * pad),
            )
            if weights is not None:
                expected["loss_weights"] = torch.as_tensor(weights, dtype=torch.float32)
            if sample.pixel_values is not None:
                expected.update(pixel_values=sample.pixel_values, grid_thw=sample.grid_thw)
            seal = row_seal(ref, expected, torch.as_tensor(targets, dtype=torch.int64))
        output = {
            "input": torch.LongTensor(tokens),
            "positions": torch.LongTensor(positions),
            "padding_mask": torch.arange(seq_len) >= ref.row.input_tokens,
        }
        if weights is not None:
            output["loss_weights"] = torch.tensor(weights, dtype=torch.float32)
        if sample.pixel_values is not None:
            output.update(pixel_values=sample.pixel_values, grid_thw=sample.grid_thw)
        labels = torch.LongTensor(targets)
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


def _tensor_bytes(t):
    if t.device.type != "cpu" or t.layout != torch.strided:
        raise ValueError("expected dense CPU tensor")
    # Hash the live buffer on every check. Token IDs and masks already expose
    # contiguous bytes, including slices that start inside a larger allocation.
    if t.dtype in (torch.int64, torch.bool, torch.float32) and t.is_contiguous() and t.numel():
        return t.numpy()
    return t.contiguous().reshape(-1).view(torch.uint8).numpy()


def tensor_id(t):
    return str(t.dtype), list(t.shape), sha256(_tensor_bytes(t)).hexdigest()


def flat_tensor_id(parts):
    """Hash a leading-axis concatenation without copying the batch or image patches."""
    first = parts[0]
    if len(parts) == 1:
        return tensor_id(first)
    h = sha256()
    length = 0
    for part in parts:
        if part.dtype != first.dtype or not part.ndim or part.shape[1:] != first.shape[1:]:
            raise ValueError("inconsistent flat row layout")
        if part.ndim == 1 and part.shape != first.shape:
            raise ValueError("inconsistent flat row width")
        length += part.shape[0]
        h.update(_tensor_bytes(part))
    return str(first.dtype), [length, *first.shape[1:]], h.hexdigest()


def row_seal(ref: RowRef, output, labels, *, prepared: tuple[RowRef, str] | None = None) -> str:
    """Read the live tensors once, checking any original seal before rebinding this copy."""
    fields = {k: tensor_id(v) if torch.is_tensor(v) else v for k, v in output.items()}
    targets = tensor_id(labels)

    def bind(row: PackedRow) -> str:
        return digest((row.content_digest, row.row_id, fields, targets))

    if prepared is not None:
        original, expected = prepared
        if bind(original.row) != expected:
            raise ValueError("prepared row seal drift")
        if original == ref:
            return expected
    return bind(ref.row)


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
        if atomic and (doc.cuts or start) and stream.continuous_interleaved:
            if pieces:
                break
            _, chunk = _chunk_at(doc.cuts, start)
            span = Span(doc.occurrence, doc.digest, start, chunk.stop)
            row = stream.reference(row_id, [span], seq_len, chunk.labels, chunk.patches)
            pos[:] = [ordinal + 1, 0] if chunk.stop == doc.length else [ordinal, chunk.stop]
            return row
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
