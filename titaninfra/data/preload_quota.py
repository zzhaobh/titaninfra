"""Plan finite full-preload training once in global, unpadded row order."""

from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from titaninfra.config import StreamConfig
from titaninfra.config.data import validate_streams_mixing_mode
from titaninfra.data.grain_documents import Occurrence, Outcome, _digest, process_window
from titaninfra.data.grain_packing import Span, digest
from titaninfra.data.packer import MMDoc, StreamingPacker, strategy_to_pack_mode
from titaninfra.data.record_quota import draw_stream, select_records, source_index, verify_disjoint

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, slots=True)
class QuotaStream:
    sid: str
    snapshot: str
    files: int
    source_records: int
    admitted: tuple[int, ...]
    selected: tuple[Occurrence, ...]
    exclusions: Counter[str]
    packed_rows: int
    first_exhaustion: int | None = None


@dataclass(frozen=True, slots=True)
class QuotaRow:
    stream: int
    spans: tuple[Span, ...]
    input_tokens: int
    loss_tokens: int
    completed: int
    item: tuple[dict, torch.Tensor] = field(repr=False, compare=False)


def _recipe(streams, seq_len, global_batch_size, shuffle, shuffle_seed, preserve_mtp_targets):
    return digest(
        (
            "preload-records-v1",
            seq_len,
            global_batch_size,
            shuffle,
            shuffle_seed,
            preserve_mtp_targets,
            [s.replay_options(mode="json") for s in streams],
        )
    )


class QuotaPlan:
    """Share packed items between schedule inference and the loader. DCP stores only the identity."""

    def __init__(self, recipe, streams, rows, global_batch_size, identity):
        self._recipe = recipe
        self.streams: tuple[QuotaStream, ...] = streams
        self.rows: tuple[QuotaRow, ...] = rows
        self.global_batch_size = global_batch_size
        self.steps = (len(rows) + global_batch_size - 1) // global_batch_size
        self.padding_rows = self.steps * global_batch_size - len(rows)
        self.digest = identity
        self.has_images = any("pixel_values" in row.item[0] for row in rows)
        self.has_weights = any("loss_weights" in row.item[0] for row in rows)

    def __deepcopy__(self, memo):
        return self

    def to_dict(self) -> dict:
        return dict(digest=self.digest, steps=self.steps, padding_rows=self.padding_rows)

    def validate(self, streams, *, seq_len, global_batch_size, shuffle, shuffle_seed, preserve_mtp_targets=False):
        if self._recipe != _recipe(streams, seq_len, global_batch_size, shuffle, shuffle_seed, preserve_mtp_targets):
            raise ValueError("full_preload quota plan conflicts with the training recipe")


def _bind(config: StreamConfig) -> StreamConfig:
    """Use the same source identity as Grain before applying its seeded permutation."""
    from titaninfra.data.grain_bundle import read_manifest

    changes = {}
    path = Path(config.local)
    if path.is_file() and path.parent.name == "payload":
        path = path.parent.parent
    if config.remote is None and (path / "manifest.json").is_file():
        manifest = read_manifest(path)
        changes = {name: manifest[name] for name in ("stream_id", "split")}
        if any(getattr(config, key) not in (None, value) for key, value in changes.items()):
            raise ValueError("split or stream_id conflicts with bundle")
    if config.data_type == "messages" and not config.family:
        if not config.tokenizer_name:
            raise ValueError(f"message stream {config.local} requires family or tokenizer_name")
        changes["family"] = config.tokenizer_name
    return config.model_copy(update=changes) if changes else config


def _admit(config, tokenizer, seq_len, shuffle, seed, identity):
    from titaninfra.data.token_dataloader import load_stream_rows

    files, snapshots = [], []
    rows = load_stream_rows(config, file_counts=files, source_ids=snapshots)
    (snapshot,) = snapshots
    sid = config.resolve_stream_id()
    documents: dict[int, Outcome] = {}
    exclusions: Counter[str] = Counter()
    business_ids, admitted = {}, {}
    size = len(rows)
    for start in range(0, size, 32):
        chunk = []
        for ordinal in range(start, min(start + 32, size)):
            index = source_index(size, ordinal, sid, seed, 0, shuffle)
            row = rows[index]
            if row.index != index:
                raise ValueError(f"noncontiguous preload source {sid} index={index}")
            # A RecordV1 payload's own digest differs from its parent snapshot.
            chunk.append(row if row.digest == snapshot else replace(row, digest=snapshot))
        for outcome in process_window(chunk, config, tokenizer, seq_len=seq_len, epoch=0, start_ordinal=start):
            index = outcome.occurrence.index
            business_ids[index] = outcome.business_id
            identity.update(bytes.fromhex(outcome.digest))
            if outcome.reason is not None or outcome.document is None:
                exclusions[outcome.reason or "no_document"] += 1
                continue
            admitted[index] = outcome.business_id
            if config.choose is None or len(admitted) <= config.choose:
                documents[index] = outcome
    if exclusions:
        logging.getLogger(__name__).warning("Excluded records stream=%s reasons=%s", sid, dict(exclusions))
    selected = select_records(
        config,
        size=size,
        snapshot=snapshot,
        seed=seed,
        shuffle=shuffle,
        admitted=admitted,
        business_ids=business_ids,
        ordered=True,
    )
    metadata = QuotaStream(sid, snapshot, files[0], size, tuple(admitted), selected, exclusions, 0)
    return metadata, documents


def _pack(config, tokenizer, seq_len, index, selected, documents, preserve_mtp_targets):
    from titaninfra.data.token_dataloader import _loss_tokens, _ordinary_ce_item, _take_spans

    boundaries = []
    for text in config.sentence_end_tokens:
        ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        if len(ids) != 1:
            raise ValueError(f"expected single token {text!r}")
        boundaries.append(ids[0])
    rule = config.pack_strategy.value
    packer = StreamingPacker(seq_len, strategy_to_pack_mode(rule), boundaries)
    pending = deque()
    packed: list[QuotaRow] = []
    cache = {}
    hashes = {}

    def emit(sample):
        parts = _take_spans(pending, len(sample.input_ids))
        spans = tuple(Span(selected[n], hashes[n], start, stop) for n, start, stop in parts)
        complete = len(parts) - int(bool(pending) and pending[0][0] == parts[-1][0])
        for n, _, _ in parts[:complete]:
            del hashes[n]
        # Repeated occurrences remain distinct in the cursor but may share
        # immutable collator inputs when every physical slice is identical.
        key = tuple((span.occurrence.index, span.start, span.stop) for span in spans)
        previous = cache.get(key)
        if previous is not None:
            packed.append(replace(previous, spans=spans, completed=complete))
            return
        item = _ordinary_ce_item(sample)
        if item is None:
            raise ValueError(f"untrainable packed row {spans[0].occurrence}")
        if preserve_mtp_targets:
            if sample.positions is None or len(sample.positions) != len(sample.input_ids):
                raise ValueError("MTP requires original document positions including the final target")
            item[0]["mtp_final_position"] = sample.positions[-1]
        row = QuotaRow(index, spans, item[1].numel(), _loss_tokens(item), complete, item)
        if config.repeat is not None and config.repeat > 1:
            cache[key] = row
        packed.append(row)

    for n, occurrence in enumerate(selected):
        original = documents[occurrence.index]
        doc = original.document
        tokens, images = (doc.tokens, doc.images) if isinstance(doc, MMDoc) else (doc, None)
        if rule in ("full_sample", "no_pack") and not 2 <= len(tokens) <= seq_len + 1:
            raise ValueError(f"unsupported atomic document length={len(tokens)} for {occurrence}")
        # process_window uses epoch and ordinal for identity and diagnostics.
        # The same source content is encoded once even for fractional passes.
        hashes[n] = (
            original.digest
            if occurrence == original.occurrence
            else _digest(occurrence, original.business_id, None, doc)
        )
        pending.append((n, 0, len(tokens)))
        packer.add_document(tokens, images=images)
        for sample in packer.flush_ready():
            emit(sample)
    for sample in packer.flush_all():
        emit(sample)
    if pending or sum(row.completed for row in packed) != len(selected):
        raise ValueError(f"short terminal suffix or incomplete record coverage for {config.resolve_stream_id()}")
    return packed


def build_quota_plan(
    streams: list[StreamConfig],
    text_tokenizer,
    message_tokenizer,
    *,
    seq_len: int,
    global_batch_size: int,
    shuffle: bool,
    shuffle_seed: int,
    preserve_mtp_targets: bool = False,
) -> QuotaPlan:
    """Admit, select and pack once per stream. Only the final row sequence is sliced by DP."""
    if not streams or seq_len < 1 or global_batch_size < 1:
        raise ValueError("finite preload requires streams, a context length and a positive global batch")
    validate_streams_mixing_mode(streams)
    if any(s.repeat is None and s.choose is None for s in streams):
        raise ValueError("finite preload requires choose or repeat on every stream")
    recipe = _recipe(streams, seq_len, global_batch_size, shuffle, shuffle_seed, preserve_mtp_targets)
    identity = sha256(bytes.fromhex(recipe))
    bound = [_bind(s) for s in streams]
    names = [s.resolve_stream_id() for s in bound]
    if len(set(names)) != len(names):
        raise ValueError("duplicate Grain stream identity")
    metadata, pools = [], {}
    for index, config in enumerate(bound):
        tokenizer = message_tokenizer if config.data_type == "messages" else text_tokenizer
        stream, documents = _admit(config, tokenizer, seq_len, shuffle, shuffle_seed, identity)
        rows = _pack(config, tokenizer, seq_len, index, stream.selected, documents, preserve_mtp_targets)
        del documents
        pools[stream.sid] = iter(rows)
        metadata.append(replace(stream, packed_rows=len(rows)))
    verify_disjoint(stream.selected for stream in metadata)

    # As in Grain, retire a stream on the draw that finds it exhausted.
    # Never restart a finite pool to complete a global batch.
    weights = [1.0] * len(names)
    counts = [0] * len(names)
    ordered = []
    draw = targets = 0
    while any(weights):
        sid = draw_stream(names, weights, shuffle_seed, 0, draw)
        draw += 1
        row = next(pools[sid], None)
        if row is None:
            weights[names.index(sid)] = 0.0
            continue
        ordered.append(row)
        identity.update(bytes.fromhex(digest((row.stream, row.spans, row.input_tokens, row.loss_tokens))))
        i = row.stream
        counts[i] += row.completed
        step = (len(ordered) - 1) // global_batch_size + 1
        if counts[i] >= len(metadata[i].admitted) and metadata[i].first_exhaustion is None:
            metadata[i] = replace(metadata[i], first_exhaustion=step)
        targets += row.loss_tokens
        if len(ordered) % global_batch_size == 0:
            if not targets:
                raise ValueError(f"finite preload step {step} has no supervised tokens")
            targets = 0
    if not ordered or (len(ordered) % global_batch_size and not targets):
        raise ValueError("finite preload tail has no supervised tokens")
    return QuotaPlan(recipe, tuple(metadata), tuple(ordered), global_batch_size, identity.hexdigest())
