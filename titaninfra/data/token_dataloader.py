"""In-memory token data loader for ordinary training.

Reads JSONL, Parquet, Lance or RecordV1 bundle sources through
``IndexedSource`` and encodes documents via ``process_window`` (the same native
text/message/vision encoders used by Grain), then packs with
``StreamingPacker`` and collates with the shared ``token_collators``.

Scheduling semantics:
- All ranks construct identical deterministic packed pools per epoch and draw
  the same global microbatch chunk sequence, then slice their own contiguous
  ``local_batch_size`` share by ``dp_rank`` (peers sharing ``dp_rank`` receive
  identical rows).
- New multi-stream ``proportion`` runs target input tokens by default.
  Token-based mixes debit whole shifted rows before DP placement.
  Restores inherit the cursor unit. Versions 1-3 used seeded row draws.
- Fresh ``choose`` and ``repeat`` runs use Grain's admitted-record selection
  before packing. Mask the unused slots of the last update. Older preload
  cursors retain weighted draws and packed-pool repeat budgets.
- ``state_dict`` / ``load_state_dict`` checkpoint a deterministic cursor and
  restore by exact replay of the microbatch stream (no MDS state format).
"""

from __future__ import annotations

import logging
import random
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from torchtitan.components.data.loader import BaseDataLoader

from titaninfra.config import StreamConfig
from titaninfra.config.data import resolve_mix_unit, resolve_preload_streams, validate_mix_unit
from titaninfra.data.grain_documents import image_family, process_window
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.multimodal.image_processor import KIMI_IMAGE_RECIPE, uses_kimi_grid
from titaninfra.data.packer import MMDoc, PackedSample, StreamingPacker, strategy_to_pack_mode
from titaninfra.data.sft_utils import load_hf_tokenizer
from titaninfra.data.stream_mix import data_file_count, legacy_repeat_budget, select_stream
from titaninfra.data.token_collators import (
    _CheckedCollator,
    _FlatTokenCollator,
    attach_mtp_target_mask,
    attach_stream_ids,
    packed_sample_to_item,
    validate_stream_loss_ids,
)

if TYPE_CHECKING:
    from titaninfra.data.preload_quota import QuotaPlan
    from titaninfra.data.stream_exposure import StreamExposure

__all__ = ["PreloadDraw", "TokenTextDataLoader", "compute_repeat_plan"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PreloadDraw:
    """One global packed row. Reuse means the same source spans in this optimizer batch."""

    stream: int
    epoch: int
    position: int
    pool_size: int
    input_tokens: int
    loss_tokens: int
    reused: bool


@dataclass(frozen=True, slots=True)
class _ExposureBoundary:
    """Global counts at a step boundary, retained in memory only."""

    step: int
    consumed: tuple[int, ...]
    first_exhaustion: tuple[int | None, ...]
    input_tokens: tuple[int, ...] | None = None
    loss_tokens: tuple[int, ...] | None = None


_Spans = tuple[tuple[int, int, int], ...]


def _take_spans(documents: deque[tuple[int, int, int]], length: int) -> _Spans:
    """Consume the packer's unshifted extent, preserving source offsets across splits."""
    spans = []
    while length:
        index, start, end = documents.popleft()
        stop = min(end, start + length)
        spans.append((index, start, stop))
        length -= stop - start
        if stop < end:
            documents.appendleft((index, stop, end))
    return tuple(spans)


def _loss_tokens(item: tuple[dict, torch.Tensor]) -> int:
    inputs, labels = item
    valid = labels.ne(-100)
    if "loss_weights" in inputs:
        valid &= inputs["loss_weights"].gt(0)
    return int(valid.sum())


def _ordinary_ce_item(ps: PackedSample) -> tuple[dict[str, object], torch.Tensor] | None:
    """Use shifted labels as the only mask for ordinary text cross entropy."""
    if ps.loss_weights is not None:
        for label, weight in zip(ps.labels[1:], ps.loss_weights[1:], strict=True):
            if label == -100:
                if ps.pixel_values is None and weight != 0.0:
                    raise ValueError("data_loading='full_preload' requires zero loss weight for masked text labels")
            elif weight != 1.0:
                raise ValueError("data_loading='full_preload' supports binary loss masks only")
        if ps.pixel_values is None:
            # Replay rows can repeat the label mask explicitly. Keep one graph
            # input structure even when a plain text batch follows a replay.
            ps = replace(ps, loss_weights=None)
    return packed_sample_to_item(ps)


def pack_stream_pool(
    rows: list,
    stream: StreamConfig,
    tokenizer,
    seq_len: int,
    epoch: int,
    *,
    shuffle: bool,
    shuffle_seed: int,
    stream_index: int,
    preserve_mtp_targets: bool = False,
    source_spans: list[_Spans] | None = None,
    exclusions: Counter[str] | None = None,
) -> list[tuple[dict[str, object], torch.Tensor]]:
    """Encode and pack one epoch of a stream into deterministic collator items."""
    ordered = list(rows)
    if shuffle:
        random.Random(shuffle_seed + 10007 * epoch + 131 * stream_index).shuffle(ordered)
    mode = strategy_to_pack_mode(stream.pack_strategy.value)
    packer = StreamingPacker(
        seq_len=seq_len,
        mode=mode,
        sentence_end_tokens=list(stream.sentence_end_tokens or []),
    )
    batch_size = 32
    dropped = Counter()
    documents = deque() if source_spans is not None else None
    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        outcomes = process_window(
            chunk,
            stream,
            tokenizer,
            seq_len=seq_len,
            epoch=epoch,
            start_ordinal=start,
        )
        for outcome in outcomes:
            if outcome.reason is not None or outcome.document is None:
                if exclusions is not None:
                    exclusions[outcome.reason or "no_document"] += 1
                if outcome.reason and stream.data_type == "messages":
                    dropped[outcome.reason] += 1
                continue
            doc = outcome.document
            if documents is not None:
                length = len(doc.tokens if isinstance(doc, MMDoc) else doc)
                if stream.pack_strategy.value == "no_pack":
                    length = min(length, seq_len + 1)
                elif stream.pack_strategy.value == "full_sample" and length > seq_len + 1:
                    # StreamingPacker skips this whole document. Do not lend
                    # its identity to the next complete packed row.
                    if exclusions is not None:
                        exclusions["overlength"] += 1
                    length = 0
                if length:
                    documents.append((outcome.occurrence.index, 0, length))
            if isinstance(doc, MMDoc):
                packer.add_document(doc.tokens, images=doc.images)
            else:
                packer.add_document(doc)
    if dropped:
        logger.warning(
            "Dropped SFT samples stream=%s epoch=%d seq_len=%d exclusions=%s",
            stream.resolve_stream_id(),
            epoch,
            seq_len,
            dict(dropped),
        )
    packed = list(packer.flush_ready()) + list(packer.flush_all())
    pool: list[tuple[dict[str, object], torch.Tensor]] = []
    for ps in packed:
        spans = _take_spans(documents, len(ps.input_ids)) if documents is not None else ()
        item = _ordinary_ce_item(ps)
        if item is not None:
            if source_spans is not None:
                source_spans.append(spans)
            if preserve_mtp_targets:
                if ps.positions is None or len(ps.positions) != len(ps.input_ids):
                    raise ValueError("MTP requires original document positions including the final target")
                item[0]["mtp_final_position"] = ps.positions[-1]
            pool.append(item)
    return pool


def load_stream_rows(
    stream: StreamConfig, *, file_counts: list[int] | None = None, source_ids: list[str] | None = None,
) -> list:
    """Read all ``RawRow`` records of a stream once (raw files or RecordV1 bundles)."""
    from titaninfra.data.grain_sources import RawRow

    local_path = Path(stream.local) if stream.local else None
    bundle_root = None
    if local_path is not None:
        if local_path.is_dir() and (local_path / "manifest.json").is_file():
            bundle_root = local_path
        elif (
            local_path.is_file()
            and local_path.parent.name == "payload"
            and (local_path.parent.parent / "manifest.json").is_file()
        ):
            bundle_root = local_path.parent.parent

    if bundle_root is not None:
        from titaninfra.data.grain_records import read as read_records

        records = read_records(str(bundle_root), split=None)
        if file_counts is not None:
            file_counts.append(data_file_count(records._source.manifest))
        if source_ids is not None:
            source_ids.append(records.source_id)
        n = len(records)
        rows = []
        page = 1024
        for start in range(0, n, page):
            indices = list(range(start, min(start + page, n)))
            for rec in records.take(indices):
                rows.append(
                    RawRow(
                        digest=rec.digest,
                        index=rec.ordinal,
                        data=dict(rec.payload),
                        fields=frozenset(rec.payload),
                    )
                )
        return rows

    source = IndexedSource.from_stream(stream)
    if file_counts is not None:
        file_counts.append(data_file_count(source.manifest))
    if source_ids is not None:
        source_ids.append(source.digest)
    n = len(source)
    rows = []
    page = 1024
    for start in range(0, n, page):
        rows.extend(source.take(list(range(start, min(start + page, n)))))
    return rows


def effective_streams(streams: list[StreamConfig]) -> list[StreamConfig]:
    """Normalize SFT encoder family per stream without touching text labels."""
    out = []
    for s in resolve_preload_streams(streams):
        updates = {}
        if s.data_type == "messages":
            fam = s.family or s.tokenizer_name
            if not fam:
                raise ValueError(f"message stream {s.local} requires family or tokenizer_name")
            updates["family"] = fam
        out.append(s.model_copy(update=updates) if updates else s)
    return out


def compute_repeat_plan(
    rows_per_stream: list[list],
    streams: list[StreamConfig],
    text_tokenizer,
    msg_tokenizer,
    *,
    seq_len: int,
    local_batch_size: int,
    gas: int,
    dp_world_size: int,
    shuffle: bool,
    shuffle_seed: int,
) -> tuple[int, list[float]]:
    """Compute (derived steps, slot weights) for legacy repeat cursor replay.

    Returns derived_steps=0 for non-repeat schedules so callers keep their
    explicit ``steps`` setting.
    """
    if not streams or any(s.repeat is None for s in streams):
        return 0, []
    eff = effective_streams(streams)
    lengths = []
    for i, s in enumerate(eff):
        tok = text_tokenizer if s.data_type == "text" else msg_tokenizer
        pool = pack_stream_pool(
            rows_per_stream[i],
            s,
            tok,
            seq_len,
            0,
            shuffle=shuffle,
            shuffle_seed=shuffle_seed,
            stream_index=i,
        )
        lengths.append(max(1, len(pool)))
    raw = [float(s.repeat) * lengths[i] for i, s in enumerate(streams)]
    total_raw = sum(raw)
    if total_raw <= 0:
        return 1, [1.0 / len(streams)] * len(streams)
    weights = [w / total_raw for w in raw]
    total_steps, _ = legacy_repeat_budget(total_raw, local_batch_size * dp_world_size, gas)
    return total_steps, weights


class TokenTextDataLoader(BaseDataLoader):
    """Plain iterable + Stateful token data loader for ``data_loading='full_preload'``."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        streams: list[StreamConfig]
        hf_tokenizer_path: str = ""
        label_vocab_size: int | None = None
        repeat: bool = True
        shuffle: bool = True
        shuffle_seed: int = 9176
        training_steps: int | None = None
        gas: int = 1  # Local microbatches per optimizer step, including pipeline microbatches.
        num_workers: int = 0
        stream_loss_ids: tuple[str, ...] = ()
        # Preserve omission so DCP may supply the original sampler on restore.
        mix_unit: Literal["row", "input_tokens"] | None = None
        # Only the engine may opt into pre-v5 quota replay after inspecting DCP.
        legacy_quotas: bool = False
        quota_plan: QuotaPlan | None = field(default=None, repr=False, compare=False)

        def __post_init__(self):
            BaseDataLoader.Config.__post_init__(self)
            if type(self.num_workers) is not int or self.num_workers != 0:
                raise ValueError("TokenTextDataLoader packs in the current process. Set num_workers=0.")
            if type(self.gas) is not int or self.gas < 1:
                raise ValueError("full_preload requires a positive microbatch count per step")
            if not self.streams:
                raise ValueError("TokenTextDataLoader requires at least one stream")
            if self.mix_unit is not None:
                validate_mix_unit(resolve_preload_streams(self.streams), self.mix_unit)
            if self.quota_plan is not None and self.legacy_quotas:
                raise ValueError("full_preload cannot apply a record quota plan to a legacy cursor")

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        vision_processor=None,
        build_mrope_positions: bool | None = None,
        dp_ranks=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = config
        validate_stream_loss_ids(config.streams, config.stream_loss_ids)
        self.streams_eff = effective_streams(config.streams)
        if not config.repeat and config.mix_unit is not None:
            # A mutable override must be checked before validation forces row sampling.
            validate_mix_unit(self.streams_eff, config.mix_unit)
        self.requested_mix_unit = config.mix_unit if config.repeat else "row"
        self.mix_unit = resolve_mix_unit(self.streams_eff, self.requested_mix_unit)
        self.dp_world_size = max(1, int(dp_world_size))
        self._source_dp = self.dp_world_size
        self._resized = False
        self.dp_rank = int(dp_rank)
        if not 0 <= self.dp_rank < self.dp_world_size:
            raise ValueError("full_preload dp_rank is outside the data-parallel group")
        self.size = int(max_context_length)
        self._num_tokens = int(num_tokens_per_microbatch)
        self.local_bs = max(1, self._num_tokens // self.size)
        self.max_num_documents = config.max_num_documents
        self.closed = False
        self._yielded = 0
        # TorchTitan 0.5 no longer passes a model-derived flag. As in Grain,
        # let MMCollator infer support from vision tokens unless overridden.
        mrope_options = {} if build_mrope_positions is None else {"build_mrope_positions": build_mrope_positions}

        label_vocab = config.label_vocab_size
        eos_id = getattr(tokenizer, "eos_id", None)
        pad_id = int(eos_id) if isinstance(eos_id, int) and eos_id >= 0 else 0
        if label_vocab is not None and label_vocab > 0:
            pad_id = min(pad_id, int(label_vocab) - 1)
        self._pad_id = pad_id

        self._text_tok = tokenizer
        self._msg_tok = None
        if (not config.repeat or config.quota_plan is None) and any(s.data_type == "messages" for s in config.streams):
            msg_path = config.hf_tokenizer_path or getattr(tokenizer, "tokenizer_path", "") or ""
            self._msg_tok = load_hf_tokenizer(msg_path)

        self.last_draw: tuple[PreloadDraw, ...] = ()
        self.data_epochs: dict[str, float] | None = {} if config.stream_loss_ids else None
        # The synchronous loader can be at most one update ahead of the engine.
        # Keep both boundaries so an unsuccessful update never counts as trained.
        self._exposure_history: deque[_ExposureBoundary] = deque(maxlen=2)

        self.quota_plan: QuotaPlan | None = None
        finite = config.repeat and any(s.choose is not None or s.repeat is not None for s in config.streams)
        if finite and not config.legacy_quotas:
            self._init_quota()
        else:
            if config.repeat and not finite and (config.legacy_quotas or config.quota_plan is not None):
                raise ValueError("full_preload quota replay requires a choose or repeat training recipe")
            self._init_pools()

        self._text_collate = _FlatTokenCollator(
            num_tokens_per_microbatch=self._num_tokens,
            max_context_length=self.size,
            pad_id=self._pad_id,
        )
        self._mm_collate = None

        class _Selector:
            def __init__(self, outer):
                self.outer = outer

            def __call__(self, items):
                outer = self.outer
                if outer.quota_plan is not None:
                    if not items:
                        # A zero-length input lets the collator fill the entire
                        # slot budget with safe positions and masked targets.
                        empty = torch.empty(0, dtype=torch.long)
                        items = [({"input": empty}, empty)]
                    if outer.quota_plan.has_weights and not any("loss_weights" in x for x, _ in items):
                        items = [({**x, "loss_weights": y.ne(-100).float()}, y) for x, y in items]
                    multimodal = outer.quota_plan.has_images
                else:
                    multimodal = any("pixel_values" in item for item, _ in items)
                if multimodal:
                    if outer._mm_collate is None:
                        from titaninfra.data.multimodal.mm_collate import MMCollator

                        outer._mm_collate = MMCollator(
                            outer._text_tok,
                            num_tokens_per_microbatch=outer._num_tokens,
                            max_context_length=outer.size,
                            pad_id=outer._pad_id,
                            **mrope_options,
                        )
                    return outer._mm_collate(items)
                return outer._text_collate(items)

        selector = _Selector(self)
        self._collate = (
            _CheckedCollator(selector, int(label_vocab))
            if label_vocab is not None and label_vocab > 0
            else selector
        )
        self._generator = self._microbatch_loop(self._draw_rows())

    def _init_quota(self) -> None:
        """Consume one global packing plan, shared with step inference when available."""
        from titaninfra.data.preload_quota import build_quota_plan

        config = self.config
        if self._num_tokens != self.local_bs * self.size:
            raise ValueError("full_preload quota requires a whole number of rows per microbatch")
        options = dict(
            seq_len=self.size,
            global_batch_size=self.local_bs * self.dp_world_size * config.gas,
            shuffle=config.shuffle,
            shuffle_seed=config.shuffle_seed,
            preserve_mtp_targets=config.num_mtp_layers > 0,
        )
        plan = config.quota_plan
        if plan is None:
            plan = build_quota_plan(config.streams, self._text_tok, self._msg_tok, **options)
        else:
            plan.validate(config.streams, **options)
        if config.training_steps is not None and (
            type(config.training_steps) is not int or config.training_steps != plan.steps
        ):
            raise ValueError(f"full_preload quota requires {plan.steps} steps, got {config.training_steps}")
        self.quota_plan = plan
        self._max_microbatches = plan.steps * config.gas
        self.file_counts = tuple(s.files for s in plan.streams) if config.stream_loss_ids else ()
        self.exclusions = tuple(s.exclusions for s in plan.streams) if config.stream_loss_ids else ()

    def _init_pools(self) -> None:
        """Build independent cycling pools for proportional and historical weighted runs."""
        config = self.config
        if config.stream_loss_ids:
            file_counts = []
            self._rows = [load_stream_rows(s, file_counts=file_counts) for s in self.streams_eff]
            self.file_counts = tuple(file_counts)
        else:
            self._rows = [load_stream_rows(s) for s in self.streams_eff]
            self.file_counts = ()
        for i, rows in enumerate(self._rows):
            if not rows:
                raise ValueError(f"data stream {i} ({self.streams_eff[i].local}) has no rows")

        self._pools: dict[tuple[int, int], list] = {}
        self._costs: dict[tuple[int, int], list[int]] | None = {} if self.mix_unit != "row" else None
        self._source_digest = self._mix_digest() if self._costs is not None else None
        self._spans: dict[tuple[int, int], list[_Spans]] | None = {} if config.stream_loss_ids else None
        self.exclusions: tuple[Counter[str], ...] = (
            tuple(Counter() for _ in self.streams_eff) if config.stream_loss_ids else ()
        )
        # Keep only first-pool totals when the six-entry pool cache evicts a stream.
        self._capacity: list[int | None] = [None] * len(self.streams_eff)
        self._pool_rows = [len(self._pool(i, 0)) for i in range(len(self.streams_eff))]

        is_repeat_mode = all(s.repeat is not None for s in self.streams_eff)
        if is_repeat_mode:
            raw_w = [float(s.repeat) * self._pool_rows[i] for i, s in enumerate(self.streams_eff)]
        elif all(s.proportion is not None for s in self.streams_eff):
            raw_w = [float(s.proportion) for s in self.streams_eff]
        elif all(s.choose is not None for s in self.streams_eff):
            raw_w = [float(s.choose) for s in self.streams_eff]
        else:
            raw_w = [1.0] * len(self.streams_eff)
        total_raw = sum(raw_w) if sum(raw_w) > 0 else float(len(raw_w))
        self._row_weights = [w / total_raw for w in raw_w]
        self._weights = self._row_weights if self.mix_unit == "row" else raw_w

        k_global = max(1, self.local_bs * self.dp_world_size)
        if not config.repeat:
            self._max_microbatches: int | None = max(1, sum(self._pool_rows) // k_global)
        elif is_repeat_mode:
            _, self._max_microbatches = legacy_repeat_budget(total_raw, k_global, config.gas)
        else:
            self._max_microbatches = None

        self._stream_indices = list(range(len(self.streams_eff)))

    def _tok_for(self, stream: StreamConfig):
        return self._text_tok if stream.data_type == "text" else self._msg_tok

    def _row_costs(self, idx: int, pool: list, unit: str) -> list[int]:
        # Packed inputs have been shifted, but not yet padded by the collator.
        if unit == "input_tokens":
            costs = [labels.numel() for _, labels in pool]
        elif unit == "loss_tokens":
            # Only an existing v4 cursor can request this historical cost.
            costs = [_loss_tokens(item) for item in pool]
        else:
            raise ValueError(f"Unknown full_preload token cost {unit!r}")
        if self.streams_eff[idx].proportion and not all(costs):
            sid = self.config.streams[idx].resolve_stream_id()
            raise ValueError(f"full_preload stream {sid!r} has a row with zero {unit}")
        return costs

    def _restore_mix_unit(self, unit: str) -> None:
        """Reprice existing pools before replay without reading, shuffling or drawing rows."""
        if unit == self.mix_unit:
            return
        if unit == "row":
            self._costs = None
            self._weights = self._row_weights
            self._capacity = list(self._pool_rows)
        else:
            self._costs = {key: self._row_costs(key[0], pool, unit) for key, pool in self._pools.items()}
            self._weights = [float(s.proportion) for s in self.streams_eff]
            # Never reuse capacities from a different unit. An evicted initial
            # pool becomes known again if ordinary replay materializes it.
            self._capacity = [
                sum(self._costs[i, 0]) if (i, 0) in self._costs else None for i in self._stream_indices
            ]
        self.mix_unit = unit

    def _pool(self, idx: int, epoch: int):
        key = (idx, epoch)
        pool = self._pools.get(key)
        if pool is None:
            spans = [] if self._spans is not None else None
            exclusions = self.exclusions[idx] if epoch == 0 and self.exclusions else None
            if exclusions is not None:
                exclusions.clear()
            pool = pack_stream_pool(
                self._rows[idx],
                self.streams_eff[idx],
                self._tok_for(self.streams_eff[idx]),
                self.size,
                epoch,
                shuffle=self.config.shuffle,
                shuffle_seed=self.config.shuffle_seed,
                stream_index=idx,
                preserve_mtp_targets=self.config.num_mtp_layers > 0,
                source_spans=spans,
                exclusions=exclusions,
            )
            if not pool:
                raise ValueError(
                    f"stream {idx} ({self.streams_eff[idx].local}) produced zero usable packed samples "
                    f"(data_type={self.streams_eff[idx].data_type}, pack={self.streams_eff[idx].pack_strategy.value}, "
                    f"seq_len={self.size})"
                )
            if len(self._pools) >= 6:
                oldest = next(iter(self._pools))
                del self._pools[oldest]
                if self._costs is not None:
                    del self._costs[oldest]
                if self._spans is not None:
                    del self._spans[oldest]
            if self._costs is not None:
                self._costs[key] = self._row_costs(idx, pool, self.mix_unit)
            if epoch == 0:
                self._capacity[idx] = len(pool) if self._costs is None else sum(self._costs[key])
            if self._spans is not None:
                assert spans is not None
                self._spans[key] = spans
            self._pools[key] = pool
        return pool

    def _quota_draws(self, plan: QuotaPlan):
        """Debit complete occurrences globally. Missing tail rows have no source identity."""
        width = self.local_bs * self.dp_world_size
        start = self.dp_rank * self.local_bs
        completed = [0] * len(plan.streams)
        exhausted = tuple(s.first_exhaustion for s in plan.streams)
        monitored = bool(self.config.stream_loss_ids)
        seen = set() if monitored else None
        positions = [0] * len(plan.streams) if monitored else None
        for index in range(plan.steps * self.config.gas):
            if seen is not None and index % self.config.gas == 0:
                seen.clear()
            history = [] if monitored else None
            rows = plan.rows[index * width:(index + 1) * width]
            for row in rows:
                sid = row.stream
                completed[sid] += row.completed
                if history is None:
                    continue
                assert positions is not None and seen is not None
                spans = tuple((s.occurrence.index, s.start, s.stop) for s in row.spans)
                identity = (sid, spans)
                stream = plan.streams[sid]
                history.append(PreloadDraw(
                    sid, 0, positions[sid], stream.packed_rows, row.input_tokens, row.loss_tokens, identity in seen,
                ))
                seen.add(identity)
                positions[sid] += 1
                assert self.data_epochs is not None
                self.data_epochs[self.config.stream_loss_ids[sid]] = completed[sid] / len(stream.admitted)
            if (index + 1) % self.config.gas == 0:
                self._exposure_history.append(_ExposureBoundary(
                    (index + 1) // self.config.gas, tuple(completed), exhausted,
                ))
            local = [row.item for row in rows[start:start + self.local_bs]]
            yield (local, tuple(history)) if history is not None else local

    def _draw_rows(self):
        if self.quota_plan is not None:
            yield from self._quota_draws(self.quota_plan)
            return
        rng = random.Random(self.config.shuffle_seed)
        cursors = [0] * len(self.streams_eff)
        epochs = [0] * len(self.streams_eff)
        costs, spans = self._costs, self._spans
        consumed = [0] * len(self.streams_eff)
        first_exhaustion: list[int | None] = [None] * len(self.streams_eff)
        seen = set() if spans is not None else None
        history = [] if spans is not None else None
        # Only monitored draws already compute both counts. Otherwise the
        # sampler's primary unit is the sole observation available.
        inputs = [0] * len(consumed) if history is not None else None
        losses = [0] * len(consumed) if history is not None else None
        k_global = self.local_bs * self.dp_world_size
        start = self.dp_rank * self.local_bs
        end = start + self.local_bs

        def next_chunk(idx: int):
            pool = self._pool(idx, epochs[idx])
            pos = cursors[idx]
            if pos >= len(pool):
                epochs[idx] += 1
                cursors[idx] = 0
                pool = self._pool(idx, epochs[idx])
                pos = 0
            cursors[idx] = pos + 1
            item = pool[pos]
            consumed[idx] += 1 if costs is None else costs[idx, epochs[idx]][pos]
            if epochs[idx] == 0 and pos + 1 == len(pool):
                first_exhaustion[idx] = produced // self.config.gas + 1
            if history is not None:
                assert spans is not None and seen is not None
                assert inputs is not None and losses is not None
                key = (idx, epochs[idx])
                identity = (idx, spans[key][pos])
                length = item[1].numel()
                targets = (
                    costs[key][pos] if costs is not None and self.mix_unit == "loss_tokens"
                    else _loss_tokens(item)
                )
                inputs[idx] += length
                losses[idx] += targets
                history.append(PreloadDraw(
                    idx, epochs[idx], pos, len(pool), length, targets, identity in seen,
                ))
                seen.add(identity)
            return item

        produced = 0
        while self._max_microbatches is None or produced < self._max_microbatches:
            if seen is not None and history is not None:
                history.clear()
                if produced % self.config.gas == 0:
                    seen.clear()
            if costs is None:
                # Retain the seeded draw and replay sequence of v1-v3 checkpoints.
                selected = rng.choices(self._stream_indices, weights=self._weights, k=k_global)
                global_items = [next_chunk(idx) for idx in selected]
            else:
                # Every rank consumes the same global sequence, even across pool rollover.
                global_items = [next_chunk(select_stream(self._weights, consumed)) for _ in range(k_global)]
            produced += 1
            if produced % self.config.gas == 0:
                self._exposure_history.append(_ExposureBoundary(
                    produced // self.config.gas, tuple(consumed), tuple(first_exhaustion),
                    input_tokens=tuple(inputs) if inputs is not None else None,
                    loss_tokens=tuple(losses) if losses is not None else None,
                ))
            if history is not None:
                yield global_items[start:end], tuple(history)
            else:
                yield global_items[start:end]

    def stream_exposure(self, *, completed_steps: int, steps: int | None) -> list[StreamExposure]:
        """Report global packed-pool consumption without creating or advancing an iterator."""
        from titaninfra.data.preload_exposure import preload_exposure

        return preload_exposure(self, completed_steps=completed_steps, steps=steps)

    def _record_draw(self, history: tuple[PreloadDraw, ...]) -> None:
        assert self.data_epochs is not None
        self.last_draw = history
        if self.quota_plan is not None:
            # The quota iterator counts whole occurrences, including split documents.
            return
        for row in history:
            name = self.config.stream_loss_ids[row.stream]
            self.data_epochs[name] = row.epoch + (row.position + 1) / row.pool_size

    def _microbatch_loop(self, draws):
        for draw in draws:
            local_items = draw[0] if self.config.stream_loss_ids else draw
            batch = self._collate(local_items)
            if self.config.stream_loss_ids:
                start = self.dp_rank * self.local_bs
                local = draw[1][start:start + self.local_bs]
                attach_stream_ids(batch, ((row.stream, row.input_tokens) for row in local))
                self._record_draw(draw[1])
            if self.config.num_mtp_layers:
                tails = []
                end = 0
                for inputs, labels in local_items:
                    end += labels.numel()
                    tails.append((end - 1, inputs["mtp_final_position"]))
                attach_mtp_target_mask(batch, tails)
            self._yielded += 1
            yield batch

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._generator)

    def _image_recipes(self) -> tuple[tuple[int, str], ...]:
        return tuple(
            (index, KIMI_IMAGE_RECIPE)
            for index, stream in enumerate(self.streams_eff)
            if (policy := stream.resolution_policy) is not None
            and uses_kimi_grid(image_family(stream), policy.min_pixels, policy.max_pixels)
        )

    def _mix_digest(self) -> str:
        """Bind token replay to the ordered sources, masks, packing and proportions."""
        from titaninfra.data.grain_packing import digest

        streams = []
        for stream, rows in zip(self.config.streams, self._rows, strict=True):
            # IndexedSource repeats a snapshot digest, whereas RecordV1 supplies
            # distinct row digests. Compute this once, never on the save path.
            source = sha256()
            for row in rows:
                source.update(row.digest.encode())
            streams.append((stream.model_dump(mode="json"), len(rows), source.hexdigest()))
        return digest(streams)

    def _mix_plan(self, unit: str) -> tuple:
        if self._source_digest is None:
            self._source_digest = self._mix_digest()
        return unit, self.config.shuffle, self.config.shuffle_seed, self._source_digest

    def state_dict(self) -> dict:
        # Keep the three v1 DCP paths. The tuple is one bytes leaf, so a v1
        # reader calling int(yielded) fails instead of replaying the wrong count.
        cursor = (self._yielded, self.local_bs, self.config.gas, self.size)
        recipes = self._image_recipes()
        if self.quota_plan is not None:
            return {
                "token_loader_version": 5,
                "yielded": (*cursor, recipes, self.quota_plan.digest, self.quota_plan.steps),
                "world_size": self.dp_world_size,
            }
        if self.mix_unit != "row":
            return {
                "token_loader_version": 4,
                "yielded": (*cursor, recipes, self._mix_plan(self.mix_unit)),
                "world_size": self.dp_world_size,
            }
        return {
            "token_loader_version": 3 if recipes else 2,
            "yielded": (*cursor, recipes) if recipes else cursor,
            "world_size": self.dp_world_size,
        }

    def _restore_position(self, state: dict) -> tuple[int, int, bool, str]:
        """Translate the global packed-row cursor to the destination DP mesh."""
        from titaninfra.config.data import saved_preload_mix_unit

        version = state.get("token_loader_version")
        source_dp = state.get("world_size")
        cursor = state.get("yielded")
        saved = saved_preload_mix_unit(version, cursor)
        if (version == 5) != (self.quota_plan is not None) or (version == 4 and self.config.legacy_quotas):
            raise ValueError("full_preload quota mode conflicts with the saved cursor")
        if type(source_dp) is not int or source_dp < 1:
            raise ValueError("Invalid full_preload world_size")
        recipes = self._image_recipes()
        if version == 5:
            assert self.quota_plan is not None
            if (
                not isinstance(cursor, tuple) or len(cursor) != 7 or cursor[4] != recipes
                or cursor[5] != self.quota_plan.digest
                or type(cursor[6]) is not int or cursor[6] != self.quota_plan.steps
            ):
                raise ValueError("full_preload quota plan, image preprocessing or horizon changed")
            cursor = cursor[:4]
        unit = resolve_mix_unit(self.streams_eff, self.requested_mix_unit, saved=saved)
        if version == 4:
            if cursor[5] != self._mix_plan(unit):
                raise ValueError("full_preload mix_unit or token mixing plan changed, rebuild the data cursor")
            if cursor[4] != recipes:
                raise ValueError("full_preload image preprocessing changed, rebuild the data cursor")
            cursor = cursor[:4]
        elif version == 3 or (recipes and version != 5):
            # Sizing changes which samples fit and which rows pack together.
            # Never apply the previous packed-row count to a different grid.
            if (
                not recipes or version != 3 or not isinstance(cursor, tuple)
                or len(cursor) != 5 or cursor[4] != recipes
            ):
                raise ValueError("full_preload image preprocessing changed, rebuild the data cursor")
            cursor = cursor[:4]
        width = self.dp_world_size * self.local_bs
        rows_per_step = width * self.config.gas
        if version == 1:
            # Historical saves require the original local batch and sequence length.
            count, local_bs = cursor, self.local_bs
            if rows_per_step % (local_bs * source_dp):
                raise ValueError("Incompatible full_preload v1 batch size")
        else:
            if not isinstance(cursor, tuple) or len(cursor) != 4 or any(type(x) is not int for x in cursor):
                raise ValueError(f"Invalid full_preload v{version} cursor")
            count, local_bs, gas, length = cursor
            if local_bs < 1 or gas < 1 or length != self.size or source_dp * local_bs * gas != rows_per_step:
                raise ValueError("full_preload requires the same sequence length and global batch size")
        if type(count) is not int or count < 0:
            raise ValueError("Invalid full_preload yielded count")
        target, remainder = divmod(count * source_dp * local_bs, width)
        resized = (source_dp, local_bs) != (self.dp_world_size, self.local_bs)
        if resized and (not self.config.repeat or remainder or target % self.config.gas):
            raise ValueError("Resize full_preload only at a complete optimizer step")
        if self._max_microbatches is not None and target > self._max_microbatches:
            raise ValueError("full_preload cursor exceeds the finite input budget")
        if self.config.training_steps is not None and target > self.config.training_steps * self.config.gas:
            raise ValueError("full_preload cursor exceeds the training horizon")
        return target, source_dp, resized, unit

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        target, source_dp, resized, unit = self._restore_position(state)
        self._restore_mix_unit(unit)
        self._exposure_history.clear()
        # Advance only sampling and packing. Already consumed rows never need
        # token collation or multimodal tensor assembly during replay.
        draws = self._draw_rows()
        if self.data_epochs is not None:
            self.last_draw = ()
            self.data_epochs.clear()
        for _ in range(target):
            draw = next(draws)
            if self.data_epochs is not None:
                self._record_draw(draw[1])
        self._generator = self._microbatch_loop(draws)
        self._yielded = target
        self._source_dp = source_dp
        self._resized = resized

    def reconcile_train_state(self, engine) -> None:
        """Check both restored counters before training and rebase the per-rank token count."""
        if engine is None:
            if self._resized:
                raise ValueError("Resizing full_preload requires the saved train_state")
            return
        step, seen = engine.num_completed_steps, engine.ntokens_seen
        if type(step) is not int or step < 0 or step * self.config.gas != self._yielded:
            raise ValueError("full_preload cursor and train_state.step disagree")
        # TorchTitan counts padded input slots once per physical microbatch,
        # divided by CP. TP and PP copies do not multiply the loss mesh.
        cp = engine.parallelism_context.cp
        per_rank, remainder = divmod(self._num_tokens, cp)
        expected = self._yielded * per_rank
        if remainder or type(seen) is not int or seen * self._source_dp != expected * self.dp_world_size:
            raise ValueError("full_preload cursor and train_state.ntokens_seen disagree")
        engine.ntokens_seen = expected

    def close(self) -> None:
        self.closed = True
