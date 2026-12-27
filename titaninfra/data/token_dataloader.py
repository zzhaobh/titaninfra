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
- ``proportion`` streams draw with their explicit weights for ``steps``.
- ``repeat`` streams use repeat quotas for slot weights. Training continues
  the same draws until the final optimizer step has all its microbatches.
- ``state_dict`` / ``load_state_dict`` checkpoint a deterministic cursor and
  restore by exact replay of the microbatch stream (no MDS state format).
"""

from __future__ import annotations

import logging
import math
import random
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torchtitan.components.data.loader import BaseDataLoader

from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.packer import MMDoc, PackedSample, StreamingPacker, strategy_to_pack_mode
from titaninfra.data.sft_utils import load_hf_tokenizer
from titaninfra.data.token_collators import _CheckedCollator, _FlatTokenCollator

__all__ = ["TokenTextDataLoader", "compute_repeat_plan"]

logger = logging.getLogger(__name__)


def packed_sample_to_item(ps: PackedSample) -> tuple[dict[str, object], torch.Tensor] | None:
    """Convert an unshifted packed sample of length L+1 to (input L, labels L) item."""
    input_ids = list(ps.input_ids[:-1])
    labels = list(ps.labels[1:])
    if not input_ids or len(input_ids) != len(labels):
        return None
    item: dict[str, object] = {"input": torch.tensor(input_ids, dtype=torch.long)}
    if ps.positions is not None:
        pos = list(ps.positions[:-1])
        if len(pos) == len(input_ids):
            item["positions"] = torch.tensor(pos, dtype=torch.long)
    if ps.loss_weights is not None:
        weights = list(ps.loss_weights[1:])
        if len(weights) == len(input_ids):
            item["loss_weights"] = torch.tensor(weights, dtype=torch.float32)
    if ps.pixel_values is not None:
        item["pixel_values"] = ps.pixel_values
        item["grid_thw"] = ps.grid_thw
    return item, torch.tensor(labels, dtype=torch.long)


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
                if outcome.reason and stream.data_type == "messages":
                    dropped[outcome.reason] += 1
                continue
            doc = outcome.document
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
        item = _ordinary_ce_item(ps)
        if item is not None:
            pool.append(item)
    return pool


def load_stream_rows(stream: StreamConfig) -> list:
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
    n = len(source)
    rows = []
    page = 1024
    for start in range(0, n, page):
        rows.extend(source.take(list(range(start, min(start + page, n)))))
    return rows


def effective_streams(streams: list[StreamConfig]) -> list[StreamConfig]:
    """Normalize SFT encoder family per stream without touching text labels."""
    out = []
    for i, s in enumerate(streams):
        updates = {}
        if s.stream_id is None:
            updates["stream_id"] = f"stream_{i}_{s.resolve_stream_id()}"
        if s.data_type == "messages":
            fam = s.family or s.tokenizer_name
            if not fam:
                raise ValueError(f"message stream {s.local} requires family or tokenizer_name")
            updates["family"] = fam
        out.append(s.model_copy(update=updates) if updates else s)
    return out


def _repeat_budget(slots: float, global_microbatch_size: int, gas: int) -> tuple[int, int]:
    """Return complete optimizer steps and microbatches, including the final pipeline group."""
    per_step = max(1, gas)
    microbatches = max(1, math.ceil(slots / max(1, global_microbatch_size)))
    steps = (microbatches + per_step - 1) // per_step
    return steps, steps * per_step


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
    """Compute (derived total optimizer steps, slot weights) for repeat mode.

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
    total_steps, _ = _repeat_budget(total_raw, local_batch_size * dp_world_size, gas)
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

        def __post_init__(self):
            BaseDataLoader.Config.__post_init__(self)
            if type(self.num_workers) is not int or self.num_workers != 0:
                raise ValueError("TokenTextDataLoader packs in the current process. Set num_workers=0.")
            if type(self.gas) is not int or self.gas < 1:
                raise ValueError("full_preload requires a positive microbatch count per step")
            if not self.streams:
                raise ValueError("TokenTextDataLoader requires at least one stream")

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
        self.dp_world_size = max(1, int(dp_world_size))
        self._source_dp = self.dp_world_size
        self._resized = False
        self.dp_rank = int(dp_rank)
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
        msg_path = config.hf_tokenizer_path or getattr(tokenizer, "tokenizer_path", "") or ""
        self._msg_tok = None
        if any(s.data_type == "messages" for s in config.streams):
            self._msg_tok = load_hf_tokenizer(msg_path)

        self.streams_eff = effective_streams(config.streams)
        self._rows = [load_stream_rows(s) for s in self.streams_eff]
        for i, rows in enumerate(self._rows):
            if not rows:
                raise ValueError(f"data stream {i} ({self.streams_eff[i].local}) has no rows")

        self._pools: dict[tuple[int, int], list] = {}
        base_lengths = [max(1, len(self._pool(i, 0))) for i in range(len(self.streams_eff))]

        is_repeat_mode = all(s.repeat is not None for s in self.streams_eff)
        if is_repeat_mode:
            raw_w = [float(s.repeat) * base_lengths[i] for i, s in enumerate(self.streams_eff)]
        elif all(s.proportion is not None for s in self.streams_eff):
            raw_w = [float(s.proportion) for s in self.streams_eff]
        elif all(s.choose is not None for s in self.streams_eff):
            raw_w = [float(s.choose) for s in self.streams_eff]
        else:
            raw_w = [1.0] * len(self.streams_eff)
        total_raw = sum(raw_w) if sum(raw_w) > 0 else float(len(raw_w))
        self._weights = [w / total_raw for w in raw_w]

        k_global = max(1, self.local_bs * self.dp_world_size)
        if not config.repeat:
            self._max_microbatches: int | None = max(1, sum(base_lengths) // k_global)
        elif is_repeat_mode:
            _, self._max_microbatches = _repeat_budget(total_raw, k_global, config.gas)
        else:
            self._max_microbatches = None

        self._stream_indices = list(range(len(self.streams_eff)))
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
                if any("pixel_values" in item for item, _ in items):
                    if self.outer._mm_collate is None:
                        from titaninfra.data.multimodal.mm_collate import MMCollator

                        self.outer._mm_collate = MMCollator(
                            self.outer._text_tok,
                            num_tokens_per_microbatch=self.outer._num_tokens,
                            max_context_length=self.outer.size,
                            pad_id=self.outer._pad_id,
                            **mrope_options,
                        )
                    return self.outer._mm_collate(items)
                return self.outer._text_collate(items)

        selector = _Selector(self)
        self._collate = (
            _CheckedCollator(selector, int(label_vocab))
            if label_vocab is not None and label_vocab > 0
            else selector
        )
        self._generator = self._microbatch_loop(self._draw_rows())

    def _tok_for(self, stream: StreamConfig):
        return self._text_tok if stream.data_type == "text" else self._msg_tok

    def _pool(self, idx: int, epoch: int):
        key = (idx, epoch)
        pool = self._pools.get(key)
        if pool is None:
            pool = pack_stream_pool(
                self._rows[idx],
                self.streams_eff[idx],
                self._tok_for(self.streams_eff[idx]),
                self.size,
                epoch,
                shuffle=self.config.shuffle,
                shuffle_seed=self.config.shuffle_seed,
                stream_index=idx,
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
            self._pools[key] = pool
        return pool

    def _draw_rows(self):
        rng = random.Random(self.config.shuffle_seed)
        cursors = [0] * len(self.streams_eff)
        epochs = [0] * len(self.streams_eff)
        k_global = max(1, self.local_bs * self.dp_world_size)

        def next_chunk(idx: int):
            pool = self._pool(idx, epochs[idx])
            pos = cursors[idx]
            if pos >= len(pool):
                epochs[idx] += 1
                cursors[idx] = 0
                pool = self._pool(idx, epochs[idx])
                pos = 0
            cursors[idx] = pos + 1
            return pool[pos]

        produced = 0
        while self._max_microbatches is None or produced < self._max_microbatches:
            selected = rng.choices(self._stream_indices, weights=self._weights, k=k_global)
            global_items = [next_chunk(idx) for idx in selected]
            start = self.dp_rank * self.local_bs
            end = min(k_global, start + self.local_bs)
            local_items = global_items[start:end]
            while len(local_items) < self.local_bs:
                local_items.append(next_chunk(0))
            produced += 1
            yield local_items

    def _microbatch_loop(self, draws):
        for local_items in draws:
            batch = self._collate(local_items)
            self._yielded += 1
            yield batch

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._generator)

    def state_dict(self) -> dict:
        # Keep the three v1 DCP paths. The tuple is one bytes leaf, so a v1
        # reader calling int(yielded) fails instead of replaying the wrong count.
        return {
            "token_loader_version": 2,
            "yielded": (self._yielded, self.local_bs, self.config.gas, self.size),
            "world_size": self.dp_world_size,
        }

    def _restore_position(self, state: dict) -> tuple[int, int, bool]:
        """Translate the global packed-row cursor to the destination DP mesh."""
        version = state.get("token_loader_version")
        source_dp = state.get("world_size")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported full_preload token_loader_version")
        if type(source_dp) is not int or source_dp < 1:
            raise ValueError("Invalid full_preload world_size")
        cursor = state.get("yielded")
        width = self.dp_world_size * self.local_bs
        rows_per_step = width * self.config.gas
        if version == 1:
            # Historical saves require the original local batch and sequence length.
            count, local_bs = cursor, self.local_bs
            if rows_per_step % (local_bs * source_dp):
                raise ValueError("Incompatible full_preload v1 batch size")
        else:
            if not isinstance(cursor, tuple) or len(cursor) != 4 or any(type(x) is not int for x in cursor):
                raise ValueError("Invalid full_preload v2 cursor")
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
        return target, source_dp, resized

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        target, source_dp, resized = self._restore_position(state)
        # Advance only sampling and packing. Already consumed rows never need
        # token collation or multimodal tensor assembly during replay.
        draws = self._draw_rows()
        for _ in range(target):
            next(draws)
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
