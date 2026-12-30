"""Offline continuity check for a trusted historical ordinary training run.

Use the original revision to retain its run/config pair, FULL DCP and an
independent control trace. Run the same prefix through native Grain in a
different output directory. Only a matching, already sealed Grain step is
eligible for normal restore. A preload counter cannot reconstruct Grain's
per-step evidence or RNG streams. This module never writes a checkpoint.

Supported replays use one sequential text stream, v4 token mixing,
verified v1/v2 weighted row draws with their original advancing RNG,
one complete ordered v3 Kimi image pass, or v5 finite no_pack or
sequential full_sample quotas. Require full-width
rows and no exclusions. Only v5 no_pack text may pad its
final update with whole empty rows. Only v3/v5 ordered message SFT
with one row per microbatch permits masked labels with binary CE.
Text SFT may accumulate rows in their original physical order. Image SFT
requires the pinned native Kimi image recipe. Only v5 supports freezing the
whole vision encoder with a verified ownership marker in the original FULL save.
The target replay always uses one rank. A pure DP2 source requires rank-ordered
evidence and a v2, v4 or v5 cursor with explicit geometry. Preserve local
collations except for v5 padded text, which checks each original microbatch
against its exact slice of a single global batch.
Checksums are pins from the frozen control. DCP metadata contains pickle
and must be trusted.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import islice, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed.checkpoint as dcp

from titaninfra.checkpointing import grain
from titaninfra.config import StreamConfig
from titaninfra.config.data import is_finite_text_quota, saved_preload_mix_unit, saved_preload_v2
from titaninfra.config.train import _RETIRED_WORKER_OPTIONS, _discard_saved_worker_options, _validate_grain_checkpoint
from titaninfra.data.grain_packing import digest, tensor_id
from titaninfra.data.record_quota import quota_count
from titaninfra.monitoring.lifecycle import resolved_layer_lr_digest
from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

if TYPE_CHECKING:
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.grain_packing import Stream


# The last revision before the v2 cursor. Verify the actual archived
# package too. RunOutput._code recorded HEAD even for modified sources.
_V1_COMMIT = "72f49cf114b66d9125226f3e57e935df770cb6da"
_V1_ENGINE_SHA256 = "de47ecb65be127d8f62f7ac350978ca51934d93503ddb74956717393ab7c0f2e"


@dataclass(frozen=True)
class PreloadControl:
    """Capture at the source, before looking at the destination run.

    The trace covers committed rows from step zero and one further complete
    update from an uninterrupted control. Fold each observed source span and
    actual collated microbatch with append_batch, starting with an empty
    string, in microbatch then DP-rank order. For packed or shuffled text
    and historical loss_tokens include the entire training horizon, use
    physical source indices and count admitted documents before packing.
    The asset digest is digest([file_sha256, ...]) in processor asset order.

    For v5 finite quotas, a mix or a shuffled single stream that wraps, supply stream_id
    for every row, including epoch zero. Record each observed pool epoch.
    For v5 record the complete horizon using the original quota plan spans.
    If a row crosses passes, supply the ordered tuple of occurrence epochs,
    one per span. Keep the integer epoch for all other rows. The draw
    counter itself does not encode passes.
    For a partial final v5 no_pack text batch pass only the real rows
    and tail_pad_id from the original collator. Retain the entire batch.
    For a completely empty rank or accumulation slot, also pass the
    original seq_len as tail_row_width, with rows=(). Never skip a slot.
    For v3 images record every named source span and batch in order over
    one complete pass. The cursor alone only identifies the grid recipe.
    For v3/v5 message SFT use append_batch(masked=True) on each
    actual batch. Pin the complete native tokenizer asset list, including
    the template and special tokens, in the same order as Grain.
    For full_sample image messages keep the original inline media and
    collator outputs. The trace binds the actual pixels, grids and markers.
    For a mix, pin source_sha256
    as digest([(stream_id, file_sha256, admitted_count), ...]) and assets_sha256
    as digest([(stream_id, asset_digest), ...]), both in recipe order.
    Admission and exclusion counts are totals across all streams.
    For v1 weighted draws pin engine_sha256 from the original sealed
    source package. For mixed v2/v4 packed runs also provide that original
    package directory as engine_root for readback. Never infer the pin
    from a commit or a later checkout.
    """

    backend: Literal["full_preload", "in_memory", "torchtitan"]
    sampler_version: int
    world_size: int
    run_sha256: str
    checkpoint_sha256: str
    source_sha256: str
    assets_sha256: str
    admitted_records: int
    excluded_records: int
    trace_sha256: str
    engine_sha256: str | None = None
    engine_root: Path | None = None


@dataclass(frozen=True)
class GrainMigration:
    """A verified path to pass to native Grain FULL restore, never a replacement cursor."""

    checkpoint: Path
    receipt: str
    step: int
    next_digest: str
    control: PreloadControl


class MigrationError(ValueError):
    """The supplied artifacts do not prove continuity."""


def _require(condition: bool, cause: str) -> None:
    if not condition:
        raise MigrationError(
            f"Cannot verify preload migration: {cause}. Resume the original DCP on its pinned revision "
            "with its original sources, tokenizer and topology. Preserve the control and replay Grain separately."
        )


def append_draw(
    previous: str, *, index: int, start: int, stop: int, batch, stream_id: str | None = None, epoch: int = 0
) -> str:
    """Fold an observed single-document span and the concrete model inputs into the control."""
    _require(start == 0 and stop == batch.input.numel() + 1, "partial document")
    return append_batch(previous, rows=((stream_id, epoch, ((index, start, stop),)),), batch=batch)


_TraceRow = tuple[str | None, int | tuple[int, ...], tuple[tuple[int, int, int], ...]]


def _image_batch_id(batch) -> str:
    """Seal the complete original image delivery, including binary weights."""
    from titaninfra.data.budget import KIMI_PATCH_SIDE
    from titaninfra.data.grain_loader import _batch_id

    kw = batch.model_kwargs
    pixels, grid, ids = kw["pixel_values"], kw["grid_thw"], kw["special_tokens"]
    _require(
        torch.is_tensor(pixels) and pixels.dtype == torch.float32 and pixels.ndim == 2
        and pixels.shape[1] == 3 * KIMI_PATCH_SIDE**2
        and torch.is_tensor(grid) and grid.dtype == torch.long and grid.ndim == 2
        and grid.shape[0] > 0 and grid.shape[1] == 3
        and isinstance(ids, dict) and ids.keys() == {"image_id", "video_id", "media_start_id"}
        and all(type(i) is int for i in ids.values()) and ids["image_id"] == ids["video_id"]
        and "loss_weights" in kw["loss_kwargs"],
        "invalid image batch, special tokens or supervision",
    )
    grids = grid.tolist()
    _require(
        all(t == 1 and h > 0 and w > 0 and not (h % 2 or w % 2) for t, h, w in grids)
        and sum(h * w for _, h, w in grids) == len(pixels)
        and int((batch.input == ids["image_id"]).sum()) * 4 == len(pixels)
        and int((batch.input == ids["media_start_id"]).sum()) == len(grids)
        and bool(torch.isfinite(pixels).all()),
        "invalid image grids, patches or media placeholders",
    )
    return _batch_id(batch)


def _check_tail_batch(batch, width: int, real: int, pad_id: int) -> None:
    """Validate the original collator's whole-row suffix independently of the source spans."""
    size = batch.input.numel()
    _require(
        batch.input.shape == batch.labels.shape == batch.positions.shape == batch.padding_mask.shape == (size,)
        and batch.input.dtype == batch.labels.dtype == batch.positions.dtype == torch.long
        and batch.padding_mask.dtype == torch.bool
        and batch.loss_token_counts.dtype == batch.routing_token_counts.dtype == torch.long
        and batch.loss_token_counts.shape == () and batch.routing_token_counts.shape == (1,)
        and int(batch.loss_token_counts) == int(batch.routing_token_counts[0]) == real,
        "invalid v5 padded tail tensors or counts",
    )
    offsets = torch.arange(size)
    padding = offsets >= real
    _require(
        torch.equal(batch.positions, offsets % width) and torch.equal(batch.padding_mask, padding)
        and torch.equal(batch.labels.eq(-100), padding) and batch.labels[:real].ge(0).all()
        and batch.input[real:].eq(pad_id).all(),
        "v5 padded tail positions, mask, labels or pad ID differ",
    )
    loss = batch.model_kwargs.get("loss_kwargs", {})
    ids = loss.get("stream_ids")
    _require(
        batch.model_kwargs.keys() <= {"loss_kwargs"} and loss.keys() <= {"stream_ids"}
        and (not loss or (
            torch.is_tensor(ids) and ids.dtype == torch.int32 and ids.shape == (size,)
            and ids[:real].eq(0).all() and ids[real:].eq(-1).all()
        )),
        "invalid v5 padded tail stream IDs or extra model inputs",
    )


def append_batch(
    previous: str, *, rows: tuple[_TraceRow, ...], batch, masked: bool = False, tail_pad_id: int | None = None,
    tail_row_width: int | None = None,
) -> str:
    """Fold (stream, epoch or cross-pass epochs, ordered source spans) and a collated batch."""
    size = batch.input.numel()
    _require(size > 0 and (bool(rows) or tail_row_width is not None), "invalid microbatch width")
    if tail_row_width is not None:
        # An empty rank has no span from which to infer the document width.
        _require(
            rows == () and not masked and type(tail_pad_id) is int and tail_pad_id >= 0
            and type(tail_row_width) is int and tail_row_width > 0 and size % tail_row_width == 0,
            "invalid empty v5 padded tail width or pad ID",
        )
        width = tail_row_width
    elif tail_pad_id is None:
        _require(size % len(rows) == 0, "invalid microbatch width")
        width = size // len(rows)
    else:
        sid, _, first_spans = rows[0]
        _require(
            not masked and type(tail_pad_id) is int and tail_pad_id >= 0 and isinstance(sid, str) and sid
            and all(
                stream == sid and type(epoch) is int and len(spans) == 1
                and spans[0][1] == 0 and type(spans[0][2]) is int and spans[0][2] > 1
                for stream, epoch, spans in rows
            ),
            "invalid v5 padded tail source rows",
        )
        ((_, _, stop),) = first_spans
        width = stop - 1
        _require(size % width == 0 and len(rows) < size // width, "invalid v5 padded tail width")
    for stream_id, epoch, spans in rows:
        if type(epoch) is tuple:
            _require(
                isinstance(stream_id, str) and bool(stream_id)
                and len(epoch) == len(spans) > 1
                and all(type(e) is int and e >= 0 for e in epoch)
                and epoch[0] < epoch[-1]
                and all(b - a in (0, 1) for a, b in pairwise(epoch))
                and all(start == 0 for _, start, _ in spans),
                "invalid cross-pass span epochs",
            )
        else:
            _require(
                type(epoch) is int and epoch >= 0 and (not epoch or isinstance(stream_id, str) and bool(stream_id)),
                "invalid stream epoch",
            )
        _require(
            all(
                type(i) is type(start) is type(stop) is int and i >= 0 and 0 <= start < stop
                and (part == 0 or start == 0)
                for part, (i, start, stop) in enumerate(spans)
            ) and sum(stop - start for _, start, stop in spans) == width + 1,
            "invalid packed source spans",
        )
    if tail_pad_id is not None:
        from titaninfra.data.grain_loader import _batch_id

        _check_tail_batch(batch, width, len(rows) * width, tail_pad_id)
        if not rows:
            return digest(["v5-no-pack-empty-v1", previous, width, tail_pad_id, _batch_id(batch)])
        return digest(["v5-no-pack-tail-v1", previous, rows, tail_pad_id, _batch_id(batch)])
    supervised = batch.labels.ne(-100)
    count = int(supervised.sum()) if masked else size
    _require(
        batch.input.shape == batch.labels.shape == batch.positions.shape == batch.padding_mask.shape == (size,)
        and not batch.padding_mask.any()
        and (0 < count < size if masked else supervised.all())
        and int(batch.loss_token_counts.sum()) == count
        and int(batch.routing_token_counts.sum()) == size,
        "masked, padded or partial row",
    )
    loss = batch.model_kwargs.get("loss_kwargs", {})
    image = masked and batch.model_kwargs.keys() == {"pixel_values", "grid_thw", "special_tokens", "loss_kwargs"}
    _require(
        (image or batch.model_kwargs.keys() <= {"loss_kwargs"})
        and loss.keys() <= ({"stream_ids", "loss_weights"} if masked else {"stream_ids"}),
        "additional model inputs or loss weighting",
    )
    fields = (
        batch.input,
        batch.labels,
        batch.positions,
        batch.padding_mask,
        batch.loss_token_counts,
        batch.routing_token_counts,
    )
    tensors = [] if image else [tensor_id(field) for field in fields]
    if masked:
        # Legacy ordinary CE elided the binary weights after checking them.
        # Grain supplies them explicitly. Never turn a fractional cost into a mask.
        weights = supervised.float()
        actual = loss.get("loss_weights", weights)
        ids = loss.get("stream_ids")
        _require(
            len(rows) == 1 and isinstance(rows[0][0], str) and rows[0][0]
            and all(start == 0 and stop >= 2 for _, start, stop in rows[0][2])
            and torch.is_tensor(actual) and actual.dtype == weights.dtype and torch.equal(actual, weights)
            and (ids is None or torch.is_tensor(ids) and ids.shape == (size,) and ids.eq(0).all()),
            "SFT requires whole documents and binary CE matching the labels",
        )
        # Shift once over the whole packed row. A new prompt's first token
        # must never be a supervised target of the preceding document.
        positions = torch.cat([torch.arange(stop) for _, _, stop in rows[0][2]])[:-1]
        _require(
            torch.equal(batch.positions, positions) and not supervised[:-1][positions[1:] == 0].any(),
            "SFT document positions or shifted supervision cross a boundary",
        )
        if image:
            # Both image cursor versions share the original v5 trace encoding.
            # The pinned FULL checkpoint independently binds the cursor version.
            return digest(["v5-image-sft-v1", previous, rows, _image_batch_id(batch)])
        owners = tensor_id(ids) if ids is not None else None
        return digest(["v5-sft-batch-v1", previous, rows, tensors, tensor_id(weights), owners])
    if len(rows) != 1 or len(rows[0][2]) != 1 or rows[0][2][0][1]:
        return digest(["packed-batch-v1", previous, rows, tensors])
    # Preserve every existing single-document trace byte for byte.
    (stream_id, epoch, ((index, start, stop),)), = rows
    row = digest([previous, index, start, stop, tensors])
    if epoch:
        return digest([stream_id, epoch, row])
    return row if stream_id is None else digest([stream_id, row])


def _sha(path: Path) -> str:
    return read_checkpoint_hash(path, nonempty=True)[1]


def engine_sha256(root: Path) -> str:
    """Pin the original source archive's titaninfra/ inventory, including empty files."""
    package = root / "titaninfra"
    _require(package.is_dir() and not package.is_symlink(), "missing original engine source")
    files = {}
    for path in package.rglob("*"):
        _require(not path.is_symlink(), "linked engine source")
        if not path.is_dir():
            files[path.relative_to(root).as_posix()] = read_checkpoint_hash(path)[1]
    _require(bool(files), "empty original engine source")
    return digest(files)


def checkpoint_sha256(path: Path) -> str:
    """Pin the original DCP inventory and bytes without adding files to it."""
    shards = sorted(path.glob("*.distcp"))
    _require(bool(shards) and not path.is_symlink(), "missing original DCP shards")
    return digest({p.name: _sha(p) for p in (path / ".metadata", *shards)})


def _check_replay_directories(
    control: PreloadControl, attempt: Path, checkpoint: Path, cfg: GrainLoader.Config
) -> None:
    """Keep disposable Grain indexes and admission transcripts out of the frozen control."""
    from titaninfra.data.grain_cache import cache_root
    from titaninfra.data.grain_metadata import check_directory

    try:
        archives = [attempt.resolve(), checkpoint.resolve()]
        if isinstance(control.engine_root, Path):
            archives.append((control.engine_root / "titaninfra").resolve())
        outputs = [
            check_directory(path, cfg.streams)
            for path in (cfg.metadata_dir, cfg.shared_metadata_dir, cfg.index_directory)
            if path is not None
        ]
        # resolve_sources creates this directory even on a cold cache. Calling
        # cache_directory(create=False) would miss exactly that first write.
        root = cache_root()
        if root is not None:
            outputs.append((root / "index-v1").resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise MigrationError("Unsafe Grain replay cache directory. Keep caches outside the original archive.") from exc
    _require(
        not any(path.is_relative_to(root) for path in outputs for root in archives),
        "Grain replay cache overlaps the original archive",
    )


def _manifest(root: Path) -> tuple[dict, dict]:
    from titaninfra.planning.recovery import check_grain_policy

    run = json.loads((root / "run.json").read_text())
    cfg = json.loads((root / "resolved_config.json").read_text())
    expected = cfg.pop("sha256", None)
    actual = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()
    _require(
        run["role"] == "trainer"
        and run["rank"] == 0
        and run["task"] in ("pretrain", "cpt", "sft")
        and run["save_weights"] is True
        and run["resolved_config_sha256"] == expected == actual
        and run.get("resolved_layer_lr_sha256") == resolved_layer_lr_digest(cfg, actual)
        and re.fullmatch("[0-9a-f]{40}", run["code"]["commit"]) is not None,
        "unverified ordinary run or resolved configuration",
    )
    # Old Grain recipes recorded explicit worker policies in resolved_config,
    # but replay_options never included them in a stream or cursor identity.
    # Verify the original bytes above before editing the comparison copy.
    train = cfg["train"]
    try:
        check_grain_policy(train)
    except ValueError as exc:
        raise MigrationError(str(exc)) from exc
    _require("grain_worker_limit" not in train, "grain_worker_limit was never a saved option")
    if _RETIRED_WORKER_OPTIONS.intersection(train):
        streaming = train.get("data_loading") == "streaming" and "data_backend" not in train
        old_inline = train.get("data_backend") in ("in_memory", "torchtitan") and "data_loading" not in train
        preload = train.get("data_loading") == "full_preload" and "data_backend" not in train
        _require(streaming or old_inline or preload, "missing or ambiguous loader for saved worker options")
        try:
            _discard_saved_worker_options(train, allow_limits=streaming or old_inline)
        except ValueError as exc:
            raise MigrationError(f"Invalid archived worker options: {exc}") from exc
        active = train.keys() & _RETIRED_WORKER_OPTIONS
        _require(not active, f"active worker options on full_preload: {sorted(active)}")
    for stream in (*cfg["streams"], *(train.get("val_streams") or ())):
        if "cache_policy" in stream:
            _require(
                train.get("data_loading") == "streaming" and "data_backend" not in train
                and stream["cache_policy"] in ("auto", "stream", "window", "resident"),
                "invalid archived Grain cache_policy",
            )
            del stream["cache_policy"]
            StreamConfig.model_validate(stream)
    return run, cfg


def _read_v1_rows(control: PreloadControl, run: dict, cfg: dict) -> None:
    """Read the archived v1 recipe after its original bytes have been verified."""
    train = cfg["train"]
    _require(
        control.backend == "full_preload" and run["code"] == {"commit": _V1_COMMIT}
        and run.get("git_dirty", False) is False
        and control.engine_sha256 == _V1_ENGINE_SHA256,
        "v1 engine source unknown or changed",
    )
    # This engine always used row weights. It predates both the mix_unit
    # field and the legacy_weighted receipt written on much later restarts.
    _require(
        run["task"] == "pretrain" and "mix_unit" not in train and "mix_unit" not in run
        and "preload_quota" not in run and train["optimizer"]["name"] == "AdamW"
        and not train.get("val_streams")
        and all(s["data_type"] == "text" and s.get("truncate_at_last_segment") is False for s in cfg["streams"]),
        "unsupported v1 training or sampling evidence",
    )
    # The retired text option was always False. Drop it only from this
    # in-memory comparison, preserving the source hash and cursor version.
    for stream in cfg["streams"]:
        del stream["truncate_at_last_segment"]


def _packed_pool_size(stream: Stream, size: int, window: int) -> int:
    """Count a sequential legacy repeat pool using Grain's bounded metadata iterator."""
    from titaninfra.data.grain_loader import _evaluation
    from titaninfra.data.grain_sources import MAX_WINDOW

    _require(
        type(size) is type(window) is int and size > 0 and 0 < window <= MAX_WINDOW,
        "invalid packed-pool repeat geometry",
    )
    rows = documents = 0
    # The evaluator can skip filtered documents. Every raw index must
    # contribute exactly one start, even outside the requested fraction.
    for ref in _evaluation((stream,), size, False, window):
        _require(
            ref.row.loss_tokens == ref.row.input_tokens == size,
            "packed-pool repeat needs full-width supervised rows",
        )
        for span in ref.spans:
            if not span.start:
                _require(span.occurrence.index == documents, "filtered packed-pool repeat record")
                documents += 1
        rows += 1
    _require(rows > 0 and documents == len(stream.source), "incomplete packed-pool repeat coverage")
    return rows


def _weighted_replay(
    control: PreloadControl, run: dict, cfg: dict, config: GrainLoader.Config, loader: GrainLoader | None
) -> GrainLoader.Config:
    """Project a proven weighted sampler onto historical row draws in memory only."""
    from titaninfra.data.grain_startup import resolve_sources
    from titaninfra.data.grain_workers import streams as open_streams
    from titaninfra.data.stream_mix import legacy_repeat_budget

    streams, train = cfg["streams"], cfg["train"]
    single = len(streams) == 1
    receipt = run.get("preload_quota")
    width = train["local_batch_size"] * control.world_size
    gas = train["global_batch_size"] // width
    choose = all(type(s.get("choose")) is int and s["choose"] > 0 and s.get("repeat") is None for s in streams)
    repeat = all(
        s.get("choose") is None and type(s.get("repeat")) in (int, float) and s["repeat"] > 0 for s in streams
    )
    _require(
        control.backend == "full_preload"
        and control.sampler_version in (1, 2)
        and config.mix_unit in (None, "row")
        and (not single or not config.shuffle or config.preload_v2)
        and (choose or repeat)
        and all(s.get("proportion") is None for s in streams)
        and type(gas) is int
        and gas > 0,
        "weighted choose or packed-pool repeat requires verified legacy_weighted semantics",
    )
    if control.sampler_version == 2:
        _require(
            isinstance(receipt, dict)
            and set(receipt) == {"mode", "cursor_version_loaded", "steps"}
            and receipt.get("mode") == "legacy_weighted"
            and type(receipt.get("cursor_version_loaded")) is int
            and receipt["cursor_version_loaded"] in (1, 2)
            and type(receipt.get("steps")) is int,
            "missing or inconsistent legacy_weighted v2 receipt for weighted choose or packed-pool repeat",
        )
    if loader is None:
        # Verify the original stream pins before changing their sampling fields.
        _require(
            streams == [_legacy_stream(s) for s in config.streams]
            and all(
                s.local and not s.remote and s.stream_id and s.data_type == "text"
                and (
                    s.pack_strategy.value in ("no_pack", "full_sample")
                    or single and s.pack_strategy.value == "hard_truncate"
                )
                and s.resolution_policy is None
                for s in config.streams
            ),
            "legacy weighted source streams or order changed",
        )
        opened = resolve_sources(config, open_streams)
    else:
        opened = loader.local
    counts = [len(opened[s["stream_id"]].source) for s in streams]
    _require(min(counts) > 0, "empty legacy weighted pool")
    # Only repeat needs a packed pool count. A weighted choose uses its
    # recorded step count, even when K differs from the number of rows.
    if repeat and config.packed_trace is not None:
        counts = [_packed_pool_size(opened[s["stream_id"]], train["seq_len"], config.window) for s in streams]
    raw = [
        float(s["choose"]) if choose else float(s["repeat"]) * count
        for s, count in zip(streams, counts, strict=True)
    ]
    total = sum(raw)
    _require(math.isfinite(total) and total > 0, "invalid legacy pool weights")
    # Repeat replaced the requested step count after resolved_config was
    # written. Verify its actual optimizer horizon, including the final group.
    steps = train["steps"] if choose else legacy_repeat_budget(total, width, gas)[0]
    _require(
        type(steps) is int and (receipt is None or steps == receipt["steps"]) and config.steps in (None, steps),
        "legacy weighted training horizon differs",
    )
    if single and repeat and not config.preload_v2:
        _require(steps * train["global_batch_size"] <= counts[0], "single-stream repeat requires pool rollover")
    weights = [value / total for value in raw]
    # The planner normalizes its proportions again. Use an exact binary
    # rescaling if that operation would change a random.choices boundary.
    projected = weights
    if sum(weights) != 1.0:
        exponent = math.frexp(max(raw))[1]
        projected = [math.ldexp(value, -exponent) for value in raw]
    mass = sum(projected)
    _require(
        all(x > 0 for x in projected) and [x / mass for x in projected] == weights,
        "cannot preserve the original row weights exactly",
    )
    train["steps"] = steps
    # A single positive weight always chose the sole stream. Omit quotas
    # so Grain does not reselect records or rederive a different horizon.
    rates = [None] if single else projected
    cfg["streams"] = [
        dict(stream, choose=None, repeat=None, proportion=w) for stream, w in zip(streams, rates, strict=True)
    ]
    if loader is not None:
        return config
    bound = [
        s.model_copy(update=dict(choose=None, repeat=None, proportion=w))
        for s, w in zip(config.streams, rates, strict=True)
    ]
    pins = tuple(replace(opened[s.stream_id], config=s).identity for s in bound)
    return replace(config, streams=bound, pinned=pins, steps=steps, mix_unit=train.get("mix_unit") if single else "row")


def _legacy_stream(stream):
    # Historical manifests omitted implicit BOS/EOS. Using replay_options()
    # would introduce resolved fields that their checksums never included.
    return stream.model_dump(mode="json")


def _image_inputs(run: dict, cfg: dict, config: GrainLoader.Config, stream: StreamConfig, path: Path):
    """Admit the native embedded-image encoder and its supported AdamW layouts."""
    from titaninfra.config import ModelConfig, TrainConfig
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.config._grain_inputs import grain_inputs
    from titaninfra.data.grain_kimi_tokenizer import KimiProcessor

    _require(type(config.processors[0]) is KimiProcessor, "unexpected image tokenizer")
    model = ModelConfig.from_manifest(cfg["model"], model_execution=run.get("model_execution"))
    inputs = grain_inputs(model)
    train = cfg["train"]
    # Check the replay against the same decoder admission as a fresh Grain
    # launch. The original manifest and quota remain independently pinned.
    replay_train = TrainConfig.from_manifest(
        dict(train, data_loading="streaming", grain_budget_policy=config.budget_policy)
    )
    try:
        validate_grain_decoder(model, replay_train, world_size=1, streams=[stream])
    except ValueError as exc:
        raise MigrationError(f"image replay is incompatible with Grain: {exc}") from exc
    _require(
        inputs.vision == "kimi_vl" and stream.family == inputs.family
        and stream.resolution_policy == inputs.native_resolution()
        and stream.pack_strategy.value == "full_sample" and stream.sft_mask_mode == "manual"
        and config.processors[0] == KimiProcessor(str(path.resolve()), messages=True)
        and config.spatial_merge_size == 2 and config.budget_policy == "cumulative"
        and not (path / "vocab_override.json").exists(),
        "image SFT requires the original tokenizer, media recipe and full_sample layout",
    )
    _require(
        (model.attn_backend, model.attn_mask_type, model.ep_backend) == ("flex", "block_causal", "standard")
        and not (model.lora or model.freeze_router or model.freeze_expert_bias or model.compile)
        and not (model.kernels.overrides or model.kernel_impls or train.get("torchtitan_overrides"))
        and train.get("vision_training") is None
        and not train["optimizer"].get("layer_lr_overrides") and not train.get("exclude_from_loading"),
        "image SFT requires native block-causal Flex without extra optimizer controls",
    )
    return inputs


def _record_source(control: PreloadControl, run: dict, cfg: dict, config: GrainLoader.Config) -> None:
    """Bind a complete v3 image pass or a v5 finite selection to its archived inputs."""
    train = cfg["train"]
    _require(
        type(control.admitted_records) is type(control.excluded_records) is int
        and control.admitted_records > 0 and control.excluded_records == 0
        and len(config.streams) == len(cfg["streams"]) == 1
        and config.streams[0].pack_strategy.value in ("no_pack", "full_sample")
        and config.streams[0].proportion is None
        and type(config.seed) is type(train["shuffle_seed"]) is int and config.seed == train["shuffle_seed"]
        and config.mix_unit in (None, "row") and config.saved_mix_unit in (None, "row")
        and train.get("grain_end_policy", "strict") == "strict"
        and train.get("grain_budget_policy", "exact") == "exact",
        "requires a single unfiltered no_pack or full_sample stream with its original seed",
    )
    stream, = config.streams
    v3 = control.sampler_version == 3
    if v3:
        _require(
            run["task"] == "sft" and stream.resolution_policy is not None
            and stream.choose is stream.repeat is None and not train.get("freeze_params")
            and type(train.get("steps")) is type(config.steps) is int and train["steps"] == config.steps
            and run.get("preload_quota") is None,
            "v3 requires an unfrozen image SFT run with explicit steps and no quotas",
        )
    if run["task"] == "sft":
        from titaninfra.config._grain_inputs import GrainInputs
        from titaninfra.data.grain_processors import Processor, tokenizer_assets

        path = train.get("tokenizer_path")
        _require(
            train["shuffle"] is False,
            "v3 image shuffle uses random.shuffle before packing and Grain uses a different source permutation"
            if v3 else "v5 SFT requires ordered single-rank messages",
        )
        _require(
            stream.data_type == "messages"
            and stream.family and stream.family == stream.tokenizer_name
            and control.world_size == train["local_batch_size"] == 1
            and (train["global_batch_size"] == 1 or stream.resolution_policy is None)
            and (v3 or config.steps is None) and config.weighted is True
            and not (config.causal_rows or config.varlen or train.get("grain_trim_alignment"))
            and isinstance(path, str) and path and len(config.processors) == len(config.asset_files) == 1,
            "SFT requires ordered single-rank messages, one row per microbatch, and the original tokenizer. "
            "Only text SFT supports multiple microbatches",
        )
        if stream.resolution_policy is None:
            processor = config.processors[0]
            _require(
                type(processor) is Processor and processor.messages is True
                and processor.family == stream.family and processor.path == path,
                "SFT requires the original tokenizer",
            )
            inputs = GrainInputs(stream.family)
        else:
            inputs = _image_inputs(run, cfg, config, stream, Path(path))
        files, tokenizer = tokenizer_assets(inputs, Path(path))
        _require(
            tuple(config.asset_files[0]) == files and tokenizer.chat_template,
            "SFT requires all tokenizer and template assets",
        )
        if inputs.vision:
            _require(
                config.pad_id == tokenizer.pad_token_id and config.label_vocab_size == tokenizer.unk_token_id + 1,
                "image SFT tokenizer vocabulary differs",
            )
        if stream.pack_strategy.value == "full_sample" and "attn_mask_type" in cfg["model"]:
            _require(
                cfg["model"]["attn_mask_type"] == "block_causal",
                "packed SFT requires document-isolated attention",
            )
    if v3:
        return
    receipt = run.get("preload_quota")
    _require(
        isinstance(receipt, dict)
        and set(receipt) == {"mode", "cursor_version_loaded", "steps", "digest", "padding_rows"}
        and receipt["mode"] == "finite_records"
        and (receipt["cursor_version_loaded"] is None or (
            type(receipt["cursor_version_loaded"]) is int and receipt["cursor_version_loaded"] == 5
        ))
        and type(receipt["steps"]) is int and receipt["steps"] > 0
        and type(receipt["padding_rows"]) is int and receipt["padding_rows"] >= 0
        and isinstance(receipt["digest"], str) and re.fullmatch("[0-9a-f]{64}", receipt["digest"]),
        "invalid v5 finite_records receipt or padded tail",
    )
    try:
        selected = quota_count(stream, stream.stream_id, control.admitted_records)
    except ValueError as exc:
        raise MigrationError(f"invalid v5 record quota: {exc}") from exc
    # Quotas count documents. Only no_pack has exactly one per physical
    # row. For full_sample check the bounds here and prove the actual
    # partition with the archived ordered spans and quota digest below.
    _require(type(train["global_batch_size"]) is int, "invalid v5 global batch geometry")
    rows = receipt["steps"] * train["global_batch_size"]
    if missing := receipt["padding_rows"]:
        # Only the unused suffix of the last global update can be empty.
        # The original local width, rank count and GAS are bound by _cursor.
        _require(
            run["task"] == "pretrain" and is_finite_text_quota(config.streams)
            and stream.pack_strategy.value == "no_pack"
            and receipt["steps"] > 1
            and missing < train["global_batch_size"] == config.global_batch_size
            and selected + missing == rows
            and config.steps is None and config.mode == "strict" and config.budget_policy == "cumulative"
            and config.saved_full_row_tail is not False
            and not (config.causal_rows or config.varlen or train.get("grain_trim_alignment")),
            "invalid v5 padded tail quota, geometry or budget",
        )
        rows -= missing
    per_row = 1 if stream.pack_strategy.value == "no_pack" else (train["seq_len"] + 1) // 2
    _require(
        rows <= selected <= rows * per_row,
        "v5 quota does not fill the archived global batch geometry",
    )
    # The original engine wrote resolved_config before deriving the LR horizon.
    steps = train.setdefault("steps", receipt["steps"])
    _require(
        type(steps) is int and steps == receipt["steps"] and config.steps in (None, steps),
        "v5 quota horizon differs from the recipe",
    )


def _source_recipe(
    control: PreloadControl, source: Path, config: GrainLoader.Config, *, loader: GrainLoader | None = None
) -> tuple[dict, dict, str, GrainLoader.Config]:
    _require(_sha(source / "run.json") == control.run_sha256, "original manifest pin")
    run, cfg = _manifest(source)
    train = cfg["train"]
    _require(("data_backend" in train) != ("data_loading" in train), "ambiguous or missing loader field")
    backend = train.pop("data_backend", None)
    mode = train.pop("data_loading", None)
    _require(
        (backend is None and mode == control.backend == "full_preload")
        or (mode is None and backend == control.backend and backend in ("in_memory", "torchtitan")),
        "ambiguous or changed historical loader",
    )
    # A positive eval_steps repeats short pools on both paths. With multiple
    # pools preload drew seeded choices, while Grain visits streams in order.
    _require(
        len(train.get("val_streams") or ()) <= 1,
        "cannot verify sample order and label counts for multiple validation streams",
    )
    try:
        _validate_grain_checkpoint(train.get("async_checkpoint", "disabled"), train.get("exclude_from_loading", []))
    except ValueError as exc:
        raise MigrationError(f"Archived checkpoint settings are incompatible with Grain: {exc}") from exc
    mixed = len(cfg["streams"]) > 1
    weighted = any(s.get("choose") is not None or s.get("repeat") is not None for s in cfg["streams"])
    finite = control.sampler_version == 5
    masked = control.sampler_version in (3, 5) and run["task"] == "sft"
    if finite or control.sampler_version == 3:
        _record_source(control, run, cfg, config)
    image = masked and config.streams[0].resolution_policy is not None
    tail = finite and bool(run["preload_quota"]["padding_rows"])
    packed = any(s.get("pack_strategy") != "no_pack" for s in cfg["streams"])
    single_shuffle = (
        len(cfg["streams"]) == 1 and train["shuffle"] is True and not packed and control.world_size == 1
    )
    row_replay = (mixed or single_shuffle) and control.sampler_version in (1, 2)
    loss_replay = mixed and control.sampler_version == 4 and run.get("mix_unit") == "loss_tokens"
    v1_rows = (row_replay or weighted) and control.sampler_version == 1
    if v1_rows:
        _read_v1_rows(control, run, cfg)
    local, global_rows = train["local_batch_size"], train["global_batch_size"]
    if mixed and packed:
        # Each stream was independently packed before any draws. The
        # source version determines the selector, never the target recipe.
        token_replay = control.sampler_version == 4 and not weighted and run.get("mix_unit") in (
            "input_tokens", "loss_tokens",
        )
        _require(
            (token_replay or row_replay and (v1_rows or run.get("mix_unit") == "row"))
            and control.world_size == 1 and local == 1
            and all(s.get("pack_strategy") == "full_sample" for s in cfg["streams"])
            and type(control.excluded_records) is type(control.admitted_records) is int
            and control.excluded_records == 0,
            "mixed packed replay requires v1, v2 or v4 single-rank full_sample sampling without exclusions",
        )
        # v1 already requires the exact known package and clean commit
        # in _read_v1_rows. For other versions read back the frozen tree.
        root = control.engine_root
        if not v1_rows or root is not None:
            _require(
                isinstance(root, Path) and not root.is_symlink()
                and (root / "titaninfra/data/token_dataloader.py").is_file()
                and control.engine_sha256 is not None and engine_sha256(root) == control.engine_sha256,
                f"mixed packed v{control.sampler_version} engine source unknown or changed",
            )
    # packed_trace forces placement order for unweighted text accumulations.
    # Masked SFT has exactly one rank and row per microbatch. Use its native
    # weighted cursor and still verify every span and tensor in _replay.
    placement_trace = control.trace_sha256 if packed and not masked else None
    if loader is None:
        # Mixed and shuffled v1/v2 draws need the historical RNG. For v4
        # keep the archived unit separate from recipe intent until _cursor confirms it.
        if placement_trace is not None:
            config = replace(config, packed_trace=placement_trace)
        if row_replay:
            config = replace(config, preload_v2=True, saved_mix_unit="row")
        elif loss_replay or mixed and packed:
            config = replace(config, saved_mix_unit=run["mix_unit"])
    _require(
        config.packed_trace == placement_trace,
        "packed replay does not match original source spans",
    )
    _require(
        type(control.world_size) is type(local) is type(global_rows) is int
        and control.world_size in (1, 2) and local > 0 and global_rows > 0
        and global_rows % (control.world_size * local) == 0,
        "invalid source geometry or incomplete update",
    )
    shuffle = train["shuffle"]
    # The old sampler shuffled each stream before slicing one global draw
    # into contiguous rank-local batches. _replay verifies the full sequence
    # in microbatch then rank order, including independent epoch rollovers.
    _require(
        type(shuffle) is bool and config.shuffle is shuffle
        and (not shuffle or not packed and (finite or row_replay and config.preload_v2 is True)),
        "changed shuffle or unsupported sampler for single-rank replay",
    )
    if control.world_size == 2 or local > 1 or packed or shuffle or loss_replay or finite or (weighted and not mixed):
        _require(
            control.backend == "full_preload"
            and (run["task"] == "pretrain" or masked) and train["optimizer"]["name"] == "AdamW"
            and not train.get("val_streams")
            and config.mode == "strict" and config.budget_policy == ("cumulative" if image or tail else "exact")
            and config.pp == config.tp == config.num_pp_microbatches == 1
            and not (config.prefix or config.calibration or config.validation or config.repeat)
            and config.weighted is masked and not (config.moe or config.num_mtp_layers)
            and not (train.get("mtp") or train.get("speculative"))
            and (control.sampler_version in (2, 3, 4, 5) or v1_rows and control.world_size == 1)
            and (control.world_size == 1 or cfg["model"].get("dp_shard", -1) == -1)
            and (not packed or local == 1),
            "unsupported single-rank batch, DP resize or packed layout",
        )
    if weighted and not finite:
        config = _weighted_replay(control, run, cfg, config, loader)
    elif not weighted:
        _require(run.get("preload_quota") is None, "quota receipt without a matching weighted source recipe")
    streams = cfg["streams"]
    unit = "row" if not mixed or row_replay else "input_tokens"
    if loss_replay:
        _require(
            config.mix_unit is None and config.saved_mix_unit == "loss_tokens",
            "historical loss_tokens requires cursor inheritance. Omit train.mix_unit",
        )
        unit = "loss_tokens"
    if mixed and packed and not row_replay:
        _require(
            config.saved_mix_unit == unit and config.mix_unit in (None, unit),
            "packed token selector differs from the verified v4 mix_unit",
        )
    _require(
        mixed or all(s.get("proportion") is None for s in streams),
        "preserve weighted choose, packed-pool repeat or token mix on its original sampler",
    )
    # Ordinary Grain seeds each row separately. A matching prefix does
    # not prove that its next random choice will follow the historical RNG.
    # preload_v2 identifies that RNG, not the original DCP encoding.
    _require(config.preload_v2 is row_replay, "historical row sampler requires a verified replay")
    if mixed:
        _require(
            control.backend == "full_preload"
            and control.sampler_version in (1, 2, 4)
            and all(
                type(w) in (float, int) and math.isfinite(w) and w > 0 for w in (s.get("proportion") for s in streams)
            )
            and config.seed == train["shuffle_seed"],
            "mixed streams require a pinned v1/v2 row sampler or v4 token plan",
        )
    _require(
        train.get("mix_unit") in (None, unit)
        and run.get("mix_unit", None if mixed and row_replay and not v1_rows else "row") == unit,
        "token mix or effective mix_unit differs",
    )
    model = cfg["model"]
    _require(
        model.get("dp_shard", -1) in (-1, 1)
        and all(model.get(field, 1) == 1 for field in ("dp_replicate", "tp", "pp", "cp", "ep")),
        "the archived model requires a different topology",
    )
    if row_replay:
        _require(
            type(control.sampler_version) is type(control.world_size) is int
            and type(control.excluded_records) is type(control.admitted_records) is int
            and control.excluded_records == 0
            and type(train["shuffle_seed"]) is int
            and type(config.seed) is int and config.seed == train["shuffle_seed"]
            and config.mix_unit in (None, "row")
            and config.saved_mix_unit == "row"
            and config.mode == train.get("grain_end_policy", "strict") == "strict"
            and config.budget_policy == train.get("grain_budget_policy", "exact") == "exact"
            and config.global_batch_size == train["global_batch_size"]
            and config.steps == train["steps"]
            and config.pp == config.tp == config.num_pp_microbatches == 1
            and not (config.prefix or config.calibration or config.validation or config.repeat)
            and not (config.weighted or config.moe or config.num_mtp_layers)
            and not (train.get("mtp") or train.get("speculative"))
            and all(s.resolution_policy is None for s in config.streams),
            "requires single-rank proportional or shuffled row sampling with exact unweighted text",
        )
    _require(
        len(streams) == len(config.streams) > 0
        and all(
            archived == _legacy_stream(s)
            and s.local
            and not s.remote
            and s.stream_id
            and s.data_type == ("messages" if masked else "text")
            and (image or s.resolution_policy is None)
            and s.pack_strategy.value in ("no_pack", "hard_truncate", "full_sample")
            for archived, s in zip(streams, config.streams, strict=True)
        ),
        "requires supported local text streams with explicit identities",
    )
    return run, cfg, unit, config


def _check_recipes(
    control: PreloadControl, source: Path, target: Path, loader: GrainLoader
) -> tuple[int, int, str, str | None, list[str] | None]:
    run, cfg, unit, _ = _source_recipe(control, source, loader.cfg, loader=loader)
    replay, other = _manifest(target)
    train = cfg["train"]
    _require(other["train"].pop("data_loading", None) == "streaming", "missing native Grain recipe")
    if loader.mm or loader.planner.full_row_tail:
        # The original preload recipe serialized the inactive Grain default.
        # Prove the same update boundaries over the entire horizon in _replay.
        _require(
            other["train"].get("grain_budget_policy") == "cumulative",
            "image budget changed" if loader.mm else "v5 padded tail budget changed",
        )
        train["grain_budget_policy"] = "cumulative"
    if loader.planner.full_row_tail:
        # Check both signed recipes before normalizing this one physical
        # difference. The archived local size remains authoritative for DCP.
        local = other["train"]["local_batch_size"]
        _require(
            type(local) is int and local == train["global_batch_size"],
            "v5 padded tail requires one full local Grain batch",
        )
        other["train"]["local_batch_size"] = train["local_batch_size"]
    mixed_rows = loader.cfg.preload_v2 and len(cfg["streams"]) > 1
    _require(replay.get("mix_unit", None if mixed_rows else "row") == unit, "replay mix_unit differs")
    if unit == "loss_tokens":
        # The archived recipe may have requested this explicitly. Current
        # recipes must omit it. Both effective units are checked independently.
        train.pop("mix_unit", None)
        _require(other["train"].pop("mix_unit", None) is None, "Grain must inherit the saved loss_tokens unit")
    for recipe in (train, other["train"]):
        recipe.pop("dump_folder", None)
        if control.sampler_version == 5:
            # Grain omits these defaults when the finite planner owns steps.
            recipe.setdefault("steps", run["preload_quota"]["steps"])
            recipe.setdefault("grain_budget_policy", "exact")
        # Full preload had no prefetcher. Its old serializer still wrote
        # null. A non-null alias is not evidence of an unchanged recipe.
        _require(recipe.pop("prefetch_factor", None) is None, "non-default prefetch_factor")
        if loader.cfg.preload_v2:
            # The verified v1 engine implies row. The v2 run records it.
            _require(recipe.pop("mix_unit", None) in (None, "row"), "conflicting row mix_unit")
    _require(
        digest(cfg) == digest(other)
        and run["task"] == replay["task"]
        and run.get("resolved_layer_lr_sha256") == replay.get("resolved_layer_lr_sha256"),
        "recipe changed beyond loader and output directory",
    )
    step, source_local, quota = _check_loader(control, run, cfg, unit, loader)
    _require(
        step == replay["last_durable_checkpoint"]
        and step <= replay["latest_effective_update"]
        and replay["run_id"] != run["run_id"],
        "durable step or replay identity",
    )
    return step, source_local, replay["run_id"], quota, train.get("freeze_params")


def _check_loader(
    control: PreloadControl, run: dict, cfg: dict, unit: str, loader: GrainLoader
) -> tuple[int, int, str | None]:
    train, streams = cfg["train"], cfg["streams"]
    step = run["last_durable_checkpoint"]
    horizon, rows = train["steps"], train["global_batch_size"]
    tail = control.sampler_version == 5 and bool(run["preload_quota"]["padding_rows"])
    _require(
        type(step) is int
        and type(horizon) is int
        and 0 < step < horizon
        and step <= run["latest_effective_update"],
        "durable step or replay identity",
    )
    _require(
        not loader.cfg.validation
        and loader.planner.shuffle is loader.cfg.shuffle is train["shuffle"]
        and loader.weighted is (run["task"] == "sft" and control.sampler_version in (3, 5))
        and loader.index == loader.drawn == 0
        and loader.info is None
        and loader.dp_size == loader.group.size == 1
        and loader.m == (rows if tail else train["local_batch_size"])
        and loader.size == train["seq_len"]
        and loader.cfg.global_batch_size == rows
        and loader.main_steps == horizon
        and loader.mix_unit == loader.planner.mix_unit == unit
        and loader.preload_v2 is loader.planner.preload_v2 is loader.cfg.preload_v2
        and loader.packed_trace == loader.cfg.packed_trace
        and loader.planner.full_row_tail is tail
        and loader.budget_policy == ("cumulative" if loader.mm or tail else "exact"),
        "requires a fresh single-rank row replay with matching geometry",
    )
    _check_sources(control, streams, loader, horizon * rows)
    return step, train["local_batch_size"], run["preload_quota"]["digest"] if control.sampler_version == 5 else None


def _check_sources(control: PreloadControl, streams: list[dict], loader: GrainLoader, rows: int) -> None:
    sources, assets = [], []
    finite = control.sampler_version == 5
    for stream, files in zip(streams, loader.cfg.asset_files, strict=True):
        sid = stream["stream_id"]
        source = loader.local[sid].source
        count = len(source)
        if finite:
            _require(
                loader.planner.auto and not loader.planner.exclusions[sid]
                and len(loader.planner.selection[sid]) == quota_count(loader.local[sid].config, sid, count)
                and not loader.planner.planned_drops[sid],
                "v5 requires unfiltered records and complete selection without dropped rows",
            )
        elif not loader.cfg.preload_v2 and stream["pack_strategy"] == "no_pack":
            _require(count >= rows, "source pool too small to rule out rollover")
        if loader.packed_trace is not None and len(streams) > 1:
            _require(count > 0, "empty packed stream")
        sha = _sha(Path(stream["local"]))
        if (
            finite or loader.cfg.preload_v2 or stream["pack_strategy"] != "no_pack"
            or loader.m > 1 or control.world_size > 1
        ):
            from titaninfra.data.grain_sources import IndexedSource

            _require(
                type(source) is IndexedSource
                and len(source.manifest["files"]) == 1
                and source.manifest["files"][0]["sha256"] == sha
                and files,
                "row replay requires an indexed local file and pinned processor assets per stream",
            )
        sources.append((sid, sha, count))
        assets.append((sid, digest([_sha(Path(p)) for p in files])))
    mixed = len(streams) > 1
    _require(
        control.excluded_records == 0
        and sum(count for _, _, count in sources) == control.admitted_records
        and (digest(sources) if mixed else sources[0][1]) == control.source_sha256
        and (digest(assets) if mixed else assets[0][1]) == control.assets_sha256,
        "source, admitted pool or processor asset pin",
    )
    if loader.cfg.shuffle:
        _require(
            tuple(loader.planner.streams) == tuple(loader.local) == tuple(s["stream_id"] for s in streams)
            and loader.planner.seed == loader.cfg.seed,
            "shuffled source order or seed changed",
        )
        if finite:
            # Native finite selection already checked admission for the entire first pass.
            return
        # A single rejected record changes positions in a shuffled pool,
        # even when the control ends before that record would be drawn.
        try:
            loader.planner.validate_preload_shuffle()
        except ValueError as exc:
            raise MigrationError(f"Cannot verify shuffled source admission: {exc}") from exc


def _v4_source_digest(loader: GrainLoader) -> str:
    """Recreate the v4 ordered source binding without reading or materializing the rows."""
    from titaninfra.data.grain_sources import IndexedSource

    streams = []
    for stream in loader.cfg.streams:
        src = loader.local[stream.stream_id].source
        # Plain IndexedSource stamps every raw row with the snapshot digest.
        # RecordV1 instead uses one digest per record.
        _require(type(src) is IndexedSource, "v4 requires a direct indexed text source")
        source = hashlib.sha256()
        for start in range(0, len(src), 1024):
            source.update(src.digest.encode() * min(1024, len(src) - start))
        streams.append((_legacy_stream(stream), len(src), source.hexdigest()))
    return digest(streams)


def _v5_identity(loader: GrainLoader):
    """Rebuild the recipe and admission prefix of preload-records-v1 using native Grain probes."""
    stream, = loader.cfg.streams
    recipe = digest((
        "preload-records-v1", loader.size, loader.cfg.global_batch_size, loader.cfg.shuffle, loader.cfg.seed,
        False, [stream.replay_options(mode="json")],
    ))
    identity = hashlib.sha256(bytes.fromhex(recipe))
    sid = stream.stream_id
    planner = loader.planner
    native = planner.streams[sid]
    count = len(native.source)
    selected = planner.selection[sid]

    def first_pass():
        # v5 hashed the entire admission pass before hashing selected rows.
        # With no exclusions, a partial quota is a prefix in native draw
        # order. Only the missing suffix needs offline, bounded probes.
        yield from islice(selected, count)
        for start in range(len(selected), count, planner.window):
            stop = min(start + planner.window, count)
            indices = [planner._index(native, 0, i) for i in range(start, stop)]
            yield from planner._read(native, 0, start, indices)

    packed = stream.pack_strategy.value == "full_sample"
    for ordinal, doc in zip(range(count), first_pass(), strict=True):
        if stream.data_type == "messages" and packed:
            supervised = 2 <= doc.length <= loader.size + 1 and not doc.first and 0 < doc.labels < doc.length
        elif stream.data_type == "messages":
            supervised = doc.length == loader.size + 1 and 0 < doc.labels - doc.first < loader.size
        elif packed:
            supervised = 2 <= doc.length <= loader.size + 1 and doc.labels == doc.length and doc.first == 1
        else:
            supervised = doc.length == loader.size + 1 and doc.labels - doc.first == loader.size
        _require(
            (doc.occurrence.stream_id, doc.occurrence.epoch, doc.occurrence.ordinal) == (sid, 0, ordinal)
            and doc.occurrence.snapshot == native.source.digest and doc.reason is None
            and (doc.patches > 0 if loader.mm else doc.patches == 0)
            and supervised,
            "v5 requires supervised whole documents and full-width no_pack records",
        )
        identity.update(bytes.fromhex(doc.digest))
    return identity


def _image_optimizer(keys, *, freeze_params=None) -> tuple[dict, str | None]:
    """Reconcile the complete untied parameter inventory with the original AdamW owners."""
    from titaninfra.models.kimi_k2_7.model import KimiK25Model
    from titaninfra.planning.ownership import resolve_ownership_metadata

    from .execution import preload_freeze_identity, preload_freeze_key, preload_optimizer_names

    params = {k for k in grain.model_keys(keys) if not k.endswith(".expert_bias_E")}
    vision = KimiK25Model.Config.frozen_vision_layout
    _require(
        freeze_params is None or freeze_params == list(vision.roots),
        "unsupported image freeze rules",
    )
    _require(
        all(isinstance(keys[k], dcp.TensorStorageMetadata) for k in params),
        "invalid image weight metadata or freeze inventory",
    )
    try:
        tower, projector = vision.partition(params)
        ownership = resolve_ownership_metadata(
            {k: tuple(keys[k].size) for k in params}, freeze_params=freeze_params
        )
        tag = preload_freeze_key(keys)
        names = preload_optimizer_names(keys)
        if freeze_params is not None:
            # Missing AdamW slots are not evidence of freezing. Rebuild the
            # original identity, including every frozen weight and shape.
            expected = preload_freeze_identity(
                ownership, patterns=vision.roots, optimizer="AdamW", saved_key=tag, saved_names=names
            )
        else:
            expected = None
    except ValueError as exc:
        raise MigrationError(f"Invalid image freeze or AdamW inventory: {exc}") from exc
    _require(
        tag == expected and set(ownership.frozen) == (tower | projector if freeze_params else set()),
        "image freeze identity or vision ownership changed",
    )
    active = set(ownership.trainable)
    group_prefix = "optimizer.param_groups."
    _require(
        names == active
        and {k[len(group_prefix):].rsplit(".", 1)[0] for k in keys if k.startswith(group_prefix)} == active
        and all(f"{group_prefix}{k}.initial_lr" in keys for k in active)
        and {k for k in keys if k.startswith("optimizer.state.")}
        == {f"optimizer.state.{k}.{leaf}" for k in active for leaf in ("step", "exp_avg", "exp_avg_sq")},
        "image SFT requires the complete unfrozen AdamW inventory",
    )
    _require(
        all(
            isinstance(meta := keys[f"optimizer.state.{k}.{leaf}"], dcp.TensorStorageMetadata)
            and meta.size == (() if leaf == "step" else keys[k].size)
            for k in active for leaf in ("step", "exp_avg", "exp_avg_sq")
        ),
        "invalid image unfrozen AdamW state layout",
    )
    return {
        **{f"param_groups.{k}.initial_lr": -1.0 for k in active},
        **{f"state.{k}.step": torch.empty(()) for k in active},
    }, tag


def _cursor(
    path: Path, control: PreloadControl, step: int, source_local: int, loader: GrainLoader, quota: str | None,
    *, freeze_params: list[str] | None = None,
) -> str | None:
    state = dict(
        dataloader=dict(token_loader_version=0, yielded=0, world_size=0),
        train_state=dict(step=0, ntokens_seen=0),
        lr_scheduler=dict(last_epoch=0),
    )
    recipes = ()
    tag = None
    if loader.mm:
        from titaninfra.data.multimodal.image_processor import KIMI_IMAGE_RECIPE

        recipes = ((0, KIMI_IMAGE_RECIPE),)
        state["optimizer"], tag = _image_optimizer(
            dcp.FileSystemReader(path).read_metadata().state_dict_metadata, freeze_params=freeze_params
        )
        if tag:
            state["train_state"][tag] = False
    dcp.load(state, checkpoint_id=path, no_dist=True)
    if tag:
        _require(state["train_state"].pop(tag) is True, "invalid image freeze marker payload")
    if loader.mm:
        _require(
            all(
                (torch.is_tensor(value) and value.ndim == 0 and float(value) == step)
                if key.endswith(".step")
                else (type(value) in (float, int) and math.isfinite(value) and value > 0)
                for key, value in state["optimizer"].items()
            ),
            "image SFT contains a frozen or inactive parameter",
        )
    data = state["dataloader"]
    version = data["token_loader_version"]
    size = loader.size
    _require(
        type(version) is int
        and type(control.sampler_version) is int
        and version == control.sampler_version
        and version in ((4,) if loader.mix_unit in ("input_tokens", "loss_tokens") else (1, 2, 3, 5))
        and (version == 5) == (quota is not None),
        "unsupported or changed sampler version",
    )
    yielded = data["yielded"]
    # Derive the original accumulation count from the pinned source
    # geometry, even when Grain now delivers the entire update at once.
    source_gas = loader.cfg.global_batch_size // (source_local * control.world_size)
    if version == 1:
        _require(type(yielded) is int, "invalid v1 count")
        expected = step * source_gas
    else:
        if version == 5:
            _require(
                isinstance(yielded, tuple) and len(yielded) == 7 and type(yielded[6]) is int
                and yielded[4:] == (recipes, quota, loader.main_steps)
                and (not recipes or type(yielded[4][0][0]) is int),
                "v5 cursor quota digest, image recipe or horizon differs",
            )
            yielded = yielded[:4]
        elif version == 3:
            _require(
                loader.mm and isinstance(yielded, tuple) and len(yielded) == 5
                and yielded[4] == recipes and type(yielded[4][0][0]) is int,
                "v3 image cursor or grid recipe differs",
            )
            yielded = yielded[:4]
        elif version == 4:
            _require(
                saved_preload_mix_unit(version, yielded) == loader.mix_unit
                and yielded[4] == ()
                and yielded[5][1] is False
                and type(yielded[5][2]) is int
                and yielded[5] == (loader.mix_unit, False, loader.cfg.seed, _v4_source_digest(loader)),
                "v4 token mixing plan, effective mix_unit, image recipe or source identity differs",
            )
            yielded = yielded[:4]
        _require(isinstance(yielded, tuple) and all(type(v) is int for v in yielded), f"invalid v{version} layout")
        expected = (step * source_gas, source_local, source_gas, size)
    _require(
        type(data["world_size"]) is int
        and data["world_size"] == control.world_size
        and yielded == expected
        and type(state["train_state"]["step"]) is type(state["train_state"]["ntokens_seen"]) is int
        and type(state["lr_scheduler"]["last_epoch"]) is int
        and state["train_state"] == {"step": step, "ntokens_seen": step * source_gas * source_local * size}
        and state["lr_scheduler"]["last_epoch"] == step,
        "cursor disagrees with committed training progress or scheduler",
    )
    return tag


def _compare_block(source: Path, target: Path, block: dict, source_dp: int) -> None:
    def read(path):
        fields = {
            k: torch.empty(meta.size, dtype=meta.properties.dtype, device="cpu")
            if isinstance(meta, dcp.TensorStorageMetadata)
            else None
            for k, meta in block.items()
        }
        dcp.load(fields, checkpoint_id=path, no_dist=True)
        return fields

    old, new = read(source), read(target)
    for key, x in old.items():
        y = new[key]
        if key == "train_state.ntokens_seen":
            # TorchTitan counts local slots. The source counter is also
            # checked against its committed step and local geometry.
            same = type(x) is type(y) is int and x * source_dp == y
        elif torch.is_tensor(x):
            same = torch.is_tensor(y) and tensor_id(x) == tensor_id(y)
        else:
            same = type(x) is type(y) and x == y
        _require(same, f"training state differs at {key}")


def _same_training_state(source: Path, target: Path, source_dp: int, *, freeze_tag: str | None = None) -> None:
    """Compare all saved leaves in bounded groups. A larger tensor gets its own group."""
    left, right = grain.extents(source), grain.extents(target)
    names = {"dataloader.token_loader_version", "dataloader.yielded", "dataloader.world_size"}
    _require({k for k in left if k.startswith(("dataloader.", "grain."))} == names, "source cursor layout")
    if freeze_tag:
        from .execution import preload_freeze_key

        # Only the exact identity verified in _cursor is represented in
        # Grain's snapshot. All weights, slots and schedule leaves still match.
        _require(preload_freeze_key(left) == freeze_tag, "image freeze identity changed before state comparison")
        names.add("train_state." + freeze_tag)
    keys = left.keys() - names
    _require(
        keys == right.keys() - {"dataloader.data_plan", "grain.snapshot"}
        and not any(k.startswith(("titaninfra_lora.", "inkling2_mtp.")) for k in keys),
        "training state inventory",
    )
    block, used = {}, 0
    for key in sorted(keys):
        a, b = left[key], right[key]
        _require(type(a) is type(b), f"storage type for {key}")
        size = 0
        if isinstance(a, dcp.TensorStorageMetadata):
            _require(a.size == b.size and a.properties.dtype == b.properties.dtype, f"layout for {key}")
            size = math.prod(a.size) * a.properties.dtype.itemsize
        if block and (used + size > 64 * 1024**2 or len(block) >= 1024):
            _compare_block(source, target, block, source_dp)
            block, used = {}, 0
        block[key] = a
        used += size
    if block:
        _compare_block(source, target, block, source_dp)


def _append_source_batches(
    trace: str, batch, rows: tuple[_TraceRow, ...], loader: GrainLoader, source_local: int
) -> str:
    """Compare contiguous v5 GAS/rank slices, including fully empty local batches."""
    width, pad_id = loader.size, loader.cfg.pad_id
    _require(
        loader.planner.full_row_tail and loader.m % source_local == 0
        and batch.input.numel() == loader.m * width,
        "invalid v5 padded tail replay geometry",
    )
    # Verify the unsliced Grain counters and every slot before deriving
    # local counters. Never create a placeholder tensor or a source span.
    _check_tail_batch(batch, width, len(rows) * width, pad_id)
    ids = batch.model_kwargs.get("loss_kwargs", {}).get("stream_ids")
    for start in range(0, loader.m, source_local):
        part = rows[start : start + source_local]
        sl = slice(start * width, (start + source_local) * width)
        labels, padding = batch.labels[sl], batch.padding_mask[sl]
        view = replace(
            batch, input=batch.input[sl], positions=batch.positions[sl], labels=labels, padding_mask=padding,
            loss_token_counts=labels.ne(-100).sum(), routing_token_counts=(~padding).sum().reshape(1),
            model_kwargs={"loss_kwargs": {"stream_ids": ids[sl]}} if ids is not None else batch.model_kwargs,
        )
        trace = append_batch(
            trace, rows=part, batch=view,
            tail_pad_id=pad_id if len(part) < source_local else None,
            tail_row_width=width if not part else None,
        )
    return trace


def _replay(
    loader: GrainLoader, step: int, source_local: int, expected: str, *, quota: str | None = None,
    path: Path | None = None, info: dict | None = None,
) -> None:
    from titaninfra.planning.inputs import place_grain_rows

    saved = {"dataloader": {"data_plan": b""}}
    if path is not None:
        dcp.load(saved, checkpoint_id=path, no_dist=True)
    gas = loader.cfg.global_batch_size // loader.m
    trace = ""
    draws = iter(loader)
    positions = dict.fromkeys(loader.local, 0)
    mixed = len(positions) > 1
    # A rollover needs a named stream even for one source. Keep the
    # existing single-pass control format for horizons inside that pool.
    finite = _v5_identity(loader) if quota is not None else None
    masked = loader.weighted
    named = mixed or finite is not None or masked
    if loader.cfg.preload_v2 and not mixed:
        (stream,) = loader.local.values()
        named = loader.main_steps * gas * loader.m > len(stream.source)
    packed = any(s.pack_strategy.value != "no_pack" for s in loader.cfg.streams)
    # A prefix cannot establish split suffixes, epoch permutations or
    # full supervision throughout a historical loss-based run.
    full = finite is not None or packed or loader.cfg.shuffle or loader.mix_unit == "loss_tokens"
    limit = loader.main_steps if full else step + 1
    missing = 0
    tail_stream = None
    if loader.planner.full_row_tail:
        _require(
            finite is not None and not (mixed or masked or packed) and gas == 1,
            "unsupported v5 padded tail layout",
        )
        (tail_stream,) = positions
        missing = limit * loader.m - len(loader.planner.selection[tail_stream])
        _require(0 < missing < loader.m, "invalid v5 padded tail row count")
    crosses_passes = False
    last = None
    indices = {sid: i for i, sid in enumerate(loader.cfg.stream_loss_ids)}
    with (nullcontext() if path is None else (path / "steps.jsonl").open()) as history:
        for number in range(limit):
            u = loader.prepare_step()
            dummy = missing if number + 1 == limit else 0
            _require(
                u is not None and u.step == number and u.gas == gas
                and len(loader.planner.refs) == gas * loader.m - dummy,
                "unexpected update boundary",
            )
            if masked:
                if packed and gas > 1:
                    # A logical row digest survives attention-cost sorting. The
                    # archived accumulation order must also match on every step.
                    grid = place_grain_rows(loader.pending, dp=1, local_batch_size=1)
                    _require(
                        grid == (tuple((i,) for i in range(gas)),),
                        "packed SFT microbatch order differs from the archived accumulation",
                    )
                _require(
                    u.global_input_tokens == gas * loader.size
                    and u.global_trajectories == sum(len(r.spans) for r in loader.planner.refs)
                    and u.global_loss_tokens == sum(r.row.loss_tokens for r in loader.planner.refs),
                    "invalid SFT update totals",
                )
            if tail_stream is not None:
                tokens = (loader.m - dummy) * loader.size
                _require(
                    u.global_input_tokens == u.global_loss_tokens == tokens and u.global_trajectories == 0
                    and u.rank_inputs == u.rank_losses == (tokens,)
                    and u.per_stream == {tail_stream: (tokens, tokens, 0)}
                    and u.physical_slots == loader.m * loader.size and u.in_row_padding == 0
                    and u.dummy_slots == dummy * loader.size,
                    "v5 padded tail changed update accounting",
                )
            if mixed and packed:
                # Neither a wrapped pool nor removal of the stream's
                # weight is a valid continuation of this packed control.
                _require(
                    loader.planner.work["weights"] == loader.planner.weights
                    and not any(loader.planner.work["audit"].values()),
                    "packed stream exhausted or filtered before the end of the control",
                )
            if loader.mix_unit == "loss_tokens":
                _require(
                    u.global_loss_tokens == u.global_input_tokens == gas * loader.m * loader.size
                    and all(r.row.loss_tokens == r.row.input_tokens == loader.size for r in loader.planner.refs),
                    "historical loss_tokens requires fully supervised, full-width rows",
                )
            if history is not None and number == step:
                assert info is not None
                _require(loader.state_dict() == saved["dataloader"], "committed Grain cursor")
                _require(digest([u.step, u.plan_digest, u.row_hashes, u.per_stream]) == info["next"], "next draw")
            elif history is not None and number < step:
                event = json.loads(next(history))
                _require(
                    event["plan_digest"] == u.plan_digest and event["realized_digest"] == u.realized_digest,
                    "Grain replay history",
                )
                if source_local != loader.m or (masked and gas > 1):
                    # Row hashes alone do not bind the physical microbatch partition.
                    _require(
                        type(event["gas"]) is int and event["gas"] == u.gas
                        and event["rank_inputs"] == list(u.rank_inputs) and event["rank_losses"] == list(u.rank_losses)
                        and event["physical_slots"] == u.physical_slots and event["dummy_slots"] == u.dummy_slots,
                        "v5 replay changed the single-rank batch layout",
                    )
            for slot in range(gas):
                batch = next(draws)
                rows = []
                refs = loader.planner.refs[slot * loader.m : (slot + 1) * loader.m]
                for row, ref in enumerate(refs):
                    sid = ref.row.stream_id
                    _require(sid in positions and (packed or len(ref.spans) == 1), "unexpected source spans")
                    if masked:
                        _require(
                            ref.row.trajectories == len(ref.spans)
                            and ref.row.input_tokens == loader.size
                            and 0 < ref.row.loss_tokens == int(batch.loss_token_counts.sum()) < loader.size
                            and (not loader.mm or (
                                ref.row.visual_patches > 0 and "pixel_values" in batch.model_kwargs
                            ))
                            and "loss_weights" in batch.model_kwargs.get("loss_kwargs", {}),
                            "invalid SFT supervision or incomplete row",
                        )
                    elif finite is not None:
                        _require(ref.row.input_tokens == ref.row.loss_tokens == loader.size, "partial v5 row")
                    if finite is not None:
                        # The admitted v5 layout has a single stream, always at physical index zero.
                        finite.update(bytes.fromhex(digest((0, ref.spans, ref.row.input_tokens, ref.row.loss_tokens))))
                    spans = []
                    offset = 0
                    for span in ref.spans:
                        occ = span.occurrence
                        _require(occ.stream_id == sid, "source identity")
                        if masked and finite is None:
                            # v3 has no admission transcript. Reconcile each
                            # whole document with the delivered, shifted row.
                            end = offset + span.stop
                            image_id = batch.model_kwargs["special_tokens"]["image_id"]
                            _require(
                                span.start == 0 and batch.input[offset:end - 1].eq(image_id).any()
                                and batch.labels[offset:end - 1].ne(-100).any(),
                                "v3 requires an image and supervision in every document",
                            )
                            offset = end
                        if span.start:
                            _require(
                                packed and last == (occ, span.start) and loader.local[sid].rule == "hard_truncate",
                                "split source continuation",
                            )
                        else:
                            epoch, ordinal = (
                                divmod(positions[sid], len(loader.local[sid].source))
                                if finite is not None or (loader.cfg.preload_v2 and not packed) else (0, positions[sid])
                            )
                            # For shuffled rows the independent trace below
                            # binds each physical index to its actual batch.
                            _require(occ.epoch == epoch and occ.ordinal == ordinal, "source order")
                            if loader.cfg.shuffle:
                                _require(0 <= occ.index < len(loader.local[sid].source), "shuffled source index")
                            else:
                                _require(occ.index == ordinal, "source order")
                            positions[sid] += 1
                        last = (occ, span.stop)
                        spans.append((occ.index, span.start, span.stop))
                    if indices:
                        ids = batch.model_kwargs["loss_kwargs"]["stream_ids"]
                        view = ids[row * loader.size : (row + 1) * loader.size]
                        _require(
                            ids.shape == batch.labels.shape and view.eq(indices[sid]).all(), "collated stream identity"
                        )
                    row_epoch = ref.spans[0].occurrence.epoch
                    if finite is not None and packed and ref.spans[-1].occurrence.epoch != row_epoch:
                        crosses_passes = True
                        row_epoch = tuple(s.occurrence.epoch for s in ref.spans)
                    rows.append((sid if named else None, row_epoch, tuple(spans)))
                if source_local != loader.m:
                    trace = _append_source_batches(trace, batch, tuple(rows), loader, source_local)
                else:
                    trace = append_batch(
                        trace, rows=tuple(rows), batch=batch, masked=masked,
                        tail_pad_id=loader.cfg.pad_id if dummy else None,
                    )
            if number + 1 < limit:
                loader.commit(number)
    reason = "v5 row crosses passes and requires per-span epochs. " if crosses_passes else ""
    if missing:
        reason = "v5 padded tail or pad ID differs. "
    _require(trace == expected, f"{reason}original source spans or model inputs through update {limit}")
    if finite is not None:
        (sid,) = positions
        _require(positions[sid] == len(loader.planner.selection[sid]), "incomplete v5 document coverage")
        _require(finite.hexdigest() == quota, "v5 finite plan differs from native admissions or ordered row spans")
    elif masked:
        # The v3 cursor has no quota digest. The ordered trace above binds
        # every index from zero. A matching prefix cannot prove a full pass.
        (sid,) = positions
        _require(positions[sid] == len(loader.local[sid].source), "v3 requires one complete image pass")


def prepare_replay(
    *, control: PreloadControl, source_attempt: Path, source_checkpoint: Path, cfg: GrainLoader.Config
) -> GrainLoader.Config:
    """Authorize an offline native replay, never a new training recipe or a cursor conversion.

    The v1 and v2 cursors carry no source, seed or RNG state. First verify the frozen
    manifest and FULL checkpoint, then compare disposable Grain draws to the
    original control. The resulting run still needs verify_migration before use.
    For v1/v2 weighted choose/repeat, pass the original streams and use the
    returned streams, mix unit and step count in the separate Grain run. A
    single stream retains its packing without a selection quota. Only a
    verified shuffled no_pack control can revisit it in those versions.
    For v3 Kimi image SFT preserve the explicit step count and verify
    one complete unshuffled source pass with full-width full_sample rows.
    For v4 loss_tokens, omit the recipe unit. Only the original effective
    manifest and matching FULL cursor authorize the saved Grain selector.
    For mixed packed v2/v4 supply the frozen engine directory and pin. Only
    full_sample rows in the original order without pool rollover qualify.
    For v5 keep the original quota and supply the whole trace. A partial
    last no_pack text update requires strict cumulative Grain with one
    local batch per step (local_batch_size=global_batch_size) and the original
    pad ID. Retain every old microbatch in GAS then DP-rank order.
    Sequential full_sample requires one row per local microbatch and whole
    documents. Bind every span's epoch on cross-pass rows. Even the unselected
    first-pass suffix is checked.
    """
    try:
        # A second loader would open its own unverified streams and caches.
        _require(cfg.prefix is None, "unsupported separate Grain calibration prefix")
        _require(
            cfg.preload_v2 is False and cfg.packed_trace is None
            and cfg.saved_target is None and cfg.saved_mix_unit is None,
            "expected a fresh unbound Grain loader configuration",
        )
        # A historical weighted replay opens sources inside _source_recipe.
        _check_replay_directories(control, source_attempt, source_checkpoint, cfg)
        run, recipe, unit, candidate = _source_recipe(control, source_attempt, replace(cfg))
        step = run["last_durable_checkpoint"]
        _require(
            source_checkpoint.name == f"step-{step}"
            and checkpoint_sha256(source_checkpoint) == control.checkpoint_sha256,
            "checkpoint path or original DCP pin",
        )
        keys = grain.extents(source_checkpoint)
        training = ("optimizer.", "train_state.", "lr_scheduler.", "dataloader.")
        _require(
            any(not name.startswith(training) and f"optimizer.param_groups.{name}.lr" in keys for name in keys)
            and any(name.startswith("optimizer.state.") for name in keys)
            and not any(name.startswith(("grain.", "titaninfra_lora.", "inkling2_mtp.")) for name in keys),
            "missing or unsupported preload FULL training state",
        )
        size = recipe["train"]["seq_len"]
        tail = control.sampler_version == 5 and run["preload_quota"]["padding_rows"]
        local = recipe["train"]["global_batch_size" if tail else "local_batch_size"]
        probe = candidate.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=candidate.processors[0]() if candidate.streams[0].resolution_policy is not None else None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size * local,
        )
        with closing(probe) as loader:
            step, source_local, quota = _check_loader(control, run, recipe, unit, loader)
            _cursor(
                source_checkpoint, control, step, source_local, loader, quota,
                freeze_params=recipe["train"].get("freeze_params"),
            )
            _replay(loader, step, source_local, control.trace_sha256, quota=quota)
        return candidate
    except MigrationError:
        raise
    except (dcp.CheckpointException, OSError, KeyError, TypeError, ValueError, AssertionError, StopIteration) as exc:
        raise MigrationError("Incomplete row replay evidence. Resume the original DCP on its pinned revision.") from exc


def verify_migration(
    *,
    control: PreloadControl,
    source_attempt: Path,
    source_checkpoint: Path,
    grain_attempt: Path,
    grain_checkpoint: Path,
    loader: GrainLoader,
) -> GrainMigration:
    """Verify a frozen control against a separately produced native step.

    Supply a fresh disposable CPU Grain loader for the replay. The verifier
    never commits its lookahead and resets this loader before returning.
    A matching receipt verifies inputs and the state at the handoff. Keep
    the independent next-update comparison for stochastic computation.
    """
    try:
        # Resetting the supplied probe can publish a new finite admission transcript.
        _check_replay_directories(control, source_attempt, source_checkpoint, loader.cfg)
        step, source_local, replay_id, quota, freeze_params = _check_recipes(
            control, source_attempt, grain_attempt, loader
        )
        _require(
            source_checkpoint.resolve() != grain_checkpoint.resolve()
            and source_checkpoint.name == grain_checkpoint.name == f"step-{step}"
            and checkpoint_sha256(source_checkpoint) == control.checkpoint_sha256,
            "checkpoint path or original DCP pin",
        )
        tag = _cursor(source_checkpoint, control, step, source_local, loader, quota, freeze_params=freeze_params)
        receipt = grain.verify(grain_checkpoint, full=True)
        data, info = grain.header(grain_checkpoint)
        if loader.mm:
            from titaninfra.models.kimi_k2_7.model import KimiK25Model

            vision = KimiK25Model.Config.frozen_vision_layout
            layout, groups = info["contract"]
            params = {name for name in info["model"] if not name.endswith(".expert_bias_E")}
            frozen = set().union(*vision.partition(params)) if tag else set()
            _require(
                not info.get("idle_encoders")
                and info.get("frozen", set()) == frozen
                and info["schedule"].get("frozen_vision") == (asdict(vision) if tag else None)
                and all(layout[name][0] == name for name in params)
                and groups.keys() == info["params"] == params - frozen
                and all(kind == "AdamW" for kind, _ in groups.values()),
                "Grain image replay changed the original trained parameters",
            )
        _require(
            info["run"] == replay_id
            and info["step"] == step
            and info["end"] == loader.main_steps
            and not info["calibration"]
            and info.get("world_size", info["dp"]) == info["dp"] == 1
            and saved_preload_v2(data, data["planner"]) is loader.cfg.preload_v2
            and data.get("packed_trace") == loader.packed_trace
            and data.get("mix_unit", "row") == data["planner"].get("mix_unit", "row") == loader.mix_unit
            and info["schedule"].get("mix_unit", "row") == loader.mix_unit,
            "Grain run, horizon, topology or sampler",
        )
        _same_training_state(source_checkpoint, grain_checkpoint, control.world_size, freeze_tag=tag)
        initial = loader.state_dict()
        try:
            _replay(loader, step, source_local, control.trace_sha256, quota=quota, path=grain_checkpoint, info=info)
        finally:
            loader.load_state_dict(initial)
        return GrainMigration(grain_checkpoint, receipt, step, info["next"], control)
    except MigrationError:
        raise
    except (dcp.CheckpointException, OSError, KeyError, TypeError, ValueError, AssertionError, StopIteration) as exc:
        raise MigrationError("Incomplete migration evidence. Resume the original DCP on its pinned revision.") from exc
