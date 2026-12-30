"""Transactional global row selection for indexed streams before rank placement."""

import logging
import math
import random
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from itertools import accumulate

from titaninfra.config.data import (
    grain_full_row_layout,
    is_finite_record_stream,
    is_finite_text_quota,
    is_proportional_mix,
    is_repeating_record_stream,
    resolve_mix_unit,
    saved_packed_trace,
    supports_cumulative_rows,
    validate_streams_mixing_mode,
)
from titaninfra.data.elastic_plan import END_EPOCH, Counts, Crossing, Cursor, FiniteTail, ShortWindow, StepScheduler
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_packing import Stream, digest, next_row
from titaninfra.data.grain_sources import MAX_WINDOW
from titaninfra.data.record_quota import (
    check_business_id,
    draw_stream,
    quota_count,
    repeat_passes,
    source_index,
    verify_disjoint,
)
from titaninfra.data.stream_mix import STREAM_ROLLOVER, select_stream
from titaninfra.data.stream_mix import saved_rollover as read_rollover
from titaninfra.planning.inputs import bind_target as bind_target
from titaninfra.planning.inputs import (
    complete_group_layout,
    cumulative_budget_matches,
    finite_group_progress,
    finite_prefix_limit,
    finite_steps,
    validate_record_update,
)
from titaninfra.planning.inputs import saved_group_layout as read_group_layout

logger = logging.getLogger(__name__)


def _add(ledger, rows):
    for r in rows:
        x, y, z = ledger[r.stream_id]
        ledger[r.stream_id] = Counts(x + r.input_tokens, y + r.loss_tokens, z + r.trajectories)


class ProbeLimit(ShortWindow):
    """Local lookahead consumed; retry plan() on the same instance."""


class Planner:
    """Build the global row sequence before assigning work to DP ranks.

    With proportion or no quota, steps fix the training horizon. With choose
    or repeat, first select a finite list of record occurrences per stream,
    then pack and interleave them to derive the number of optimizer updates.
    Ordered finite messages and fixed-step repeating no_pack streams reserve
    one slot per record and measure the actual post-shift lengths.
    """

    def __init__(
        self,
        streams: list[Stream],
        *,
        seq_len: int,
        target: int,
        steps=None,
        mode="strict",
        budget_policy="exact",
        calibration=0,
        seed=0,
        shuffle=True,
        window=16,
        reader=Stream.probe,
        lookahead=1024,
        snapshot=None,
        metadata_dir=None,
        shared_metadata_dir=None,
        causal_rows=False,
        mix_unit=None,
        saved_mix_unit=None,
        saved_rollover: str | None = None,
        saved_full_row_tail: bool | None = None,
        preload_v2: bool = False,
        packed_trace: str | None = None,
        group_layout: tuple[int, int, int] = (1, 1, 1),
        saved_group_layout: tuple[int, ...] | None = None,
    ):
        if mode not in ("strict", "drop_last", "infinite"):
            raise ValueError(f"unsupported Grain mode: {mode}")
        configs = [a.config for a in streams]
        if type(preload_v2) is not bool:
            raise ValueError("preload_v2 requires a boolean replay decision")
        self.preload_v2 = preload_v2
        if snapshot is not None:
            if "mode" in snapshot:
                raise ValueError(f"unexpected Grain planner mode: {snapshot['mode']}")
            rollover = read_rollover(snapshot)
            if saved_rollover is not None and rollover != saved_rollover:
                raise ValueError("Grain saved rollover disagrees with the cursor")
            saved_rollover = rollover
            tail = snapshot.get("full_row_tail", False)
            if type(tail) is not bool or (saved_full_row_tail is not None and tail is not saved_full_row_tail):
                raise ValueError("Grain full-row tail changed after checkpoint selection")
            saved_full_row_tail = tail
            if ("preload_v2" in snapshot) != preload_v2 or (preload_v2 and snapshot["preload_v2"] is not True):
                raise ValueError("Grain preload_v2 sampler disagrees with the saved cursor")
            saved = snapshot.get("mix_unit", "row")
            if saved is None or (saved_mix_unit is not None and saved != saved_mix_unit):
                raise ValueError("Grain saved mix_unit disagrees with the cursor. Start with a fresh cursor.")
            saved_mix_unit = saved
            layout = read_group_layout(snapshot)
            if saved_group_layout is not None and saved_group_layout != layout:
                raise ValueError("Grain saved group_layout disagrees with the cursor")
            saved_group_layout = layout
        mix_unit = resolve_mix_unit(configs, mix_unit, saved=saved_mix_unit)
        validate_streams_mixing_mode(configs)
        self.mix_unit = mix_unit
        self.exhaustions = ()
        self.streams = {a.sid: a for a in streams}
        self._restoring = None
        self._check_config()
        if not streams or len(self.streams) != len(streams):
            raise ValueError("empty or duplicate stream")
        # Older cursors admitted oversized plain text and failed only if the
        # packer reached it. Keep their draws, including unused quota tails.
        self.text_admission = "full_sample-v1" if any(a.full_sample_text for a in streams) else None
        if snapshot is not None:
            if "text_admission" not in snapshot:
                self.text_admission = None
            elif not self.text_admission or snapshot["text_admission"] != self.text_admission:
                raise ValueError("unsupported Grain text admission in saved cursor")
        if (
            any(
                type(x) is not int or x < 1
                for x in (seq_len, target, window, lookahead, steps if steps is not None else 1)
            )
            or type(calibration) is not int
        ):
            raise ValueError("invalid dimensions")
        if budget_policy not in ("exact", "cumulative"):
            raise ValueError("unknown budget_policy")
        self.auto = bool(streams[0].config.choose or streams[0].config.repeat)
        if packed_trace is not None:
            saved_packed_trace({"packed_trace": packed_trace})
            if not preload_v2 or saved_mix_unit != "row" or shuffle or not self.text_admission:
                raise ValueError("packed preload_v2 requires the original sequential full_sample row cursor")
        # Even a sole stream consumed one choices() draw per row. Its
        # independent epoch permutation must survive a native restart.
        single_shuffle = (
            preload_v2 and len(streams) == 1 and shuffle is True and saved_mix_unit == "row" and packed_trace is None
            and configs[0].proportion is None and streams[0].mix_weight == 1.0
        )
        if preload_v2 and (
            (len(streams) == 1 and not single_shuffle)
            or mix_unit != "row" or mode != "strict" or budget_policy != "exact"
            or self.auto or steps is None or calibration or type(shuffle) is not bool or target % seq_len
            or type(seed) is not int or causal_rows
            or any(
                a.config.data_type != "text" or a.config.resolution_policy is not None
                or a.rule != ("full_sample" if packed_trace is not None else "no_pack")
                or (not single_shuffle and not a.config.proportion) or not len(a.source)
                for a in streams
            )
        ):
            raise ValueError(
                "preload_v2 needs shuffled single-stream no_pack or multiple positive proportion streams, "
                "nonempty no_pack or verified full_sample text, "
                "row mixing and an exact whole-row horizon without calibration"
            )
        if preload_v2 and shuffle and sum(len(a.source) for a in streams) > MAX_WINDOW:
            raise ValueError(f"preload_v2 shuffle requires at most {MAX_WINDOW} source records in total")
        self.budget_policy = budget_policy
        self.record_batch_size: int | None = None
        finite_text = budget_policy == "cumulative" and is_finite_text_quota(configs)
        no_pack_text = finite_text and streams[0].rule == "no_pack"
        if budget_policy == "cumulative" and not no_pack_text and any(a.rule == "no_pack" for a in streams):
            ordered = is_finite_record_stream(configs[0]) and mode == "strict" and steps is None and shuffle is False
            repeating = (
                is_repeating_record_stream(configs[0]) and mode == "infinite" and steps is not None
                and type(shuffle) is bool and not causal_rows
            )
            if len(streams) != 1 or calibration or target % seq_len or not (ordered or repeating):
                raise ValueError(
                    "cumulative no_pack requires one stream, no calibration and target divisible by seq_len. "
                    "Use strict ordered messages with choose/repeat and automatic steps, or infinite "
                    "unweighted text or messages without media and with explicit steps."
                )
            self.record_batch_size = target // seq_len
        elif budget_policy == "cumulative" and (
            mode not in ("strict", "infinite")
            or calibration
            or target < seq_len
            or (steps is None) != self.auto
            or (self.auto and mode != "strict")
            or (no_pack_text and (target % seq_len or causal_rows or type(shuffle) is not bool))
            or not supports_cumulative_rows(configs, mode)
        ):
            raise ValueError(
                "invalid cumulative budget: check full_sample messages, infinite sentence_boundary or "
                "interleaved text, finite hard_truncate or full-width no_pack text, fixed-step mixed CPT, "
                "mode, target, steps, calibration and quotas"
            )
        self.lookahead = lookahead
        if not 1 <= window <= MAX_WINDOW or seq_len < 1 or calibration < 0:
            raise ValueError("invalid planning dimensions")
        self.seq_len, self.target, self.mode, self.calibration = seq_len, target, mode, calibration
        # An old infinite cursor still draws from a common global epoch.
        # New proportional schedules count absolute source ordinals instead.
        full_rows = grain_full_row_layout(configs, mode, budget_policy)
        eligible = mode == "infinite" and (is_proportional_mix(configs) or full_rows) and mix_unit != "loss_tokens"
        if saved_rollover not in (None, "legacy") and (saved_rollover != STREAM_ROLLOVER or not eligible):
            raise ValueError("saved Grain rollover conflicts with the requested schedule")
        self.independent_epochs = eligible and saved_rollover != "legacy"
        self.full_rows = self.independent_epochs and full_rows
        if self.full_rows and target % seq_len:
            raise ValueError("infinite exact hard_truncate requires a whole number of rows")
        # Native per-source passes and historical shuffled preload both
        # encode the pass and shuffled ordinal in one absolute position.
        self._absolute_positions = self.independent_epochs or (preload_v2 and packed_trace is None)
        self.seed, self.shuffle, self.window, self.reader = seed, shuffle, window, reader
        # For finite quotas _select sets record counts. These weights control
        # only row interleaving, so do not copy choose or repeat into them.
        self.weights = {
            a.sid: a.config.proportion if a.config.proportion is not None else a.mix_weight for a in streams
        }
        if any(not math.isfinite(w) or w < 0 for w in self.weights.values()) or not sum(self.weights.values()):
            raise ValueError("invalid weights")
        if preload_v2:
            # Reproduce TokenTextDataLoader's normalization before choices()
            # accumulates its weights. Sorted checkpoint keys do not set draw order.
            total = sum(self.weights.values())
            self._preload_streams = tuple(self.streams)
            self._preload_weights = tuple(accumulate(w / total for w in self.weights.values()))
            self._preload_orders: dict[str, tuple[int, list[int]]] = {}
        if self.auto and (mode == "infinite" or not all(self.weights.values())):
            raise ValueError("finite quotas require positive weights and finite mode")
        if not self.auto and (type(steps) is not int or steps < 1):
            raise ValueError("explicit steps required")
        self.exclusions = {a.sid: [] for a in streams}
        self.selection = {}
        self.cache = {}
        for a in streams:
            a.boundaries()
            if a.config.resolution_policy and a.rule != "full_sample" and self.record_batch_size is None:
                raise ValueError("media require full_sample")
        if self.auto and (metadata_dir is not None or shared_metadata_dir is not None):
            from titaninfra.data.grain_metadata import shared_selection, transcript

            if reader is not Stream.probe:
                raise ValueError("metadata requires native probes")
            if shared_metadata_dir is not None:
                self.selection = shared_selection(self, shared_metadata_dir, metadata_dir)
            else:
                with transcript(metadata_dir, streams, seq_len, seed, shuffle) as probe:
                    self.selection = {a.sid: self._select(a, probe) for a in streams}
        elif self.auto:
            self.selection = {a.sid: self._select(a) for a in streams}
        verify_disjoint((d.occurrence for d in docs) for docs in self.selection.values())
        self.main_steps = steps
        self._reset()
        self.selected = None
        self.final_summary = None
        self.planned_drops = {}
        self.quota_exhaustion = {}
        self._finite_budget = self.auto and budget_policy == "cumulative"
        self.finite_rows: int | None = None
        self.full_row_tail = False
        if self._finite_budget and self.record_batch_size is not None:
            # Selection already fixes the update boundaries. Measure shifted
            # counts in the existing trial below, without a second row pass.
            (docs,) = self.selection.values()
            self.finite_rows = len(docs)
            self.main_steps, tail = divmod(len(docs), self.record_batch_size)
            if tail:
                raise FiniteTail(
                    f"strict no_pack requires complete record batches: selected={len(docs)} "
                    f"record_batch_size={self.record_batch_size}"
                )
            self._record_prefix = [Counts(0, 0, 0)]
            self.longest_row = 0
        elif self._finite_budget:
            # Only hard_truncate had a legacy balanced schedule. For no_pack,
            # recompute the required tail even if the saved marker is missing.
            self._measure_budget(
                full_text=finite_text and (no_pack_text or saved_full_row_tail is not False),
                require_full_rows=no_pack_text,
            )
        if saved_full_row_tail is not None and self.full_row_tail is not saved_full_row_tail:
            raise ValueError("Grain full-row tail does not match the selected records")
        finite_packed = (
            self._finite_budget
            and self.record_batch_size is None
            and not self.full_row_tail
            and all(a.rule == "full_sample" for a in streams)
        )
        self.group_layout = complete_group_layout(
            group_layout,
            seq_len=seq_len,
            target=target,
            mode=mode,
            budget_policy=budget_policy,
            record_batch_size=self.record_batch_size,
            saved=saved_group_layout,
            finite_rows=self.finite_rows if finite_packed else None,
            steps=self.main_steps if finite_packed else None,
        )
        if finite_packed and saved_group_layout is None and not self.group_layout and math.prod(group_layout) > 1:
            logger.info(
                "Grain finite full_sample keeps row boundaries for %d rows, %d updates and groups of %d. "
                "Grouping needs multiple updates, a full group per earlier update and at least one final row.",
                self.finite_rows,
                self.main_steps,
                math.prod(group_layout),
            )
        if snapshot is not None:
            if self.group_layout and finite_packed:
                rows = snapshot.get("finite_rows")
                if type(rows) is not int or rows != self.finite_rows:
                    raise ValueError("Grain finite_rows changed after checkpoint selection")
            elif "finite_rows" in snapshot:
                raise ValueError("Grain finite_rows requires a finite group_layout")
        if self.auto:
            chains = {sid: digest(()) for sid in self.streams}
            while (step := self.plan()) is not None:
                for r in step.rows:
                    chains[r.stream_id] = digest((chains[r.stream_id], r.row_id, r.content_digest))
                self.ack(step)
                if self.record_batch_size is not None:
                    self._record_prefix.append(self.trained[step.rows[0].stream_id])
                    self.longest_row = max(self.longest_row, max(r.input_tokens for r in step.rows))
                if (
                    self._finite_budget
                    and snapshot is not None
                    and self.kernel.cursor.step == snapshot["cursor"]["step"]
                ):
                    if digest(self.anchor) != digest(snapshot["anchor"]):
                        raise ValueError("finite anchor drift")
            self.main_steps = self.kernel.cursor.step - calibration
            if self.main_steps <= 0:
                raise ValueError("no main updates after calibration")
            if steps is not None and steps != self.main_steps:
                raise ValueError(f"steps override conflicts with {self.main_steps}")
            if self.record_batch_size is not None:
                self._total = self._record_prefix[-1].input_tokens
            self.selected = self.trained.copy()
            # Capture whole-occurrence drops before resetting this existing
            # trial. A dropped split suffix is not a completed occurrence.
            self.planned_drops = {sid: row["dropped"] for sid, row in self.occurrences.items()}
            if self.tail:
                _add(self.selected, self.tail.rows)
            for a in streams:
                if a.config.data_type == "messages" and self.selected[a.sid].trajectories != len(self.selection[a.sid]):
                    raise ValueError("trajectory shortfall")
            dropped = {k: Counts(0, 0, 0) for k in self.streams}
            tail = self.tail.rows if self.tail else ()
            _add(dropped, tail)
            ledgers = dict(selected=self.selected, trained=self.trained, dropped=dropped, calibration=self.calibrated)
            self.final_summary = dict(
                totals={k: tuple(map(sum, zip(*v.values(), strict=True))) for k, v in ledgers.items()},
                streams={
                    sid: dict(
                        **{k: v[sid] for k, v in ledgers.items()},
                        selected_ids=digest(docs),
                        trained_rows=chains[sid],
                        dropped_rows=digest([(r.row_id, r.content_digest) for r in tail if r.stream_id == sid]),
                        exclusions=dict(Counter(d.reason for d in self.exclusions[sid])),
                        excluded_ids=digest(self.exclusions[sid]),
                    )
                    for sid, docs in self.selection.items()
                },
                rows=[
                    dict(
                        row_id=r.row_id,
                        stream_id=r.stream_id,
                        content_digest=r.content_digest,
                        input_tokens=r.input_tokens,
                        loss_tokens=r.loss_tokens,
                        trajectories=r.trajectories,
                    )
                    for r in tail
                ],
                tail=digest([(r.row_id, r.content_digest) for r in tail]),
            )
            self._reset()
        self.key = digest(
            (
                "grain-v2",
                [(a.identity, self.weights[a.sid]) for a in streams],
                seq_len,
                target,
                mode,
                seed,
                shuffle,
                calibration,
                self.main_steps,
                {k: digest(v) for k, v in self.selection.items()},
            )
        )
        if self.record_batch_size is not None:
            policy = "finite-records-v1" if self.auto else "repeating-records-v1"
            self.key = digest((policy, self.record_batch_size, self.key))
        elif self.full_row_tail:
            self.key = digest(("finite-full-rows-v1", self.key))
        elif self.group_layout and self._finite_budget:
            self.key = digest(("finite-group-cumulative-v1", self.group_layout, self.finite_rows, self.key))
        elif self.group_layout:
            self.key = digest(("group-cumulative-v1", self.group_layout, self.key))
        elif budget_policy == "cumulative":
            self.key = digest(("finite-cumulative-v1" if self.auto else "cumulative-v1", self.key))
        if causal_rows:
            self.key = digest(("causal-rows-v1", self.key))
        if mix_unit != "row":
            self.key = digest(("token-mix-v1", mix_unit, self.key))
        if self.independent_epochs:
            self.key = digest((STREAM_ROLLOVER, self.key))
        if self.text_admission:
            self.key = digest((self.text_admission, self.key))
        if preload_v2:
            self.key = digest(("preload-v2", self.key))
            if packed_trace is not None:
                self.key = digest((packed_trace, self.key))
        if snapshot is not None:
            self._restore(snapshot)

    def _reset(self):
        self.state = {"epoch": -1, "audit": {k: {} for k in self.streams}}
        if self.preload_v2:
            self._preload_rng = random.Random(self.seed)
            self.state["rng"] = self._preload_rng.getstate()
        self.row_history = ()
        if not self.auto and self.mix_unit == "row" and (len(self.streams) > 1 or self.preload_v2):
            self.row_history = ((0, dict.fromkeys(self.streams, 0)),)
        self.anchor = None
        self._terminal = False
        self.cache = {}
        self.completed = {k: 0 for k in self.streams}
        self.prefix = self.completed.copy()
        self.cover = {k: [0, 0] for k in self.streams}
        self.chains = {sid: digest(()) for sid in self.streams}
        self.trained = {k: Counts(0, 0, 0) for k in self.streams}
        self.calibrated = self.trained.copy()
        self.kernel = StepScheduler(
            self._rows, target=self.target, mode=self.mode
        )
        self.refs = ()
        self.pending = None

    def _index(self, a, epoch, i):
        if self.preload_v2 and self.shuffle:
            # The old pool shuffled raw rows before encoding, independently
            # of the stream choices RNG. Keep one permutation per stream.
            if not 0 <= i < len(a.source):
                raise ValueError("invalid source ordinal")
            cached = self._preload_orders.get(a.sid)
            if cached is None or cached[0] != epoch:
                order = list(range(len(a.source)))
                offset = self._preload_streams.index(a.sid)
                random.Random(self.seed + 10007 * epoch + 131 * offset).shuffle(order)
                cached = self._preload_orders[a.sid] = (epoch, order)
            return cached[1][i]
        return source_index(len(a.source), i, a.sid, self.seed, epoch, self.shuffle)

    def validate_preload_shuffle(self) -> None:
        """Prove one row per raw record, including the undrawn part of each bounded pool."""
        if not self.preload_v2 or not self.shuffle:
            raise ValueError("expected a historical preload_v2 shuffle")
        for stream in self.streams.values():
            self._admit(stream)

    def _read(self, a, epoch, start, indices, probe=None):
        req = tuple(Occurrence(a.source.digest, a.sid, epoch, i, x) for i, x in enumerate(indices, start))
        reader = probe or self.reader
        docs = tuple(a.probe(req, self.seq_len) if reader is Stream.probe else reader(a, req, self.seq_len))
        if self.reader is not Stream.probe and digest(docs) != digest(a.probe(req, self.seq_len)):
            raise ValueError("native probe metadata drift")
        if (
            len(set(req)) != len(req)
            or tuple(d.occurrence for d in docs) != req
            or any((d.reason is None) != (d.length > 0) or d.reason == "" for d in docs)
        ):
            raise ValueError("unresolved or unordered probe")
        if self.preload_v2:
            if a.rule == "full_sample":
                if any(
                    d.reason or not 2 <= d.length <= self.seq_len + 1 or d.labels != d.length or d.patches
                    for d in docs
                ):
                    raise ValueError("packed preload_v2 requires complete, unfiltered and fully supervised documents")
            elif any(
                d.reason or d.length != self.seq_len + 1 or d.labels - d.first != self.seq_len or d.patches
                for d in docs
            ):
                raise ValueError("preload_v2 requires unfiltered full-width supervised text rows")
        if self.record_batch_size is not None and not self.auto:
            return a.admit_no_pack_text(docs, self.seq_len)
        return a.admit_full_sample(docs, self.seq_len) if self.text_admission else docs

    def _admit(self, a, probe=None):
        admitted = []
        excluded = []
        seen = set()
        n = len(a.source)
        for start in range(0, n, self.window):
            indices = [self._index(a, 0, i) for i in range(start, min(start + self.window, n))]
            for d in self._read(a, 0, start, indices, probe):
                check_business_id(seen, a.sid, d.business_id)
                if d.reason:
                    excluded.append(d)
                else:
                    admitted.append(d)
        return excluded, admitted

    def _select(self, a, probe=None):
        excluded, admitted = self._admit(a, probe)
        self.exclusions[a.sid] = excluded
        for d in excluded:
            a.warn_overlength(d, self.seq_len)
        count = quota_count(a.config, a.sid, len(admitted))
        return self._expand(a, admitted, count, probe)

    def _expand(self, a, admitted, count, probe=None):
        if count <= len(admitted):
            return tuple(admitted[:count])
        passes = repeat_passes(admitted, count, self.seed, self.shuffle, lambda d: d.occurrence)
        if count > 2 * len(admitted) and self._reuse_messages(a):
            return self._repeat_messages(a, admitted, passes, probe)
        selected = admitted.copy()
        for epoch, order in passes:
            for start in range(0, len(order), self.window):
                batch = order[start : start + self.window]
                docs = self._read(a, epoch, start, [d.occurrence.index for d in batch], probe)
                if any(d.reason or d.business_id != old.business_id for d, old in zip(docs, batch, strict=True)):
                    raise ValueError("repeat admission drift")
                selected.extend(docs)
        return tuple(selected)

    def _reuse_messages(self, a):
        from titaninfra.data.grain_workers import RemoteStream

        c = a.config
        if not (
            self.reader is Stream.probe
            and type(a) in (Stream, RemoteStream)
            and c.family == "qwen2_5"
            and c.data_type == "messages"
            and a.rule == "full_sample"
            and c.resolution_policy is None
            and not c.validate_template_alignment
            and c.repeat <= 32
        ):
            return False
        from transformers import PreTrainedTokenizerFast

        return (
            type(a.tokenizer) is PreTrainedTokenizerFast
            and getattr(a.tokenizer.backend_tokenizer.model, "dropout", None) is None
        )

    def _repeat_messages(self, a, admitted, passes, probe):
        # Read contiguous first-pass ordinals again, so worker admission and snapshot checks still apply.
        groups = {d.occurrence.index: [d.occurrence] for d in admitted}
        order = []
        for epoch, docs in passes:
            for i, d in enumerate(docs):
                occ = d.occurrence._replace(epoch=epoch, ordinal=i)
                groups[occ.index].append(occ)
                order.append(occ)
        repeated = {}
        start = 0
        while start < len(admitted):
            end = start + 1
            while (
                end < min(start + self.window, len(admitted))
                and admitted[end].occurrence.ordinal == admitted[end - 1].occurrence.ordinal + 1
            ):
                end += 1
            batch = admitted[start:end]
            req = tuple(d.occurrence for d in batch)
            repeats = tuple(groups[x.index] for x in req)
            docs = (
                probe(a, req, self.seq_len, repeats=repeats) if probe else a.probe(req, self.seq_len, repeats=repeats)
            )
            for x, d in zip((o for group in repeats for o in group), docs, strict=True):
                if d.occurrence != x or d.reason:
                    raise ValueError("repeat admission drift")
                repeated[x] = d
            if any(repeated.pop(d.occurrence) != d for d in batch):
                raise ValueError("repeat source drift")
            start = end
        return (*admitted, *(repeated[o] for o in order))

    @property
    def audit(self):
        return deepcopy(self.state["audit"])

    def _get(self, a, epoch, i):
        if self.auto:
            docs = self.selection[a.sid]
            return (docs[i], i) if i < len(docs) else None
        # Reject runs are coalesced between consecutive admitted records. Replaying
        # a speculative prefix costs no reads, even across a sentence rollback.
        cache = self.cache.setdefault((a.sid, epoch), {})
        if i >= len(a.source):
            return None
        if i not in cache:
            cache[i] = [i, Counter(), None]
        entry = cache[i]
        while entry[2] is None and entry[0] < len(a.source):
            if not self.budget:
                error = ProbeLimit(f"probe budget exhausted {a.sid} epoch={epoch} ordinal={entry[0]}")
                error.owner = self
                raise error
            start = entry[0]
            end = min(start + self.window, start + self.budget, len(a.source))
            docs = self._read(a, epoch, start, [self._index(a, epoch, j) for j in range(start, end)])
            self.budget -= len(docs)
            current = entry
            for d in docs:
                current[0] += 1
                if d.reason:
                    a.warn_overlength(d, self.seq_len)
                    current[1][d.reason] += 1
                else:
                    current[2] = d
                    current = cache.setdefault(current[0], [current[0], Counter(), None])
        return (entry[2], entry[0] - 1) if entry[2] else None

    def _next_pass(self, a, absolute, row_start):
        n = len(a.source)
        if not n:
            raise ValueError(f"empty stream {a.sid} exclusions={{}}")
        epoch, ordinal = divmod(absolute, n)
        # Preserve the last partial packed row of each stream pass. Only
        # hard-truncated text may need to finish its row in the next pass.
        finish_row = self.independent_epochs and absolute != row_start and a.rule != "hard_truncate"
        if finish_row and not ordinal:
            return None
        found = self._get(a, epoch, ordinal)
        if found is None and finish_row:
            return None
        if found is None and ordinal:
            epoch += 1
            found = self._get(a, epoch, 0)
        if found is None:
            exclusions = dict(self.cache[a.sid, epoch][0][1])
            raise ValueError(f"no admissible rows for {a.sid} epoch={epoch} exclusions={exclusions}")
        doc, index = found
        return doc, epoch * n + index

    def _account(self, sid, epoch, start, stop):
        cache = self.cache[sid, epoch]
        counts = Counter(self.work["audit"][sid])
        while start < stop:
            end, reasons, doc = cache[start]
            counts.update(reasons)
            if end <= start:
                raise ValueError("incomplete probe carry")
            if end > stop:
                if doc is None or end != stop + 1:
                    raise ValueError("invalid continuation")
                cache.setdefault(stop, [end, Counter(), doc])
            start = end
        self.work["audit"][sid] = dict(counts)

    def _rows(self, epoch, offset):
        st = self.work
        if st["epoch"] != epoch:
            st.update(epoch=epoch, draw=0, weights=self.weights.copy(), positions={k: [0, 0] for k in self.streams})
            if self.mix_unit != "row":
                st["consumed"] = dict.fromkeys(self.streams, 0)
        while sum(st["weights"].values()):
            if self.preload_v2:
                sid = self._preload_rng.choices(self._preload_streams, cum_weights=self._preload_weights)[0]
            elif self.mix_unit == "row":
                sid = draw_stream(
                    list(self.streams), [st["weights"][k] for k in self.streams], self.seed, epoch, st["draw"]
                )
            else:
                # Checkpoint JSON may sort mapping keys. Only the bound stream
                # order defines a tie, even after a restart on a different DP mesh.
                weights = [st["weights"][k] for k in self.streams]
                costs = [st["consumed"][k] for k in self.streams]
                index = select_stream(weights, costs)
                sid = tuple(self.streams)[index]
            st["draw"] += 1
            a = self.streams[sid]
            before = st["positions"][sid][0]
            ref = next_row(
                a,
                self.seq_len,
                self.kernel.cursor.last_row_id + 1 + len(self.batch),
                st["positions"][sid],
                lambda i, a=a, first=before: (
                    self._next_pass(a, i, first) if self._absolute_positions else self._get(a, epoch, i)
                ),
            )
            if self._absolute_positions:
                stop = st["positions"][sid][0]
                while before < stop:
                    turn, start = divmod(before, len(a.source))
                    end = min(len(a.source), start + stop - before)
                    self._account(sid, turn, start, end)
                    before += end - start
            elif not self.auto and before < len(a.source):
                self._account(sid, epoch, before, st["positions"][sid][0] if ref else len(a.source))
            if ref is None:
                if self.preload_v2:
                    if a.rule == "full_sample":
                        raise ValueError(f"preload_v2 packed stream exhausted before the verified horizon: {sid}")
                    raise ValueError("preload_v2 requires one complete row per draw")
                if not self.auto and st["positions"][sid] == [0, 0]:
                    raise ValueError(f"no admissible rows for {sid} epoch={epoch} exclusions={st['audit'][sid]}")
                if self.mix_unit != "row":
                    total = sum(c for c, w in zip(costs, weights, strict=True) if w)
                    self._exhaustions.append(dict(
                        stream_id=sid, epoch=epoch, draw=st["draw"], mix_unit=self.mix_unit,
                        deficit=weights[index] * total / math.fsum(weights) - costs[index],
                    ))
                st["weights"][sid] = 0
                continue
            if self.preload_v2 and not ref.row.loss_tokens == ref.row.input_tokens == self.seq_len:
                raise ValueError("preload_v2 requires one complete supervised row per draw")
            if self.mix_unit != "row":
                cost = getattr(ref.row, self.mix_unit)
                if not cost:
                    raise ValueError(f"zero {self.mix_unit} for stream {sid} epoch={epoch} row={ref.row.row_id}")
                st["consumed"][sid] += cost
            self.batch.append(ref)
            yield ref.row
        if not self.auto and self.mode != "infinite":
            rules = {k: a.rule for k, a in self.streams.items()}
            reached = sum(r.row.input_tokens for r in self.batch)
            exhausted = f" exhausted={self._exhaustions}" if self.mix_unit != "row" else ""
            raise ValueError(
                f"horizon shortfall target={self.target} reachable={reached} {rules=} "
                f"occurrences={[r.spans for r in self.batch]} "
                f"remaining={self.main_steps + self.calibration - self.kernel.cursor.step}{exhausted}"
            )
        yield END_EPOCH

    @property
    def tail(self):
        return self.kernel.tail

    def _check_config(self):
        for stream in self.streams.values():
            stream.check_config()

    def plan(self):
        """Freeze the logical update and ordered refs until ack, before rank placement."""
        self._check_config()
        self.budget = self.lookahead
        if self._restoring is not None:
            self._resume_restore()
        return self._plan()

    def _measure_budget(self, *, full_text: bool, require_full_rows: bool):
        # The selection already holds every probe. Keep only the current row while measuring.
        self.work = deepcopy(self.state)
        self.batch = []
        total = longest = rows = 0
        for row in self._rows(0, 0):
            if row is END_EPOCH:
                break
            full_text = full_text and row.input_tokens == self.seq_len
            if require_full_rows and (not full_text or row.loss_tokens != self.seq_len or row.trajectories):
                raise ValueError("finite cumulative no_pack text requires full-width, fully supervised rows")
            total += row.input_tokens
            rows += 1
            longest = max(longest, row.input_tokens)
            self.batch.clear()
        if not longest:
            raise ValueError("empty finite selection")
        # Full-width text has no packing ambiguity. Keep complete updates intact
        # and commit the remaining rows once, without borrowing future records.
        self.full_row_tail = bool(
            full_text and not self.target % self.seq_len and total > self.target and total % self.target
        )
        self.main_steps = finite_steps(total, longest, self.target, full_row_tail=self.full_row_tail)
        self.longest_row = longest
        self.finite_rows = rows
        self._total = total

    def _cumulative(self):
        g = self.kernel.cursor.step + 1
        if self._finite_budget and g > self.main_steps:
            return self.kernel.plan()
        if self.record_batch_size is not None:
            return self.kernel._plan(self.record_batch_size, count_rows=True)
        committed = sum(x.input_tokens for x in self.trained.values())
        if self.full_row_tail:
            return self.kernel._plan(min(self.target, self._total - committed))
        numerator, denominator = (self._total, self.main_steps) if self._finite_budget else (self.target, 1)
        needed = g * numerator - committed * denominator
        if self.group_layout:
            group_rows = math.prod(self.group_layout)
            cap = None
            if self.finite_rows is not None:
                committed_rows = self.kernel.cursor.offset
                if g == self.main_steps:
                    return self.kernel._plan(self.finite_rows - committed_rows, count_rows=True)
                # Reserve at least one full group per later nonterminal
                # update and one real row for the last update.
                cap = finite_prefix_limit(self.finite_rows, self.main_steps, g, group_rows) - committed_rows
            try:
                return self.kernel._plan(needed, group_rows=group_rows, denominator=denominator, max_rows=cap)
            except Crossing:
                # The deciding row belongs to the unselected group. Roll back
                # stream weights, audits and any speculative epoch transitions.
                selected = (len(self.batch) - 1) // group_rows * group_rows
            self._begin_draw()
            return self.kernel._plan(selected, count_rows=True)
        # An exact hit on the nearest integer is optimal; otherwise compare the two neighbors without rounding.
        try:
            return self.kernel._plan((2 * needed + denominator - 1) // (2 * denominator))
        except Crossing:
            upper = sum(ref.row.input_tokens for ref in self.batch)
            lower = upper - self.batch[-1].row.input_tokens
            chosen = lower if 2 * needed <= (lower + upper) * denominator else upper
        # Replay only the selected prefix from cached probes, including any epoch transitions.
        self._begin_draw()
        return self.kernel._plan(chosen)

    def _begin_draw(self):
        self.work = deepcopy(self.state)
        self.batch = []
        if self.preload_v2:
            # Retry only this uncommitted step on a probe miss. A restart
            # uses the same boundary when replaying the native anchor.
            self._preload_rng.setstate(self.state["rng"])
        if self.mix_unit != "row":
            self._exhaustions = []

    def _plan(self):
        if self._terminal:
            return None
        if self.pending is not None:
            return self.pending
        if not self.auto and self.kernel.cursor.step == self.main_steps + self.calibration:
            return None
        self._begin_draw()
        try:
            step = self._cumulative() if self.budget_policy == "cumulative" else self.kernel.plan()
        except Crossing as exc:
            a = self.streams[self.batch[-1].row.stream_id]
            remaining = {k: len(v) - self.state.get("positions", {}).get(k, [0])[0] for k, v in self.selection.items()}
            raise Crossing(
                f"{exc} rule={a.rule} occurrences={[s.occurrence for r in self.batch for s in r.spans]}"
                f" remaining={remaining}"
            ) from exc
        if step is None and not self.auto:
            raise ValueError("explicit horizon shortfall")
        if self.auto:
            self._verify(step)
        self._terminal = step is None
        self.pending = step
        self.refs = tuple(self.batch)
        return step

    def _verify(self, step):
        if self.record_batch_size is not None and step:
            validate_record_update(step, record_batch_size=self.record_batch_size)
        cover = deepcopy(self.cover)
        for ref in self.batch:
            sid = ref.row.stream_id
            inputs = -1
            labels = 0
            for span in ref.spans:
                i, start = cover[sid]
                d = self.selection[sid][i]
                if (span.occurrence, span.digest, span.start) != (
                    d.occurrence,
                    d.digest,
                    start,
                ) or not start < span.stop <= d.length:
                    raise ValueError("selection span drift")
                labels += (d.labels if span.stop - span.start == d.length else span.stop - span.start) - (
                    d.first if inputs == -1 else 0
                )
                inputs += span.stop - span.start
                cover[sid] = [i + 1, 0] if span.stop == d.length else [i, span.stop]
            trajectories = len(ref.spans) if self.streams[sid].config.data_type == "messages" else 0
            if (inputs, labels, trajectories) != (ref.row.input_tokens, ref.row.loss_tokens, ref.row.trajectories):
                raise ValueError("row reconciliation drift")
        if not step:
            if any(cover[k] != [len(v), 0] for k, v in self.selection.items()):
                raise ValueError("missing selected suffix")
            ledger = self.trained.copy()
            _add(ledger, [r.row for r in self.batch])
            if self.selected is not None and ledger != self.selected:
                raise ValueError("reconciliation drift")
        self.next_cover = cover

    def ack(self, step):
        self._check_config()
        if self._restoring is not None:
            raise ValueError("restore incomplete")
        self._ack(step)

    def _ack(self, step):
        previous = self._point()
        self.kernel.ack(step)
        if self.preload_v2:
            self.work["rng"] = self._preload_rng.getstate()
        self.anchor = dict(previous=previous, step_digest=step.digest, binding=digest((previous, step.digest)))
        rows = self.row_history[-1][1].copy() if self.row_history else None
        for ref in self.batch:
            sid = ref.row.stream_id
            self.completed[sid] += sum(span.start == 0 for span in ref.spans)
            if rows is not None:
                rows[sid] += 1
            if self.auto and self.final_summary is None and sid not in self.quota_exhaustion:
                if self.next_cover[sid][0] >= len(self.streams[sid].source) - len(self.exclusions[sid]):
                    self.quota_exhaustion[sid] = step.step + 1
        if rows is not None:
            # The consumer can lag by an active step and a queued step.
            # Keep this process-local history out of the checkpoint.
            self.row_history = (*self.row_history[-2:], (step.step + 1, rows))
        if step.step < self.calibration:
            self.prefix = {k: v - int(bool(self.work["positions"][k][1])) for k, v in self.completed.items()}
        self.state = self.work
        if self.mix_unit != "row":
            self.exhaustions = tuple(self._exhaustions)
            if self._restoring is None:
                for event in self.exhaustions:
                    logger.warning("Grain stream exhausted: %s", event)
        if self.auto:
            self.cover = self.next_cover
        for sid, epoch in list(self.cache):
            floor = self.state["positions"][sid][0]
            current = self.state["epoch"]
            if self._absolute_positions:
                current, floor = divmod(floor, len(self.streams[sid].source))
            if self.budget_policy == "cumulative" and epoch > current:
                continue
            if epoch != current:
                del self.cache[sid, epoch]
            else:
                self.cache[sid, epoch] = {k: v for k, v in self.cache[sid, epoch].items() if k >= floor}
        for r in step.rows:
            self.chains[r.stream_id] = digest((self.chains[r.stream_id], r.row_id, r.content_digest))
        _add(self.trained, step.rows)
        if step.step < self.calibration:
            _add(self.calibrated, step.rows)
        self.pending = None
        self.refs = ()

    def _point(self):
        return dict(
            started=self.completed.copy(),
            prefix=self.prefix.copy(),
            cursor=asdict(self.kernel.cursor),
            state=deepcopy(self.state),
            trained=self.trained.copy(),
            chains=self.chains.copy(),
            calibrated=self.calibrated.copy(),
        )

    def snapshot(self):
        self._check_config()
        if self._restoring is not None:
            raise ValueError("restore incomplete")
        return self._snapshot()

    def _snapshot(self):
        data = dict(key=self.key, target=self.target, anchor=deepcopy(self.anchor), **self._point())
        if self.preload_v2:
            data["preload_v2"] = True
        if self.mix_unit != "row":
            data["mix_unit"] = self.mix_unit
        if self.independent_epochs:
            data["rollover"] = STREAM_ROLLOVER
        if self.text_admission:
            data["text_admission"] = self.text_admission
        if self.full_row_tail:
            data["full_row_tail"] = True
        if self.group_layout:
            data["group_layout"] = list(self.group_layout)
            if self._finite_budget:
                data["finite_rows"] = self.finite_rows
        return dict(data, checksum=digest(data))

    def _check_repeating_records(self, data, cursor):
        """Check the saved anchor without scanning or tokenizing previous epochs."""
        ((sid, stream),) = self.streams.items()
        st = data["state"]
        raw, partial = st["positions"][sid]
        excluded = sum(st["audit"][sid].values())
        size = len(stream.source)
        rows = cursor.step * self.record_batch_size
        inputs, labels, trajectories = data["trained"][sid]
        messages = stream.config.data_type == "messages"
        # Offset is local to the current pass. Started, filtered counts and
        # row IDs are cumulative, including when a batch crosses an epoch.
        if (
            partial or type(data["started"][sid]) is not int
            or not data["started"][sid] == cursor.last_row_id + 1 == rows
            or data["prefix"] != {sid: 0}
            or not cursor.offset <= raw <= size
            or not cursor.epoch <= rows - cursor.offset <= cursor.epoch * size
            or cursor.epoch * size + raw != rows + excluded
            or not rows <= labels <= inputs <= rows * self.seq_len
            or trajectories != (rows if messages else 0)
            or (not messages and labels != inputs)
        ):
            raise ValueError("repeating no_pack record count drift")

    def _load_point(self, data):
        c = Cursor(**data["cursor"])
        st = data["state"]
        if not c.step:
            if digest(data) != digest(self._point()):
                raise ValueError("initial cursor drift")
            return
        keys = {"positions", "epoch", "draw", "weights", "audit"}
        if self.preload_v2:
            keys.add("rng")
        if self.mix_unit != "row":
            keys.add("consumed")
        if (
            st.keys() != keys
            or st["epoch"] != c.epoch
            or type(st["epoch"]) is not int
        ):
            raise ValueError("epoch drift")
        if any(st[k].keys() != self.streams.keys() for k in ("positions", "weights", "audit")):
            raise ValueError("stream drift")
        if self.preload_v2:
            if (
                c.epoch or c.offset != c.last_row_id + 1 or c.offset * self.seq_len != c.step * self.target
                or st["weights"] != self.weights or any(st["audit"].values())
            ):
                raise ValueError("preload_v2 row cursor drift")
            try:
                version, state, gaussian = st["rng"]
                if version != random.Random.VERSION or gaussian is not None:
                    raise ValueError("incompatible random state")
                self._preload_rng.setstate((version, tuple(state), gaussian))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("preload_v2 RNG state drift") from error
            st["rng"] = self._preload_rng.getstate()
        exhausted = 0
        for sid, a in self.streams.items():
            i, start = st["positions"][sid]
            w = st["weights"][sid]
            if type(w) not in (int, float) or w not in (0, self.weights[sid]):
                raise ValueError("weight drift")
            exhausted += int(not w and self.weights[sid] > 0)
            n = len(self.selection[sid]) if self.auto else len(a.source)
            if (
                type(i) is not int
                or type(start) is not int
                or i < 0
                or (not self._absolute_positions and i > n)
                or start < 0
                or (start and not self._absolute_positions and i == n)
                or (start and a.rule in ("full_sample", "no_pack") and not a.continuous_interleaved)
            ):
                raise ValueError("position drift")
            if any(type(x) is not int or x <= 0 for x in st["audit"][sid].values()):
                raise ValueError("audit drift")
            if self.preload_v2:
                inputs, labels, trajectories = data["trained"][sid]
                if (
                    type(data["started"][sid]) is not int or data["started"][sid] != i
                    or data["prefix"][sid] != 0 or type(inputs) is not int
                    or inputs % self.seq_len or labels != inputs or trajectories
                ):
                    raise ValueError("preload_v2 stream position drift")
                rows = inputs // self.seq_len
                # Each document contributes at least two unshifted tokens.
                max_docs = (self.seq_len + 1) // 2 if a.rule == "full_sample" else 1
                if not rows <= i <= rows * max_docs:
                    raise ValueError("preload_v2 stream position drift")
            if not self.auto and self.weights[sid] > 0 and w == 0 and (i, start) == (0, 0):
                raise ValueError(f"no admissible rows for {sid} epoch={c.epoch} exclusions={st['audit'][sid]}")
            if self.independent_epochs and (w != self.weights[sid] or (not w and (i or start))):
                raise ValueError("Grain rollover weight drift")
            if self.full_rows:
                started = data["started"][sid]
                inputs, labels, trajectories = data["trained"][sid]
                if (
                    inputs != labels
                    or trajectories
                    or inputs % self.seq_len
                    or bool(inputs) != bool(started)
                    or started + max(0, start - 1) > inputs + inputs // self.seq_len
                ):
                    raise ValueError("Grain full-row position drift")
        if self.full_rows and c.offset * self.seq_len != c.step * self.target:
            raise ValueError("Grain full-row cursor drift")
        if type(st["draw"]) is not int or st["draw"] != c.offset + exhausted or not any(st["weights"].values()):
            raise ValueError("draw drift")
        for name, steps in [("trained", c.step), ("calibrated", min(c.step, self.calibration))]:
            ledger = {k: Counts(*v) for k, v in data[name].items()}
            tokens = sum(x.input_tokens for x in ledger.values())
            if self.budget_policy != "cumulative" or name != "trained":
                matches = tokens == steps * self.target
            elif self.full_row_tail:
                matches = tokens == min(self._total, steps * self.target) == c.offset * self.seq_len
            elif self.record_batch_size is not None and not self.auto:
                self._check_repeating_records(data, c)
                matches = True
            elif self.record_batch_size is not None:
                (sid,) = self.streams
                stop = steps * self.record_batch_size
                matches = (
                    steps <= self.main_steps
                    and ledger.get(sid) == self._record_prefix[steps]
                    and st["positions"][sid] == [stop, 0]
                    and c.offset == c.last_row_id + 1 == data["started"][sid] == stop
                )
            elif self.group_layout and self.finite_rows is not None:
                matches = c.offset == c.last_row_id + 1 and finite_group_progress(
                    rows=c.offset,
                    tokens=tokens,
                    step=steps,
                    total_rows=self.finite_rows,
                    total=self._total,
                    steps=self.main_steps,
                    longest=self.longest_row,
                    group_rows=math.prod(self.group_layout),
                )
            elif self._finite_budget:
                error = tokens * self.main_steps - steps * self._total
                bound = self.seq_len * self.main_steps
                matches = -bound <= 2 * error < bound
            else:
                matches = cumulative_budget_matches(
                    tokens=tokens, step=steps, target=self.target, seq_len=self.seq_len, group_layout=self.group_layout,
                )
                if self.group_layout:
                    rows = c.last_row_id + 1
                    group_rows = math.prod(self.group_layout)
                    matches = (
                        matches and rows % group_rows == 0
                        and steps * group_rows <= rows <= tokens <= rows * self.seq_len
                    )
            if (
                ledger.keys() != self.streams.keys()
                or not matches
                or c.step > self.calibration + self.main_steps
                or any(
                    any(type(v) is not int or v < 0 for v in x) or max(x.loss_tokens, x.trajectories) > x.input_tokens
                    for x in ledger.values()
                )
            ):
                raise ValueError("count drift")
            setattr(self, name, ledger)
        if self.mix_unit != "row":
            consumed = st["consumed"]
            if not isinstance(consumed, dict) or consumed.keys() != self.streams.keys():
                raise ValueError("stream token counts drift")
            for sid, cost in consumed.items():
                trained = getattr(self.trained[sid], self.mix_unit)
                if type(cost) is not int or not 0 <= cost <= trained or (not c.epoch and cost != trained):
                    raise ValueError("stream token counts drift")
            if not c.offset <= sum(consumed.values()) <= c.offset * self.seq_len:
                raise ValueError("epoch token counts drift")
        if data["chains"].keys() != self.streams.keys():
            raise ValueError("stream chain drift")
        self.chains = data["chains"].copy()
        self.completed = data["started"].copy()
        # A packed draw may have consumed several complete documents.
        self.row_history = ()
        if self.preload_v2:
            draws = {sid: counts.input_tokens // self.seq_len for sid, counts in self.trained.items()}
            self.row_history = ((c.step, draws),)
        self.prefix = data["prefix"].copy()
        self.state = st
        self.cover = deepcopy(st["positions"])
        self.kernel = StepScheduler(
            self._rows, target=self.target, mode=self.mode, cursor=c,
            committed_input_tokens=sum(v.input_tokens for v in self.trained.values()) if self.group_layout else None,
        )

    def _restore(self, snapshot):
        data = deepcopy(snapshot)
        checksum = data.pop("checksum")
        if checksum != digest(data) or data["key"] != self.key or data["target"] != self.target:
            raise ValueError("snapshot drift")
        anchor = data["anchor"]
        if anchor is not None:
            if anchor["binding"] != digest((anchor["previous"], anchor["step_digest"])):
                raise ValueError("anchor drift")
            self._load_point(anchor["previous"])
            self._restoring = deepcopy(snapshot)
            self.budget = self.lookahead
            try:
                self._resume_restore()
            except ProbeLimit as exc:
                if self.budget or getattr(exc, "owner", None) is not self:
                    raise
            return
        if digest(self.snapshot()) != digest(snapshot):
            raise ValueError("checkpoint transition drift")

    def _resume_restore(self):
        step = self._plan()
        if not step or step.digest != self._restoring["anchor"]["step_digest"]:
            raise ValueError("transition drift")
        self._check_config()
        self._ack(step)
        if digest(self._snapshot()) != digest(self._restoring):
            raise ValueError("checkpoint transition drift")
        self._restoring = None

    def advance(self, *, restoring=False, attempts=4096):
        for _ in range(attempts):
            try:
                if not restoring:
                    return self.plan()
                if self._restoring is not None:
                    self.budget = self.lookahead
                    self._resume_restore()
                return None
            except ProbeLimit as exc:
                if getattr(exc, "owner", None) is not self or self.budget:
                    raise
        raise ValueError("planner continuation limit exceeded")

    @property
    def occurrences(self):
        # Finite admission freezes at selection. Streaming admission begins on
        # the first committed span. A split occurrence completes on its last span.
        result = {}
        terminal = self.auto and self.kernel.cursor.step == self.main_steps + self.calibration
        for sid, started in self.completed.items():
            pos = self.state.get("positions", {}).get(sid, (0, 0))
            trained = started - int(bool(pos[1]))
            admitted = len(self.selection[sid]) if self.auto else started
            dropped = admitted - trained if terminal else 0
            excluded = len(self.exclusions[sid]) if self.auto else sum(self.state["audit"][sid].values())
            if not 0 <= self.prefix[sid] <= trained <= started <= admitted or (self.auto and trained != pos[0]):
                raise ValueError("occurrence ledger drift")
            result[sid] = dict(
                admitted=admitted,
                excluded=excluded,
                trained=trained,
                calibration=self.prefix[sid],
                pending=admitted - trained - dropped,
                dropped=dropped,
                partial_tokens=pos[1],
            )
        return result

    @property
    def terminal_audit(self):
        if self.auto and self.kernel.cursor.step == self.main_steps + self.calibration:
            if self.final_summary["totals"]["trained"] != tuple(map(sum, zip(*self.trained.values(), strict=True))):
                raise ValueError("terminal count drift")
            for sid, entry in self.final_summary["streams"].items():
                if (
                    self.trained[sid] != entry["trained"]
                    or self.calibrated[sid] != entry["calibration"]
                    or self.chains[sid] != entry["trained_rows"]
                ):
                    raise ValueError("terminal stream drift")
            if self.plan() is not None:
                raise ValueError("unexpected terminal step")
            tail = self.tail.rows if self.tail else ()
            if digest([(r.row_id, r.content_digest) for r in tail]) != self.final_summary["tail"]:
                raise ValueError("tail drift")
            return deepcopy(self.final_summary)
        return None
