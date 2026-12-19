"""Topology-free, transactional scheduler for indexed streams."""

import math
import random
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal

from titaninfra.config.data import validate_streams_mixing_mode
from titaninfra.data.elastic_plan import END_EPOCH, Counts, Crossing, Cursor, ShortWindow, StepScheduler
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_packing import Stream, digest, next_row
from titaninfra.data.grain_sources import MAX_WINDOW


def bind_target(seq_len, global_batch_size, *, dp, local_batch_size, pipeline_microbatches=1, saved=None):
    if (
        any(
            type(x) is not int or x < 1
            for x in (seq_len, dp, local_batch_size, pipeline_microbatches, saved if saved is not None else 1)
        )
        or type(global_batch_size) is not int
    ):
        raise ValueError("invalid dimensions")
    if global_batch_size == -1 and saved is not None:
        return saved
    rows = dp * local_batch_size * pipeline_microbatches if global_batch_size == -1 else global_batch_size
    target = seq_len * rows
    if target <= 0 or saved is not None and target != saved:
        raise ValueError("target override conflicts with saved budget")
    return target


def finite_steps(total, longest, target):
    nearest = (2 * total + target - 1) // (2 * target)
    return min(max(1, nearest), total // longest)


def _add(ledger, rows):
    for r in rows:
        x, y, z = ledger[r.stream_id]
        ledger[r.stream_id] = Counts(x + r.input_tokens, y + r.loss_tokens, z + r.trajectories)


class ProbeLimit(ShortWindow):
    """Local lookahead consumed; retry plan() on the same instance."""


class Planner:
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
        causal_rows=False,
    ):
        validate_streams_mixing_mode([a.config for a in streams])
        self.streams = {a.sid: a for a in streams}
        self._restoring = None
        self._check_config()
        if not streams or len(self.streams) != len(streams):
            raise ValueError("empty or duplicate stream")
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
        if mode == "cycle" and (
            self.auto
            or steps is None
            or budget_policy != "exact"
            or target % seq_len
            or any(
                a.config.data_type != "text"
                or a.rule != "hard_truncate"
                or a.config.resolution_policy is not None
                or a.config.choose is not None
                or a.config.repeat is not None
                for a in streams
            )
        ):
            raise ValueError(
                "cycle requires explicit steps, whole exact rows and hard_truncate text streams without quotas"
            )
        self.budget_policy = budget_policy
        if budget_policy == "cumulative" and (
            mode not in ("strict", "infinite")
            or calibration
            or target < seq_len
            or (steps is None) != self.auto
            or (self.auto and mode != "strict")
            or any(a.config.data_type != "messages" or a.rule != "full_sample" for a in streams)
        ):
            raise ValueError(
                "invalid cumulative budget: check full_sample messages, mode, target, steps, calibration and quotas"
            )
        self.lookahead = lookahead
        if not 1 <= window <= MAX_WINDOW or seq_len < 1 or calibration < 0:
            raise ValueError("invalid planning dimensions")
        self.seq_len, self.target, self.mode, self.calibration = seq_len, target, mode, calibration
        self.seed, self.shuffle, self.window, self.reader = seed, shuffle, window, reader
        self.weights = {
            a.sid: a.config.proportion if a.config.proportion is not None else a.mix_weight for a in streams
        }
        if any(not math.isfinite(w) or w < 0 for w in self.weights.values()) or not sum(self.weights.values()):
            raise ValueError("invalid weights")
        if self.auto and (mode == "infinite" or not all(self.weights.values())):
            raise ValueError("finite quotas require positive weights and finite mode")
        if not self.auto and (type(steps) is not int or steps < 1):
            raise ValueError("explicit steps required")
        self.exclusions = {a.sid: [] for a in streams}
        self.selection = {}
        self.cache = {}
        for a in streams:
            a.boundaries()
            if a.config.resolution_policy and a.rule != "full_sample":
                raise ValueError("media require full_sample")
        if self.auto and metadata_dir is not None:
            from titaninfra.data.grain_metadata import transcript

            if reader is not Stream.probe:
                raise ValueError("metadata requires native probes")
            with transcript(metadata_dir, streams, seq_len, seed, shuffle) as probe:
                self.selection = {a.sid: self._select(a, probe) for a in streams}
        elif self.auto:
            self.selection = {a.sid: self._select(a) for a in streams}
        physical = set()
        for docs in self.selection.values():
            ids = {(d.occurrence.snapshot, d.occurrence.index) for d in docs}
            if ids & physical:
                raise ValueError("duplicate physical selection")
            physical.update(ids)
        self.main_steps = steps
        self._reset()
        self.selected = None
        self.final_summary = None
        self._finite_budget = self.auto and budget_policy == "cumulative"
        if self._finite_budget:
            self._measure_budget()
        if self.auto:
            chains = {sid: digest(()) for sid in self.streams}
            while (step := self.plan()) is not None:
                for r in step.rows:
                    chains[r.stream_id] = digest((chains[r.stream_id], r.row_id, r.content_digest))
                self.ack(step)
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
            self.selected = self.trained.copy()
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
        if budget_policy == "cumulative":
            self.key = digest(("finite-cumulative-v1" if self.auto else "cumulative-v1", self.key))
        if causal_rows:
            self.key = digest(("causal-rows-v1", self.key))
        if snapshot is not None:
            self._restore(snapshot)

    def _reset(self):
        self.state = {"epoch": -1, "audit": {k: {} for k in self.streams}}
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
            self._rows, target=self.target, mode="strict" if self.mode == "cycle" else self.mode
        )
        self.refs = ()
        self.pending = None

    def _index(self, a, epoch, i):
        if not self.shuffle:
            return i
        # Cycle-walk an even-bit Feistel permutation for random access without an index vector.
        bits = max(1, ((len(a.source) - 1).bit_length() + 1) // 2)
        mask = (1 << bits) - 1
        while True:
            left, right = i >> bits, i & mask
            for j in range(6):
                left, right = right, left ^ (int(digest(("shuffle-v1", self.seed, a.sid, epoch, j, right)), 16) & mask)
            i = (left << bits) | right
            if i < len(a.source):
                return i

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
        return docs

    def _select(self, a, probe=None):
        admitted = []
        seen = set()
        n = len(a.source)
        for start in range(0, n, self.window):
            indices = [self._index(a, 0, i) for i in range(start, min(start + self.window, n))]
            for d in self._read(a, 0, start, indices, probe):
                if a.fatal(d):
                    raise ValueError(f"oversized no_pack trajectory {d.occurrence}")
                if d.business_id is not None:
                    if d.business_id in seen:
                        raise ValueError(f"duplicate business ID {a.sid} {d.business_id}")
                    seen.add(d.business_id)
                if d.reason:
                    self.exclusions[a.sid].append(d)
                else:
                    admitted.append(d)
        count = a.config.choose or math.ceil(len(admitted) * Decimal(str(a.config.repeat)))
        if not admitted or a.config.choose and count > len(admitted):
            raise ValueError(f"selection shortfall {a.sid} admitted={len(admitted)} quota={count}")
        selected = admitted[:count]
        if count > 2 * len(admitted) and self._reuse_messages(a):
            return self._repeat_messages(a, admitted, count, probe)
        epoch = 1
        while len(selected) < count:
            order = (
                sorted(admitted, key=lambda d: digest((self.seed, a.sid, epoch, d.occurrence.index)))
                if self.shuffle
                else admitted
            )
            for start in range(0, len(order), self.window):
                batch = order[start : start + min(self.window, count - len(selected))]
                docs = self._read(a, epoch, start, [d.occurrence.index for d in batch], probe)
                if any(d.reason or d.business_id != old.business_id for d, old in zip(docs, batch, strict=True)):
                    raise ValueError("repeat admission drift")
                selected.extend(docs)
                if len(selected) == count:
                    break
            epoch += 1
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

    def _repeat_messages(self, a, admitted, count, probe):
        # Read contiguous first-pass ordinals again, so worker admission and snapshot checks still apply.
        groups = {d.occurrence.index: [d.occurrence] for d in admitted}
        order = []
        for epoch in range(1, math.ceil(count / len(admitted))):
            docs = (
                sorted(admitted, key=lambda d: digest((self.seed, a.sid, epoch, d.occurrence.index)))
                if self.shuffle
                else admitted
            )
            for i, d in enumerate(docs[: count - len(admitted) - len(order)]):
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
                if d.reason and not a.fatal(d):
                    current[1][d.reason] += 1
                else:
                    current[2] = d
                    current = cache.setdefault(current[0], [current[0], Counter(), None])
        if entry[2] and a.fatal(entry[2]):
            raise ValueError(f"oversized no_pack trajectory {entry[2].occurrence}")
        return (entry[2], entry[0] - 1) if entry[2] else None

    def _cycle_get(self, a, absolute):
        n = len(a.source)
        if not n:
            raise ValueError(f"empty cycle stream {a.sid}")
        epoch, ordinal = divmod(absolute, n)
        found = self._get(a, epoch, ordinal)
        if found is None and ordinal:
            epoch += 1
            found = self._get(a, epoch, 0)
        if found is None:
            raise ValueError(f"no admissible rows for {a.sid} epoch={epoch}")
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
        while sum(st["weights"].values()):
            rng = random.Random(digest(("mix-v1", self.seed, epoch, st["draw"])))
            sid = rng.choices(list(self.streams), weights=[st["weights"][k] for k in self.streams])[0]
            st["draw"] += 1
            a = self.streams[sid]
            before = st["positions"][sid][0]
            ref = next_row(
                a,
                self.seq_len,
                self.kernel.cursor.last_row_id + 1 + len(self.batch),
                st["positions"][sid],
                lambda i, a=a: self._cycle_get(a, i) if self.mode == "cycle" else self._get(a, epoch, i),
            )
            if self.mode == "cycle":
                stop = st["positions"][sid][0]
                while before < stop:
                    turn, start = divmod(before, len(a.source))
                    end = min(len(a.source), start + stop - before)
                    self._account(sid, turn, start, end)
                    before += end - start
            elif not self.auto and before < len(a.source):
                self._account(sid, epoch, before, st["positions"][sid][0] if ref else len(a.source))
            if ref is None:
                if not self.auto and st["positions"][sid] == [0, 0]:
                    raise ValueError(f"no admissible rows for {sid} epoch={epoch} exclusions={st['audit'][sid]}")
                st["weights"][sid] = 0
                continue
            self.batch.append(ref)
            yield ref.row
        if not self.auto and self.mode != "infinite":
            rules = {k: a.rule for k, a in self.streams.items()}
            reached = sum(r.row.input_tokens for r in self.batch)
            raise ValueError(
                f"horizon shortfall target={self.target} reachable={reached} {rules=} "
                f"occurrences={[r.spans for r in self.batch]} "
                f"remaining={self.main_steps + self.calibration - self.kernel.cursor.step}"
            )
        yield END_EPOCH

    @property
    def tail(self):
        return self.kernel.tail

    def _check_config(self):
        for stream in self.streams.values():
            stream.check_config()

    def plan(self):
        self._check_config()
        self.budget = self.lookahead
        if self._restoring is not None:
            self._resume_restore()
        return self._plan()

    def _measure_budget(self):
        # The selection already holds every probe. Keep only the current row while measuring.
        self.work = deepcopy(self.state)
        self.batch = []
        total = longest = 0
        for row in self._rows(0, 0):
            if row is END_EPOCH:
                break
            total += row.input_tokens
            longest = max(longest, row.input_tokens)
            self.batch.clear()
        if not longest:
            raise ValueError("empty finite selection")
        self.main_steps = finite_steps(total, longest, self.target)
        self.longest_row = longest
        self._total = total

    def _cumulative(self):
        committed = sum(x.input_tokens for x in self.trained.values())
        g = self.kernel.cursor.step + 1
        if self._finite_budget and g > self.main_steps:
            return self.kernel.plan()
        numerator, denominator = (self._total, self.main_steps) if self._finite_budget else (self.target, 1)
        needed = g * numerator - committed * denominator
        # An exact hit on the nearest integer is optimal; otherwise compare the two neighbors without rounding.
        try:
            return self.kernel._plan((2 * needed + denominator - 1) // (2 * denominator))
        except Crossing:
            upper = sum(ref.row.input_tokens for ref in self.batch)
            lower = upper - self.batch[-1].row.input_tokens
            chosen = lower if 2 * needed <= (lower + upper) * denominator else upper
        # Replay only the selected prefix from cached probes, including any epoch transitions.
        self.work = deepcopy(self.state)
        self.batch = []
        return self.kernel._plan(chosen)

    def _plan(self):
        if self._terminal:
            return None
        if self.pending is not None:
            return self.pending
        if not self.auto and self.kernel.cursor.step == self.main_steps + self.calibration:
            return None
        self.work = deepcopy(self.state)
        self.batch = []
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
        self.anchor = dict(previous=previous, step_digest=step.digest, binding=digest((previous, step.digest)))
        for ref in self.batch:
            self.completed[ref.row.stream_id] += sum(span.start == 0 for span in ref.spans)
        if step.step < self.calibration:
            self.prefix = {k: v - int(bool(self.work["positions"][k][1])) for k, v in self.completed.items()}
        self.state = self.work
        if self.auto:
            self.cover = self.next_cover
        for sid, epoch in list(self.cache):
            if self.budget_policy == "cumulative" and epoch > self.state["epoch"]:
                continue
            floor = self.state["positions"][sid][0]
            current = self.state["epoch"]
            if self.mode == "cycle":
                current, floor = divmod(floor, len(self.streams[sid].source))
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
        return dict(data, checksum=digest(data))

    def _load_point(self, data):
        c = Cursor(**data["cursor"])
        st = data["state"]
        if not c.step:
            if digest(data) != digest(self._point()):
                raise ValueError("initial cursor drift")
            return
        if (
            st.keys() != {"positions", "epoch", "draw", "weights", "audit"}
            or st["epoch"] != c.epoch
            or type(st["epoch"]) is not int
        ):
            raise ValueError("epoch drift")
        if any(st[k].keys() != self.streams.keys() for k in ("positions", "weights", "audit")):
            raise ValueError("stream drift")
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
                or (self.mode != "cycle" and i > n)
                or start < 0
                or (start and ((self.mode != "cycle" and i == n) or a.rule in ("full_sample", "no_pack")))
            ):
                raise ValueError("position drift")
            if any(type(x) is not int or x <= 0 for x in st["audit"][sid].values()):
                raise ValueError("audit drift")
            if not self.auto and self.weights[sid] > 0 and w == 0 and (i, start) == (0, 0):
                raise ValueError(f"no admissible rows for {sid} epoch={c.epoch} exclusions={st['audit'][sid]}")
            if self.mode == "cycle":
                started = data["started"][sid]
                inputs, labels, trajectories = data["trained"][sid]
                if (
                    w != self.weights[sid]
                    or type(started) is not int
                    or started < 0
                    or i + bool(start) != started + sum(st["audit"][sid].values())
                    or inputs != labels
                    or trajectories
                    or inputs % self.seq_len
                    or bool(inputs) != bool(started)
                    or (not w and (i or start))
                    or started + max(0, start - 1) > inputs + inputs // self.seq_len
                ):
                    raise ValueError("cycle position drift")
        if self.mode == "cycle" and (
            c.epoch or c.offset != c.last_row_id + 1 or c.offset * self.seq_len != c.step * self.target
        ):
            raise ValueError("cycle cursor drift")
        if type(st["draw"]) is not int or st["draw"] != c.offset + exhausted or not any(st["weights"].values()):
            raise ValueError("draw drift")
        for name, steps in [("trained", c.step), ("calibrated", min(c.step, self.calibration))]:
            ledger = {k: Counts(*v) for k, v in data[name].items()}
            error = sum(x.input_tokens for x in ledger.values()) - steps * self.target
            cumulative = self.budget_policy == "cumulative" and name == "trained"
            bound = self.seq_len
            if cumulative and self._finite_budget:
                error = sum(x.input_tokens for x in ledger.values()) * self.main_steps - steps * self._total
                bound *= self.main_steps
            if (
                ledger.keys() != self.streams.keys()
                or (not -bound <= 2 * error < bound if cumulative else error != 0)
                or c.step > self.calibration + self.main_steps
                or any(
                    any(type(v) is not int or v < 0 for v in x) or max(x.loss_tokens, x.trajectories) > x.input_tokens
                    for x in ledger.values()
                )
            ):
                raise ValueError("count drift")
            setattr(self, name, ledger)
        if data["chains"].keys() != self.streams.keys():
            raise ValueError("stream chain drift")
        self.chains = data["chains"].copy()
        self.completed = data["started"].copy()
        self.prefix = data["prefix"].copy()
        self.state = st
        self.cover = deepcopy(st["positions"])
        self.kernel = StepScheduler(
            self._rows, target=self.target, mode="strict" if self.mode == "cycle" else self.mode, cursor=c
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
