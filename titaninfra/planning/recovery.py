"""Inspect caller-supplied Grain metadata. No files, deserialization of pickles or worker setup."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, StreamConfig, TrainConfig
    from titaninfra.config._dist_muon import ResolvedDistMuon
    from titaninfra.data.elastic_plan import Cursor

_Record = Mapping[str, Any]
_Grid = tuple[tuple[tuple[int | None, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """Committed global step and active phase cursor (step, epoch, offset, last_row_id).

    Row indices address the supplied next StepPlan in [DP rank][microbatch][slot]
    order. None inside the grid denotes dummy work. An absent grid is unverified.
    """

    saved_target: int | None
    saved_dp: int | None = None
    step: int | None = None
    cursor: tuple[int, int, int, int] | None = None
    plan_key: str | None = None
    row_indices: _Grid | None = None
    pending: tuple[str, ...] = ()
    # A Selection receipt seals the whole checkpoint. A planner key alone
    # identifies a schedule and can be shared by unrelated runs.
    receipt: str | None = None
    run_hash: str | None = None
    data_hash: str | None = None
    # Grain's peek() also binds realized tensor hashes. Only the separate
    # StepPlan digest can be compared directly with Update.plan_digest.
    next_hash: str | None = None
    next_step_digest: str | None = None
    # Only an optimizer header can attest the original physical update boundaries.
    matrix_layout: str | None = None
    # A private-only continuation must retain the original frozen HF snapshot.
    draft_target_sha256: str | None = None
    # A supplied FULL schedule without a graph predates automatic capture.
    # None means there was no schedule to verify.
    graph_mode: str | None = None

    @classmethod
    def from_report(cls, raw: _Record) -> RecoveryPlan:
        """Restore the immutable projection without replaying the source."""
        from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS

        values = dict(raw)
        if values.get("graph_mode") not in (None, "off", "all_groups", "per_group"):
            raise ValueError("Invalid saved Grain graph_mode in preflight report.")
        layout = values.get("matrix_layout")
        if layout is not None and (not isinstance(layout, str) or layout not in MATRIX_DIST_MUON_KEYS):
            raise ValueError("Invalid saved Grain matrix_layout in preflight report.")
        if values.get("draft_target_sha256") is not None:
            if layout is not None or not all(
                _is_sha256(values.get(field))
                for field in ("draft_target_sha256", "receipt", "run_hash", "plan_key", "data_hash", "next_hash")
            ):
                raise ValueError("Invalid draft_only identity in Grain preflight report.")
            step = _count(values.get("step"), "recovery.step")
            _count(values.get("saved_dp"), "recovery.saved_dp")
            _count(values.get("saved_target"), "recovery.saved_target")
            cursor = values.get("cursor")
            if not isinstance(cursor, (tuple, list)) or len(cursor) != 4 or _count(cursor[0], "cursor.step") != step:
                raise ValueError("Invalid draft_only cursor in Grain preflight report.")
        values["pending"] = tuple(values["pending"])
        if values["cursor"] is not None:
            values["cursor"] = tuple(values["cursor"])
        if values["row_indices"] is not None:
            if not values.get("next_step_digest"):
                raise ValueError("A planned Grain grid needs a next_step digest. Regenerate the preflight report.")
            values["row_indices"] = tuple(tuple(tuple(row) for row in rank) for rank in values["row_indices"])
        return cls(**values)


def _record(value: object, path: str) -> _Record:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} requires a mapping. Supply decoded Grain metadata.")
    return value


def _count(value: object, path: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path} must be an integer >= {minimum}. Supply the original checkpoint value.")
    return value


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def draft_target_pin(schedule: _Record | None) -> str | None:
    """Decode the explicit offline marker shared by planning and Grain DCP.

    Optimizer absence cannot establish ownership. Layer rate rules remain
    part of the recipe, even when no target parameter receives an update.
    """
    if schedule is None or "draft_target_sha256" not in schedule:
        return None
    pin = schedule["draft_target_sha256"]
    if not _is_sha256(pin) or not _is_sha256(schedule.get("inkling2_mtp")):
        raise ValueError("Grain draft_only requires draft_target_sha256 and inkling2_mtp SHA-256 identities.")
    conflicts = {
        "mini_dist_muon", "kimi_vl_dist_muon", "matrix_dist_muon", "builtin_mtp_lr",
        "lora", "model_parallel", "vision_training",
    }.intersection(schedule)
    if conflicts:
        raise ValueError(f"Grain draft_only conflicts with target training fields {sorted(conflicts)}.")
    return pin


def _digest(value: object) -> str:
    # Grain's canonical JSON encoding. The runtime helper imports torch and the packer.
    def decode_mapping(item: object) -> dict:
        if isinstance(item, Mapping):
            return dict(item)
        raise TypeError("Expected a JSON value")

    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=decode_mapping)
    except (ValueError, TypeError) as exc:
        raise ValueError("checkpoint.data must contain the JSON fields from the original Grain data_plan.") from exc
    return sha256(raw.encode()).hexdigest()


def _verify(record: _Record, path: str, pending: list[str]) -> None:
    if "checksum" not in record:
        pending.append(f"Supply {path}.checksum to verify the complete Grain snapshot.")
    elif record["checksum"] != _digest({k: v for k, v in record.items() if k != "checksum"}):
        raise ValueError(f"{path}.checksum mismatch. Supply the unmodified Grain snapshot from one checkpoint.")


def _decode(value: object) -> _Record:
    record = _record(value, "checkpoint.dataloader")
    if "data_plan" not in record:
        return record
    check_grain_policy(record)
    raw = record["data_plan"]
    if isinstance(raw, bytes):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise ValueError(
                "checkpoint.dataloader.data_plan is invalid. Supply the original Grain JSON bytes."
            ) from exc
        if not isinstance(raw, dict) or "checksum" not in raw:
            raise ValueError("checkpoint.dataloader.data_plan is missing its sealed Grain checksum.")
    return _record(raw, "checkpoint.dataloader.data_plan")


def _cursor(value: object, pending: list[str]) -> Cursor | None:
    data = _record(value, "checkpoint.data.planner.cursor")
    if not {"step", "epoch", "offset", "last_row_id"} <= data.keys():
        for field in ("step", "epoch", "offset", "last_row_id"):
            if field in data:
                _count(
                    data[field], f"checkpoint.data.planner.cursor.{field}", minimum=-1 if field == "last_row_id" else 0
                )
        pending.append("Supply checkpoint.data.planner.cursor with step, epoch, offset and last_row_id.")
        return None
    from titaninfra.data.elastic_plan import Cursor

    try:
        return Cursor(**data)
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint.data.planner.cursor is inconsistent. Restore the original Grain cursor.") from exc


def _record_cursor(cursor: Cursor, batch: int, *, repeating: bool) -> bool:
    # Row IDs are global. Only the offset resets at a real epoch boundary.
    used = cursor.step * batch
    return cursor.last_row_id + 1 == used and (repeating if cursor.epoch else cursor.offset == used)


def _check_repeating_position(state: _Record, cursor: Cursor, sid: str, occurrence: _Record | None) -> None:
    """Check the raw row offset using the committed admissions and exclusions."""
    audit = _record(state.get("audit"), "checkpoint.data.planner.state.audit")
    reasons = _record(audit.get(sid), "checkpoint.data.planner.state.audit entry")
    excluded = sum(_count(n, "checkpoint.data.planner.state.audit count") for n in reasons.values())
    positions = _record(state.get("positions"), "checkpoint.data.planner.state.positions")
    position = positions.get(sid)
    if (
        audit.keys() != {sid} or positions.keys() != {sid}
        or (
            occurrence is not None
            and _count(occurrence.get("excluded"), "checkpoint.data.occurrences.excluded", minimum=0) != excluded
        )
        or not isinstance(position, (list, tuple)) or len(position) != 2 or position[1] != 0
        or type(position[0]) is not int or not cursor.offset <= position[0] <= cursor.offset + excluded
        or _count(state.get("epoch"), "checkpoint.data.planner.state.epoch", minimum=0) != cursor.epoch
        or _count(state.get("draw"), "checkpoint.data.planner.state.draw") != cursor.offset
    ):
        raise ValueError("Fixed-step no_pack cursor conflicts with the current epoch or filtered records.")
    # Each completed pass visited the same source. Its actual size is
    # verified by Grain when it reopens the stream.
    previous = cursor.last_row_id + 1 + excluded - position[0]
    if (not cursor.epoch and previous) or (
        cursor.epoch and (previous % cursor.epoch or previous < cursor.epoch * position[0])
    ):
        raise ValueError("Fixed-step no_pack position conflicts with the completed source passes.")


def _record_ledger(
    data: _Record, point: _Record, sid: str, cursor: Cursor, *, occurrence: _Record | None = None,
) -> tuple[int, int]:
    """Check one logical prefix, including the previous point used to replay the last update."""
    batch = data["record_batch_size"]
    used = cursor.step * batch
    ledger = _record(point.get("trained"), "checkpoint.data.planner.trained")
    counts = ledger.get(sid)
    state = _record(point.get("state"), "checkpoint.data.planner.state")
    repeating = data["mode"] == "infinite"
    if (
        len(ledger) != 1
        or not isinstance(counts, (list, tuple))
        or len(counts) != 3
        or not all(type(n) is int for n in counts)
        or counts[2] != (used if data["weighted"] else 0)
        or (not data["weighted"] and counts[1] != counts[0])
        or not used <= counts[1] <= counts[0]
        or point.get("started") != {sid: used}
        or point.get("prefix") != {sid: 0}
        or (not repeating and used and state.get("positions") != {sid: [used, 0]})
    ):
        raise ValueError("checkpoint.data.record_batch_size conflicts with the trained record counts.")
    if repeating and used:
        _check_repeating_position(state, cursor, sid, occurrence)
    _budget(data, batch * data["size"], cursor.step, counts[0])
    return counts[0], counts[1]


def valid_record_cost(length: int, square: int, patches: int, visual: object) -> bool:
    """Paired placement uses one complete shifted document per record, with no mRoPE."""
    if not isinstance(visual, (list, tuple)) or len(visual) != 3 or visual[2] is not False:
        return False
    tokens, merge, _ = visual
    if tokens is not None and not (isinstance(tokens, dict) and type(merge) is int and merge > 0):
        return False
    if square != length * length or patches < 0:
        return False
    if not tokens:
        return patches == 0
    # A valid image grid is a whole number of merge-by-merge tiles.
    image_tokens, remainder = divmod(patches, merge**2)
    return not remainder and image_tokens <= length


def record_batch_size(data: _Record) -> int | None:
    """Validate the optional whole-record contract shared by FULL and offline recovery."""
    if "record_batch_size" not in data:
        return None
    batch = _count(data["record_batch_size"], "checkpoint.data.record_batch_size")
    size = _count(data.get("size"), "checkpoint.data.size")
    steps = _count(data.get("steps"), "checkpoint.data.steps")
    planner = _record(data.get("planner"), "checkpoint.data.planner")
    trained = _record(planner.get("trained"), "checkpoint.data.planner.trained")
    admissions = _record(data.get("occurrences"), "checkpoint.data.occurrences")
    cursor = _cursor(planner.get("cursor"), [])
    budget = data.get("finite_budget")
    repeating = data.get("mode") == "infinite"
    messages = data.get("weighted")
    if not {"preload_v2", "packed_trace", "continuous_interleaved"}.isdisjoint(data) or "preload_v2" in planner:
        raise ValueError("checkpoint.data.record_batch_size conflicts with the original row or span sampler.")
    if (
        type(messages) is not bool or (not repeating and not messages)
        or data.get("mix_unit", "row") != "row"
        or planner.get("mix_unit", "row") != "row"
    ):
        raise ValueError("Record recovery requires row sampling and weights only for messages.")
    if (
        type(data.get("version")) is not int
        or data["version"] != 3
        or data.get("mode") not in ("strict", "infinite")
        or data.get("budget_policy") != "cumulative"
        or _count(planner.get("target"), "checkpoint.data.planner.target") != batch * size
        or len(trained) != 1
        or not isinstance(data.get("streams"), (tuple, list))
        or len(data["streams"]) != 1
        or admissions.keys() != trained.keys()
        or cursor is None
        or cursor.step > steps
        or not _record_cursor(cursor, batch, repeating=repeating)
    ):
        raise ValueError("checkpoint.data.record_batch_size requires a single stream and full record batches.")
    used = cursor.step * batch
    sid, counts = next(iter(trained.items()))
    occurrence = _record(admissions[sid], "checkpoint.data.occurrences entry")
    if repeating:
        # Streaming admission happens on consumption. A fixed horizon does
        # not imply that a future pass over the source has been selected.
        selected = used
        visual = data.get("visual")
        if (
            "finite_budget" in data
            or not isinstance(visual, (list, tuple)) or len(visual) != 3
            or visual[0] is not None or visual[2] is not False
        ):
            raise ValueError("Fixed-step no_pack requires a nonvisual stream without finite or legacy budgets.")
    else:
        selected = steps * batch
        if not isinstance(budget, (list, tuple)) or len(budget) != 2:
            raise ValueError("Finite record batches require checkpoint.data.finite_budget.")
        total, longest = (_count(x, "checkpoint.data.finite_budget") for x in budget)
        if longest > size or not selected + longest - 1 <= total <= selected * longest:
            raise ValueError("checkpoint.data.finite_budget conflicts with the selected record counts.")
    expected = dict(
        admitted=selected, trained=used, pending=selected - used, calibration=0, dropped=0, partial_tokens=0
    )
    if (
        any(type(occurrence.get(k)) is not int or occurrence[k] != value for k, value in expected.items())
        or (data.get("terminal") is not None) != (not repeating and cursor.step == steps)
    ):
        raise ValueError("checkpoint.data.record_batch_size conflicts with the selected or trained record counts.")
    _record_ledger(data, planner, sid, cursor, occurrence=occurrence)
    if not repeating and cursor.step == steps:
        terminal = _record(data["terminal"], "checkpoint.data.terminal")
        totals = _record(terminal.get("totals"), "checkpoint.data.terminal.totals")
        if (
            terminal.get("rows") != []
            or totals.get("trained") != counts
            or totals.get("selected") != counts
            or totals.get("dropped") != [0, 0, 0]
        ):
            raise ValueError("checkpoint.data.terminal conflicts with complete record batches.")
    return batch


def checkpoint_group_layout(data: _Record) -> tuple[int, ...]:
    """Validate the logical rounding unit independently of the destination mesh."""
    from titaninfra.planning.inputs import complete_group_layout, saved_group_layout

    planner = _record(data.get("planner", {}), "checkpoint.data.planner")
    layout = saved_group_layout(planner)
    if not layout:
        if "finite_rows" in planner:
            raise ValueError("checkpoint.data.planner.finite_rows requires the saved group_layout.")
        return ()
    finite = "finite_budget" in data
    if (
        data.get("version") != 3 or "mode" not in data or "full_row_tail" in planner
        or not {"record_batch_size", "preload_v2", "packed_trace"}.isdisjoint(data)
        or finite != ("finite_rows" in planner)
        or finite and (data["mode"] != "strict" or data.get("weighted") is not True)
    ):
        raise ValueError("Grain group_layout requires infinite packed streams or a strict finite_rows quota.")
    steps = _count(data.get("steps"), "checkpoint.data.steps")
    return complete_group_layout(
        layout,
        seq_len=_count(data.get("size"), "checkpoint.data.size"),
        target=_count(planner.get("target"), "checkpoint.data.planner.target"),
        mode=data["mode"],
        budget_policy=data.get("budget_policy", "exact"),
        record_batch_size=None,
        saved=layout,
        finite_rows=_count(planner["finite_rows"], "checkpoint.data.planner.finite_rows") if finite else None,
        steps=steps,
    )


def check_grain_policy(record: _Record) -> None:
    """Reject retired inputs before an override can hide the saved policy."""
    if record.get("mode") == "cycle" or record.get("grain_end_policy") == "cycle":
        raise ValueError("Grain cycle is unsupported, including saved cursors. Start with a fresh infinite run.")


def checkpoint_rollover(data: _Record) -> str:
    """Use the same saved sampler contract for offline admission, DCP and launch."""
    from titaninfra.data.stream_mix import saved_rollover

    check_grain_policy(data)
    planner = _record(data.get("planner", {}), "checkpoint.data.planner")
    check_grain_policy(planner)
    version = saved_rollover(planner)
    if version != "legacy" and (
        data.get("mode") != "infinite"
        or not {"preload_v2", "packed_trace", "record_batch_size", "finite_budget"}.isdisjoint(data)
        or not isinstance(data.get("streams"), (list, tuple))
        or not data["streams"]
        or (len(data["streams"]) == 1 and planner.get("mix_unit", "row") != "row")
        or data.get("mix_unit", "row") != planner.get("mix_unit", "row")
    ):
        raise ValueError("Grain rollover requires a compatible fixed-step infinite cursor.")
    return version


def _snapshot(
    data: _Record, train: TrainConfig, mode: str, steps: int | None, pending: list[str]
) -> tuple[_Record, Cursor | None]:
    check_grain_policy(data)
    _verify(data, "checkpoint.data", pending)
    if "version" in data and (type(data["version"]) is not int or data["version"] != 3):
        raise ValueError("checkpoint.data.version is unsupported. Supply a Grain v3 data_plan.")
    if "size" in data and _count(data["size"], "checkpoint.data.size") != train.seq_len:
        raise ValueError("checkpoint.data.size conflicts with train.seq_len. Restore the saved sequence length.")
    if "mode" in data and data["mode"] != mode:
        raise ValueError("checkpoint.data.mode conflicts with train.grain_end_policy. Keep the saved end policy.")
    if "steps" in data:
        horizon = _count(data["steps"], "checkpoint.data.steps")
        if steps is not None and horizon != steps:
            raise ValueError("checkpoint.data.steps conflicts with train.steps. Keep the saved training horizon.")
    if (data.get("version") == 3 or "budget_policy" in data) and data.get(
        "budget_policy", "exact"
    ) != train.grain_budget_policy:
        raise ValueError("checkpoint.data.budget_policy conflicts with train.grain_budget_policy. Keep its policy.")
    if not {"version", "size", "steps", "mode"} <= data.keys():
        pending.append("Supply the full Grain v3 data_plan to verify train.seq_len, horizon and stream policy.")
    planner = _record(data.get("planner", {}), "checkpoint.data.planner")
    _verify(planner, "checkpoint.data.planner", pending)
    checkpoint_rollover(data)
    layout = checkpoint_group_layout(data)
    if layout and train.grain_phased:
        raise ValueError("Grain group_layout cannot span calibration and main phases.")
    records = record_batch_size(data)
    full_rows = planner.get("full_row_tail", False)
    if "full_row_tail" in planner and (
        full_rows is not True or records is not None or "finite_budget" not in data
        or "steps" not in data or "target" not in planner
    ):
        raise ValueError("checkpoint.data.planner.full_row_tail requires the original finite text budget.")
    if records is not None and (train.grain_phased or (mode == "strict" and train.shuffle)):
        raise ValueError("checkpoint.data.record_batch_size requires unshuffled training without calibration.")
    if "finite_budget" in data and records is None:
        from titaninfra.planning.inputs import finite_steps

        budget = data["finite_budget"]
        if not isinstance(budget, (list, tuple)) or len(budget) != 2:
            raise ValueError("checkpoint.data.finite_budget needs the saved total and longest row length.")
        total, longest = (_count(x, "checkpoint.data.finite_budget") for x in budget)
        if mode != "strict" or train.grain_budget_policy != "cumulative" or longest > min(total, train.seq_len):
            raise ValueError("checkpoint.data.finite_budget needs cumulative strict mode and a valid longest row.")
        if "steps" in data and "target" in planner:
            target = _count(planner["target"], "checkpoint.data.planner.target")
            if full_rows and longest != train.seq_len:
                raise ValueError("checkpoint.data.planner.full_row_tail requires full-width rows.")
            if finite_steps(total, longest, target, full_row_tail=full_rows) != data["steps"]:
                raise ValueError("checkpoint.data.finite_budget conflicts with the saved horizon. Restore one plan.")
    if "key" in planner:
        if not isinstance(planner["key"], str) or not re.fullmatch("[a-f0-9]{64}", planner["key"]):
            raise ValueError("checkpoint.data.planner.key must be the original Grain SHA-256 identity.")
    else:
        pending.append("Supply checkpoint.data.planner.key to identify the saved streams and schedule.")
    cursor = _cursor(planner.get("cursor", {}), pending)
    if cursor and cursor.step and "state" in planner:
        state = _record(planner["state"], "checkpoint.data.planner.state")
        if (
            "epoch" in state
            and _count(state["epoch"], "checkpoint.data.planner.state.epoch", minimum=0) != cursor.epoch
        ):
            raise ValueError("checkpoint.data.planner.state.epoch conflicts with cursor.epoch. Restore one snapshot.")
    if "anchor" in planner:
        if planner["anchor"] is None:
            if cursor and cursor.step:
                raise ValueError("checkpoint.data.planner.anchor is empty. Restore the last committed transition.")
        else:
            anchor = _record(planner["anchor"], "checkpoint.data.planner.anchor")
            previous = _record(anchor.get("previous"), "checkpoint.data.planner.anchor.previous")
            if "step_digest" not in anchor or anchor.get("binding") != _digest((previous, anchor["step_digest"])):
                raise ValueError("checkpoint.data.planner.anchor.binding mismatch. Use one complete Grain transition.")
            before = _cursor(previous.get("cursor", {}), pending)
            if cursor and before and (before.step + 1 != cursor.step or before.last_row_id >= cursor.last_row_id):
                raise ValueError("checkpoint.data.planner.anchor is stale. Supply consecutive Grain cursors.")
            if layout:
                if before is None or cursor is None or "trained" not in previous or "trained" not in planner:
                    raise ValueError("Grain group_layout needs both committed ledgers and cursors.")
                _progress(data, previous, before, planner["target"], pending)
                count = cursor.last_row_id - before.last_row_id
                if (
                    before.epoch > cursor.epoch
                    or (before.epoch == cursor.epoch and before.offset + count != cursor.offset)
                    or (before.epoch < cursor.epoch and cursor.epoch - before.epoch + cursor.offset > count + 1)
                ):
                    raise ValueError("Grain group_layout conflicts with the saved epoch transition.")
            if records is not None and (
                before is None
                or not _record_cursor(before, records, repeating=mode == "infinite")
                or cursor is None
                or not 0 <= cursor.epoch - before.epoch <= records
                or (before.epoch == cursor.epoch and before.offset + records != cursor.offset)
                or (before.epoch < cursor.epoch and cursor.epoch - before.epoch + cursor.offset > records + 1)
            ):
                raise ValueError("checkpoint.data.planner.anchor conflicts with the previous record batch.")
            if records is not None and before is not None:
                sid, current = next(iter(planner["trained"].items()))
                inputs, labels = _record_ledger(data, previous, sid, before)
                longest = data["finite_budget"][1] if "finite_budget" in data else data["size"]
                if not records <= current[1] - labels <= current[0] - inputs <= records * longest:
                    raise ValueError("checkpoint.data.planner.anchor conflicts with the last record update.")
    elif cursor and cursor.step:
        if records is not None or layout:
            raise ValueError("checkpoint.data.planner.anchor is missing for a committed record batch or group.")
        pending.append("Supply checkpoint.data.planner.anchor to check the previous committed transition.")
    return planner, cursor


def _budget(data: _Record, target: int, step: int, tokens: int, *, rows: int | None = None) -> None:
    if data.get("budget_policy", "exact") == "exact":
        valid = tokens == step * target
    elif "record_batch_size" in data and data.get("mode") == "infinite":
        valid = step * data["record_batch_size"] <= tokens <= step * target
    elif "record_batch_size" in data:
        total, longest = data["finite_budget"]
        used = step * data["record_batch_size"]
        remaining = (data["steps"] - step) * data["record_batch_size"]
        # No length balancing. Both sides of the cursor must still fit the
        # number of whole nonempty records and the declared maximum length.
        valid = used <= tokens <= used * longest and remaining <= total - tokens <= remaining * longest
    elif "finite_budget" in data:
        total, longest = data["finite_budget"]
        horizon = data["steps"]
        if layout := data["planner"].get("group_layout"):
            from .inputs import finite_group_progress

            valid = rows is not None and finite_group_progress(
                rows=rows, tokens=tokens, step=step, total_rows=data["planner"]["finite_rows"],
                total=total, steps=horizon, longest=longest, group_rows=math.prod(layout),
            )
            if not valid:
                raise ValueError("Grain finite_rows or token counts conflict with the saved logical budget.")
        elif data["planner"].get("full_row_tail"):
            valid = step <= horizon and tokens == min(step * target, total)
        else:
            error = tokens * horizon - step * total
            valid = -longest * horizon <= 2 * error < longest * horizon and (
                tokens == total if step == horizon else tokens < total
            )
    else:
        from titaninfra.planning.inputs import cumulative_budget_matches, saved_group_layout

        valid = cumulative_budget_matches(
            tokens=tokens, step=step, target=target, seq_len=data["size"],
            group_layout=saved_group_layout(data.get("planner", {})),
        )
    if not valid:
        raise ValueError("Input tokens conflict with checkpoint.data.planner.target. Keep the saved logical budget.")


def _packed_row_progress(data: _Record, planner: _Record, cursor: Cursor, tokens: int) -> None:
    """The v1/v2 RNG draws packed rows. Source positions count whole documents."""
    ledger = planner["trained"]
    state = _record(planner.get("state"), "packed_trace planner.state")
    started = _record(planner.get("started"), "packed_trace planner.started")
    occurrences = _record(data.get("occurrences"), "packed_trace occurrences")
    visual = data.get("visual")
    size = data["size"]
    if (
        cursor.epoch
        or cursor.offset != cursor.last_row_id + 1
        or cursor.offset * size != tokens
        or ledger.keys() != started.keys()
        or ledger.keys() != occurrences.keys()
        or not isinstance(visual, (list, tuple))
        or len(visual) != 3
        or visual[0] is not None
        or visual[2] is not False
        or planner.get("prefix") != dict.fromkeys(ledger, 0)
        or state.get("audit") != dict.fromkeys(ledger, {})
        or data.get("exclusions") != state["audit"]
        or not isinstance(state.get("rng"), (list, tuple))
        or len(state["rng"]) != 3
        or state.get("epoch") != (0 if cursor.step else -1)
        or (not cursor.step and {"positions", "draw", "weights"}.intersection(state))
    ):
        raise ValueError("Grain packed_trace conflicts with the saved preload_v2 row cursor.")
    if cursor.step:
        weights = _record(state.get("weights"), "packed_trace planner.state.weights")
        positions = _record(state.get("positions"), "packed_trace planner.state.positions")
        if (
            _count(state.get("draw"), "packed_trace planner.state.draw") != cursor.offset
            or ledger.keys() != weights.keys()
            or ledger.keys() != positions.keys()
            or any(type(w) not in (int, float) or not 0 < w < float("inf") for w in weights.values())
        ):
            raise ValueError("Grain packed_trace requires one draw per row and positive stream weights.")
    else:
        positions = {}
    for sid, counts in ledger.items():
        rows = counts[0] // size
        docs = _count(started[sid], "packed_trace planner.started entry", minimum=0)
        occurrence = _record(occurrences[sid], "packed_trace occurrences entry")
        position = positions.get(sid, (0, 0))
        expected = dict(admitted=docs, trained=docs, excluded=0, pending=0, dropped=0, calibration=0, partial_tokens=0)
        if (
            not rows <= docs <= rows * ((size + 1) // 2)
            or not isinstance(position, (tuple, list))
            or tuple(position) != (docs, 0)
            or any(type(value) is not int for value in position)
            or any(type(occurrence.get(k)) is not int or occurrence[k] != v for k, v in expected.items())
        ):
            raise ValueError("Grain packed_trace conflicts with the consumed document counts.")


def check_grain_graph_data(data: _Record) -> None:
    """Reject incompatible saved inputs both at preflight and during FULL journal replay."""
    visual = data.get("visual")
    if (
        data.get("mode") == "infinite" and data.get("budget_policy", "exact") == "exact"
        and checkpoint_rollover(data) == "legacy"
    ):
        raise ValueError("Grain accelerator_graph cannot guarantee complete rows with the old infinite sampler.")
    if (
        "record_batch_size" in data
        or data.get("weighted", False) is not False
        or visual is not None and (
            not isinstance(visual, (list, tuple)) or len(visual) != 3 or visual[0] is not None or visual[2] is not False
        )
    ):
        raise ValueError("Grain accelerator_graph requires unweighted, fully supervised text rows.")


def _progress(
    data: _Record, planner: _Record, cursor: Cursor, target: int, pending: list[str], *,
    captured: bool = False, full_rows: bool = False,
) -> int | None:
    if "trained" not in planner or "size" not in data or "steps" not in data:
        pending.append("Supply checkpoint.data.planner.trained, size and steps to reconcile the token ledger.")
        return None
    ledger = _record(planner["trained"], "checkpoint.data.planner.trained")
    tokens = 0
    fixed_capture = captured and data.get("budget_policy", "exact") == "exact"
    for counts in ledger.values():
        if (
            not isinstance(counts, (list, tuple))
            or len(counts) != 3
            or any(type(x) is not int or x < 0 for x in counts)
            or max(counts[1:]) > counts[0]
        ):
            raise ValueError("checkpoint.data.planner.trained is invalid. Supply the original per-stream counts.")
        masked = counts[1] != counts[0] or counts[2] != 0
        if counts[0] % data["size"] or masked:
            if fixed_capture or (captured and masked):
                raise ValueError("Grain accelerator_graph requires complete, fully supervised text rows.")
            if full_rows:
                raise ValueError("checkpoint.data.planner.trained requires fully supervised whole text rows.")
            if data.get("packed_trace"):
                raise ValueError("Grain packed_trace requires complete, fully supervised text rows.")
            if planner.get("full_row_tail"):
                raise ValueError("checkpoint.data.planner.full_row_tail requires complete, fully supervised text rows.")
        tokens += counts[0]
    rows = cursor.last_row_id + 1
    _budget(data, target, cursor.step, tokens, rows=rows)
    if data.get("packed_trace") and data.get("preload_v2"):
        _packed_row_progress(data, planner, cursor, tokens)
    if layout := data.get("planner", {}).get("group_layout"):
        unit = math.prod(layout)
        if "finite_budget" in data:
            if cursor.epoch or cursor.offset != rows:
                raise ValueError("Finite Grain group_layout requires the committed row offset in epoch zero.")
        elif rows % unit or rows < cursor.step * unit or (not cursor.epoch and cursor.offset != rows):
            raise ValueError("Grain group_layout conflicts with the committed row count.")
    if planner.get("full_row_tail") and (cursor.epoch or cursor.offset != rows or rows * data["size"] != tokens):
        raise ValueError("checkpoint.data.planner.full_row_tail conflicts with the committed row count.")
    longest = data["finite_budget"][1] if "finite_budget" in data else data["size"]
    if not rows <= tokens <= rows * longest:
        raise ValueError(
            "checkpoint.data.planner.cursor.last_row_id conflicts with trained tokens. Restore one snapshot."
        )
    if (fixed_capture or full_rows) and (
        cursor.epoch or cursor.offset != cursor.last_row_id + 1 or cursor.offset * data["size"] != tokens
    ):
        raise ValueError("checkpoint.data.planner.cursor conflicts with whole rows. Restore the original cursor.")
    return tokens


def _place(
    next_step: _Record,
    data: _Record,
    cursor: Cursor | None,
    target: int | None,
    committed: int | None,
    train: TrainConfig,
    dp: int,
    pending: list[str],
    *,
    pipeline_microbatches: int,
    captured: bool = False,
    balance_records: bool = False,
) -> tuple[_Grid | None, str | None]:
    from titaninfra.config.data import saved_packed_trace
    from titaninfra.data.elastic_plan import PackedRow, StepPlan
    from titaninfra.planning.inputs import place_grain_rows

    if "step" in next_step:
        step = _count(next_step["step"], "next_step.step", minimum=0)
        if cursor is not None and step != cursor.step:
            raise ValueError("next_step.step is stale. Supply the StepPlan at checkpoint.data.planner.cursor.step.")
    if not {"step", "rows"} <= next_step.keys():
        pending.append("Supply next_step.step and next_step.rows to check DP placement.")
        return None, None
    try:
        rows = tuple(PackedRow(**row) for row in next_step["rows"])
        plan = StepPlan(next_step["step"], rows)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("next_step.rows are invalid. Supply the original ordered PackedRow records.") from exc
    ledger = data.get("planner", {}).get("trained")
    layout = data.get("planner", {}).get("group_layout")
    final = "finite_budget" in data and plan.step + 1 == data["steps"]
    if layout and not final and len(rows) % math.prod(layout):
        raise ValueError("next_step.rows must contain complete groups under the saved group_layout.")
    for i, row in enumerate(rows, cursor.last_row_id + 1 if cursor else rows[0].row_id):
        if row.row_id != i or row.input_tokens > train.seq_len or ledger is not None and row.stream_id not in ledger:
            raise ValueError(
                "next_step.rows conflict with the Grain cursor, streams or train.seq_len. Replan the step."
            )
        if captured and (
            (train.grain_budget_policy == "exact" and row.input_tokens != train.seq_len)
            or row.loss_tokens != row.input_tokens
            or row.trajectories
            or row.visual_patches
        ):
            raise ValueError("next_step.rows must be fully supervised whole text rows. Replan the step.")
        if "finite_budget" in data and row.input_tokens > data["finite_budget"][1]:
            raise ValueError("next_step.rows exceed the longest row in checkpoint.data.finite_budget. Replan the step.")
        if "record_batch_size" in data and data["mode"] == "infinite" and row.visual_patches:
            raise ValueError("Fixed-step no_pack must keep nonvisual records.")
        if balance_records and not valid_record_cost(
            row.input_tokens, row.segment_squares, row.visual_patches, data.get("visual")
        ):
            raise ValueError("next_step.rows contain invalid attention or visual costs for the saved record layout.")
    for field in ("digest", "global_input_tokens", "global_loss_tokens", "global_trajectories"):
        if field not in next_step:
            pending.append(f"Supply next_step.{field} to verify the original StepPlan.")
        elif type(next_step[field]) is not type(getattr(plan, field)) or next_step[field] != getattr(plan, field):
            raise ValueError(f"next_step.{field} is stale. Supply dataclasses.asdict of the original StepPlan.")
    if target is not None and train.grain_budget_policy == "exact" and plan.global_input_tokens != target:
        raise ValueError("next_step.global_input_tokens conflicts with the logical budget. Replan the step.")
    if cursor is None or target is None:
        pending.append("Supply the saved cursor and target before binding next_step placement.")
        return None, plan.digest
    if committed is not None:
        prior_rows = cursor.last_row_id + 1
        _budget(data, target, cursor.step + 1, committed + plan.global_input_tokens, rows=prior_rows + len(rows))
        if layout and "finite_budget" in data:
            from .inputs import finite_group_prefix_matches

            if not finite_group_prefix_matches(
                [row.input_tokens for row in rows], math.prod(layout), prior_rows=prior_rows,
                prior_tokens=committed, step=cursor.step + 1, total_rows=data["planner"]["finite_rows"],
                total=data["finite_budget"][0], steps=data["steps"],
            ):
                raise ValueError("next_step.rows violate nearest complete group rounding. Use the saved cursor.")
        elif layout:
            from .inputs import group_prefix_matches

            deficit = cursor.step * target - committed
            if not group_prefix_matches(
                [row.input_tokens for row in rows], math.prod(layout),
                prior_deficit=deficit, overshoot=plan.global_input_tokens - target - deficit,
            ):
                raise ValueError("next_step.rows violate nearest complete group rounding. Use the saved cursor.")
    trace = saved_packed_trace(data)
    if (trace or data.get("planner", {}).get("full_row_tail")) and any(
        row.input_tokens != train.seq_len or row.loss_tokens != train.seq_len
        or row.trajectories or row.visual_patches for row in rows
    ):
        raise ValueError("Grain packed_trace and full_row_tail require fully supervised complete text rows.")
    records = data.get("record_batch_size")
    grid = place_grain_rows(
        plan,
        dp=dp,
        local_batch_size=train.local_batch_size,
        pipeline_microbatches=pipeline_microbatches,
        record_batch_size=records,
        record_trajectories=int(data["weighted"]) if records is not None else 1,
        repeating=records is not None and data["mode"] == "infinite",
        packed_trace=trace,
        balance_records=balance_records,
    )
    return grid, plan.digest


def _check_schedule_field(field: str, saved: object, expected: object) -> None:
    # Python equality treats False and 0 as the same optimizer flag.
    if _digest(saved) != _digest(expected):
        raise ValueError(f"checkpoint.info.schedule.{field} conflicts with the recipe. Restore the saved settings.")


def _check_scheduler(saved: _Record, train: TrainConfig, main_steps: int | None, pending: list[str]) -> None:
    from titaninfra.config.train import resolve_lr_schedule

    expected = resolve_lr_schedule(train, main_steps=main_steps)
    if "warmup_steps" in saved:
        _count(saved["warmup_steps"], "checkpoint.info.schedule.scheduler.warmup_steps", minimum=0)
    if main_steps is None and train.scheduler.warmup_ratio is None:
        expected["warmup_steps"] = train.scheduler.warmup_steps
    for field, value in expected.items():
        if field == "warmup_steps" and main_steps is None and train.scheduler.warmup_ratio is not None:
            pending.append("Supply checkpoint.info.schedule.end to verify the resolved warmup ratio.")
        elif field in saved:
            _check_schedule_field(f"scheduler.{field}", saved[field], value)
    if "total_steps" in saved:
        _check_schedule_field("scheduler.total_steps", saved["total_steps"], None)
    if not expected.keys() <= saved.keys():
        pending.append("Supply checkpoint.info.schedule.scheduler with all resolved schedule fields.")


def _cursor_mix_unit(data: _Record, planner: _Record, path: str) -> str | None:
    """Missing units mean row in a sealed v3 cursor, but are unknown in partial summaries."""
    sealed = data.get("version") == 3 and "checksum" in data
    unit = None
    for source, field in ((data, path), (planner, f"{path}.planner")):
        if not sealed and "mix_unit" not in source:
            continue
        saved = source.get("mix_unit", "row")
        if saved not in ("row", "input_tokens", "loss_tokens"):
            raise ValueError(f"Invalid {field}.mix_unit={saved!r}")
        if unit is not None and saved != unit:
            raise ValueError(f"{path}.mix_unit conflicts with {field}.mix_unit. Supply one Grain cursor.")
        unit = saved
    return unit


def _check_schedule(
    schedule: _Record,
    train: TrainConfig,
    end: int | None,
    calibration: int,
    pending: list[str],
    *,
    cursor_unit: str | None = None,
) -> int | None:
    """Reject conflicts visible in a decoded header before allocating the training mesh."""
    from titaninfra.config._grain_schedule import execution_settings, layer_rates, schedule_recipe

    if "end" in schedule:
        saved_end = _count(schedule["end"], "checkpoint.info.schedule.end", minimum=calibration + 1)
        if end is not None:
            _check_schedule_field("end", saved_end, end)
        end = saved_end
    if "calibration" in schedule:
        _check_schedule_field("calibration", schedule["calibration"], calibration)
    if "recipe" in schedule:
        _check_schedule_field("recipe", schedule["recipe"], schedule_recipe(train))

    complete = {"end", "calibration", "scheduler", "recipe"} <= schedule.keys()
    if not complete:
        pending.append("Supply the full checkpoint.info.schedule to verify the training recipe and active flags.")
    settings = execution_settings(train) | layer_rates(train)
    if complete or "mix_unit" in schedule:
        saved_unit = schedule.get("mix_unit", "row")
        if saved_unit not in ("row", "input_tokens", "loss_tokens"):
            raise ValueError(f"Invalid checkpoint.info.schedule.mix_unit={saved_unit!r}")
        if cursor_unit is not None and saved_unit != cursor_unit:
            raise ValueError("checkpoint.info.schedule.mix_unit conflicts with the saved Grain cursor mix_unit.")
        if train.mix_unit is not None and train.mix_unit != saved_unit:
            raise ValueError(
                f"train.mix_unit={train.mix_unit!r} conflicts with checkpoint.info.schedule.mix_unit={saved_unit!r}. "
                "Start with a fresh cursor to switch units."
            )
    for field in ("deterministic_training", "grain_trim_alignment", "layer_lr_overrides", "builtin_mtp_lr"):
        if field in schedule or complete and field in settings:
            if field not in settings:
                raise ValueError(f"checkpoint.info.schedule.{field} is missing from the requested training settings.")
            _check_schedule_field(field, schedule.get(field), settings[field])

    if "scheduler" in schedule:
        saved = _record(schedule["scheduler"], "checkpoint.info.schedule.scheduler")
        main_steps = end - calibration if end is not None else None
        _check_scheduler(saved, train, main_steps, pending)
    return end


def _check_parallel_schedule(
    info: _Record, schedule: _Record, model: ModelConfig, saved_dp: int | None, pending: list[str]
) -> None:
    """Leave historical DP and CP seals intact. Verify stage ownership against the decoder at launch."""
    parallel = model.tp > 1 or model.pp > 1
    if "model_parallel" not in schedule:
        if parallel:
            if {"end", "calibration", "scheduler", "recipe"} <= schedule.keys():
                raise ValueError("checkpoint.info.schedule.model_parallel is required for TP or PP recovery.")
            pending.append("Supply checkpoint.info.schedule.model_parallel to verify TP and PP ownership.")
        return
    if not parallel:
        raise ValueError("checkpoint.info.schedule.model_parallel requires the saved TP or PP layout.")
    layout = _record(schedule["model_parallel"], "checkpoint.info.schedule.model_parallel")
    for key in ("tp", "pp", "cp", "num_pp_microbatches", "pipeline_parallel_schedule", "enable_sequence_parallel"):
        _check_schedule_field(f"model_parallel.{key}", layout.get(key), getattr(model, key))
    world = info.get("world_size")
    if saved_dp is not None and world is not None and world != saved_dp * model.tp * model.cp * model.pp:
        raise ValueError("checkpoint.info.world_size conflicts with the saved model_parallel and DP dimensions.")
    stages = layout.get("stages")
    if not (
        set(layout) == {
            "tp", "pp", "cp", "num_pp_microbatches", "pipeline_parallel_schedule", "enable_sequence_parallel", "stages",
        }
        and isinstance(stages, (list, tuple)) and len(stages) == model.pp
        and all(isinstance(parts, (list, tuple)) and parts and len(parts) == len(stages[0]) for parts in stages)
        and all(
            isinstance(names, (list, tuple)) and names
            and all(isinstance(name, str) and name for name in names)
            and list(names) == sorted(set(names))
            for parts in stages for names in parts
        )
    ):
        raise ValueError("checkpoint.info.schedule.model_parallel.stages requires ordered per-rank parameter names.")
    owners = [name for parts in stages for names in parts for name in names]
    if len(owners) != len(set(owners)):
        raise ValueError("checkpoint.info.schedule.model_parallel.stages repeats a parameter across stages.")
    pending.append("Verify saved stage parameter ownership against the decoder partitions at launch.")


def _check_draft_only(info: _Record, schedule: _Record, model: ModelConfig, train: TrainConfig, dp: int) -> None:
    """Check a sealed private continuation before interpreting any target optimizer layout."""
    from titaninfra.config import AdamWConfig, DistMuonConfig
    from titaninfra.config._mtp_layout import detached_draft
    from titaninfra.speculative.binding import bind_draft_optimizer

    request = train.speculative
    if (
        request is None or not detached_draft(model) or not isinstance(train.optimizer, (AdamWConfig, DistMuonConfig))
        or model.lora is not None or train.vision_training is not None
    ):
        raise ValueError("Grain draft_only requires the original detached decoder and private optimizer.")
    mesh = _record(info.get("source_mesh"), "checkpoint.info.source_mesh")
    if (
        _count(info.get("dp"), "checkpoint.info.dp") != dp
        or _count(info.get("world_size", dp), "checkpoint.info.world_size") != dp
        or (model.tp, model.pp, model.cp) != (1, 1, 1)
        or mesh["dp_replicate"] != model.dp_replicate
        or model.dp_shard not in (-1, mesh["dp_shard"])
        or mesh["ep"] != model.ep
        or _count(schedule.get("expert_parallel_degree", model.ep), "schedule.expert_parallel_degree") != model.ep
    ):
        raise ValueError("Grain draft_only requires the original source_mesh, DP and EP degrees.")
    # No historical draft-only runs predate optimizer selection. An AdamW
    # digest cannot override an explicit DistMuon request on this path.
    binding = bind_draft_optimizer(request, train.optimizer)
    _check_schedule_field("inkling2_mtp", schedule["inkling2_mtp"], binding.recipe_sha256)
    step = _count(info.get("step"), "checkpoint.info.step")
    if (
        _count(info.get("policy_version"), "checkpoint.info.policy_version", minimum=0) != 0
        or _count(info.get("draft_version"), "checkpoint.info.draft_version", minimum=0) > step
    ):
        raise ValueError("Grain draft_only requires policy_version=0 and draft_version within consumed steps.")
    contract = info.get("contract")
    if not isinstance(contract, (list, tuple)) or len(contract) != 2:
        raise ValueError("Grain draft_only requires the frozen target parameter contract.")
    layout = _record(contract[0], "checkpoint.info.contract[0]")
    owners = set()
    for entry in layout.values():
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ValueError("Grain draft_only requires the frozen target parameter layout.")
        owner = entry[0]
        if owner is not None:
            if not isinstance(owner, str) or owner not in layout:
                raise ValueError("Grain draft_only has an unknown parameter owner.")
            owners.add(owner)
    frozen = info.get("frozen")
    if (
        info.get("params") not in (set(), [], ())
        or contract[1] != {}
        or not owners
        or not isinstance(frozen, (set, list, tuple))
        or not all(isinstance(key, str) for key in frozen)
        or set(frozen) != owners
        or "idle_encoders" in info
        or info.get("lr") != {}
        or info.get("phase") != {"lr": {}, "next_lr": {}, "metrics": {}}
    ):
        raise ValueError("Grain draft_only requires a fully frozen target without optimizer or scheduler state.")


def _source_dp(info: _Record, model: ModelConfig, train: TrainConfig, dp: int, pending: list[str]) -> int | None:
    from titaninfra.config._dist_muon import resolve_dist_muon, saved_matrix_layout
    from titaninfra.config._grain_inputs import grain_inputs
    from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS

    saved = _count(info["dp"], "checkpoint.info.dp") if "dp" in info else None
    if "source_mesh" in info:
        mesh = _record(info["source_mesh"], "checkpoint.info.source_mesh")
        if mesh.keys() != {"dp_replicate", "dp_shard", "ep"}:
            raise ValueError("checkpoint.info.source_mesh must contain dp_replicate, dp_shard and ep.")
        for key, value in mesh.items():
            _count(value, f"checkpoint.info.source_mesh.{key}")
        product = mesh["dp_replicate"] * mesh["dp_shard"]
        if saved is not None and saved != product:
            raise ValueError("checkpoint.info.dp conflicts with source_mesh. Restore the original trainer mesh.")
        saved = product
    if saved is None:
        pending.append("Supply checkpoint.info.dp to check optimizer compatibility across a DP resize.")
    elif "world_size" in info and _count(info["world_size"], "checkpoint.info.world_size") % saved:
        raise ValueError("checkpoint.info.dp must divide checkpoint.info.world_size. Check the saved trainer mesh.")
    schedule = _record(info.get("schedule", {}), "checkpoint.info.schedule")
    if "schedule" in info:
        if ("varlen_padding" in schedule or getattr(model, "attn_backend", None) == "varlen") and (
            schedule.get("varlen_padding") != "row_suffix" or model.attn_backend != "varlen"
        ):
            raise ValueError("Grain checkpoint Varlen padding layout changed. Restore the saved attention layout.")
        coefficient = schedule.get("moe_aux_loss_coeff")
        if (
            ("moe_aux_loss_coeff" in schedule and (type(coefficient) is not float or not coefficient > 0))
            or coefficient != (getattr(model, "moe_aux_loss_coeff", None) or None)
        ):
            raise ValueError("Grain checkpoint model.moe_aux_loss_coeff changed. Restore the saved objective.")
    offline = draft_target_pin(schedule) is not None
    if offline != getattr(train.speculative, "draft_only", False) or (
        not offline and ("draft_version" in info or "policy_version" in info)
    ):
        raise ValueError("Grain draft_only ownership differs from the checkpoint. Restore the original training mode.")
    if offline:
        _check_draft_only(info, schedule, model, train, dp)
        return saved
    optimizer = train.optimizer
    if saved is not None and optimizer.name == "MuonAdamW" and not optimizer.muon_gather_mode:
        from titaninfra.config._dist_muon import validate_shard_local_muon_resume

        validate_shard_local_muon_resume(
            saved_dp=saved,
            dp=dp,
            saved_shard=info.get("source_mesh", {}).get("dp_shard"),
            shard=dp // model.dp_replicate,
        )
        if "source_mesh" not in info:
            pending.append("Legacy DP alone cannot verify the shard-local Muon matrix boundaries.")
    _check_parallel_schedule(info, schedule, model, saved, pending)
    complete = {"end", "calibration", "scheduler", "recipe"} <= schedule.keys()
    dist_muon = (
        resolve_dist_muon(
            train, model, dp_shard=dp // model.dp_replicate, saved_matrix_layout=saved_matrix_layout(info)
        )
        if optimizer.name == "DistMuon"
        else None
    )
    # The original Loop Grain loader did not write the generic MoE EP flag.
    # This applies to its AdamW seals as well as its separate Mini DistMuon header.
    legacy_loop = grain_inputs(model).loop_shape is not None
    if "expert_parallel_degree" in schedule:
        ep = _count(schedule["expert_parallel_degree"], "checkpoint.info.schedule.expert_parallel_degree")
        if ep != model.ep or "source_mesh" in info and ep != info["source_mesh"]["ep"]:
            raise ValueError(
                "checkpoint.info.schedule.expert_parallel_degree conflicts with model.ep. Keep the saved EP."
            )
    elif not legacy_loop and (
        ("source_mesh" in info and info["source_mesh"]["ep"] != model.ep) or (complete and model.ep != 1)
    ):
        # Generic Grain MoE writes this field only when EP > 1. Mini has
        # a separate optimizer contract and does not use the generic flag.
        raise ValueError("checkpoint.info.schedule.expert_parallel_degree conflicts with model.ep. Keep the saved EP.")
    kimi = dist_muon is not None and dist_muon.layout == "kimi_vl"
    matrix = dist_muon is not None and dist_muon.layout in MATRIX_DIST_MUON_KEYS
    if "matrix_dist_muon" in schedule or matrix:
        if not matrix or {"mini_dist_muon", "kimi_vl_dist_muon"}.intersection(schedule):
            raise ValueError(
                "checkpoint.info.schedule.matrix_dist_muon requires the same optimizer and layout. "
                "Load weights only in a new run to change optimizers."
            )
        _check_matrix_optimizer(info, schedule, model, train, saved, dp, pending, dist_muon, complete=complete)
    elif "kimi_vl_dist_muon" in schedule or kimi:
        from titaninfra.config._dist_muon import kimi_vl_dist_muon_recipe

        if "mini_dist_muon" in schedule or not kimi:
            raise ValueError("checkpoint.info.schedule.kimi_vl_dist_muon requires Kimi-VL DistMuon Grain training.")
        expected_mesh = {"dp_replicate": 2, "dp_shard": 2, "ep": 2}
        if (
            dp != 4
            or saved not in (None, dp)
            or info.get("world_size", dp) != dp
            or ("source_mesh" in info and info["source_mesh"] != expected_mesh)
        ):
            raise ValueError("Kimi-VL DistMuon requires the original HSDP 2x2 EP2 source_mesh.")
        if complete or "kimi_vl_dist_muon" in schedule:
            if "dp" not in info or "source_mesh" not in info or "expert_parallel_degree" not in schedule:
                raise ValueError("Kimi-VL DistMuon requires saved dp, source_mesh and expert_parallel_degree.")
            _check_schedule_field(
                "kimi_vl_dist_muon", schedule.get("kimi_vl_dist_muon"), kimi_vl_dist_muon_recipe(train)
            )
        else:
            pending.append("Supply checkpoint.info.source_mesh and schedule.kimi_vl_dist_muon to verify Kimi-VL.")
    elif "mini_dist_muon" in schedule or (dist_muon is not None and dist_muon.layout == "loop"):
        if dist_muon is None or dist_muon.layout != "loop":
            raise ValueError("checkpoint.info.schedule.mini_dist_muon requires Mini DistMuon Grain training.")
        if complete and "mini_dist_muon" not in schedule:
            raise ValueError("checkpoint.info.schedule lacks Mini DistMuon state. Restore the matching optimizer.")
        # Missing optimizer details cannot override a known source topology.
        mini = _record(schedule.get("mini_dist_muon", {}), "checkpoint.info.schedule.mini_dist_muon")
        _check_mini_optimizer(info, mini, model, train, saved, dp, pending, dist_muon, complete=complete)
    return saved


def _check_matrix_optimizer(
    info: _Record,
    schedule: _Record,
    model: ModelConfig,
    train: TrainConfig,
    saved: int | None,
    dp: int,
    pending: list[str],
    dist_muon: ResolvedDistMuon,
    *,
    complete: bool,
) -> None:
    from titaninfra.config._optimizer_manifest import matrix_dist_muon_recipe

    mesh = {"dp_replicate": model.dp_replicate, "dp_shard": dp // model.dp_replicate, "ep": model.ep}
    if (
        saved not in (None, dp)
        or info.get("world_size", dp) != dp
        or info.get("source_mesh", mesh) != mesh
    ):
        raise ValueError("Matrix DistMuon requires the original checkpoint.info.source_mesh and trainer DP.")
    if "matrix_dist_muon" in schedule:
        _check_schedule_field(
            "matrix_dist_muon", schedule["matrix_dist_muon"], matrix_dist_muon_recipe(train, dist_muon, model)
        )
    if "matrix_dist_muon" not in schedule or "source_mesh" not in info or "dp" not in info:
        if complete:
            raise ValueError(
                "Matrix DistMuon requires checkpoint.info.schedule.matrix_dist_muon, dp and source_mesh. "
                "Load weights only in a new run to change optimizers."
            )
        pending.append("Supply checkpoint.info.schedule.matrix_dist_muon, dp and source_mesh to verify the layout.")
    pending.append("Verify the saved matrix group digest against live parameter ownership before loading DCP.")


def _check_mini_optimizer(
    info: _Record,
    mini: _Record,
    model: ModelConfig,
    train: TrainConfig,
    saved: int | None,
    dp: int,
    pending: list[str],
    dist_muon: ResolvedDistMuon,
    *,
    complete: bool,
) -> None:
    from titaninfra.config._dist_muon import mini_dist_muon_layout, muon_recipe

    shard, remainder = divmod(dp, model.dp_replicate)
    layout = mini_dist_muon_layout(model.dp_replicate, shard, model.ep)
    # The two full-matrix layouts have the same total DP. Only the original
    # EP4 layout predates source_mesh. AdamW has a separate resize contract.
    if (
        remainder
        or layout is None
        or saved not in (None, dp)
        or ("world_size" in info and _count(info["world_size"], "checkpoint.info.world_size") != dp)
        or ("layout" in mini and mini["layout"] != layout)
        or ("source_mesh" in info and mini_dist_muon_layout(**info["source_mesh"]) != layout)
    ):
        raise ValueError(
            "checkpoint.info.schedule.mini_dist_muon.layout conflicts with the trainer mesh. "
            "Keep the original EP4 2x4 or EP8 1x8 layout."
        )
    if "source_mesh" not in info and mini.get("layout") == mini_dist_muon_layout(1, 8, 8):
        raise ValueError("checkpoint.info.source_mesh is required for the Mini DistMuon EP8 layout.")
    if "compile_ns" in mini and mini["compile_ns"] is not dist_muon.compile_ns:
        raise ValueError("Keep train.optimizer.dist_muon_compile_ns from checkpoint.info.schedule.mini_dist_muon.")

    # Headers for the original implementation omit ns_backend. Missing
    # fields in partial offline metadata never identify a different backend.
    header_complete = {"layout", "compile_ns", "muon"} <= mini.keys()
    if "ns_backend" in mini or header_complete:
        if mini.get("ns_backend", "titaninfra") != dist_muon.ns_backend:
            raise ValueError("Keep train.optimizer.dist_muon_ns_backend from checkpoint.info.schedule.mini_dist_muon.")
    muon = _record(mini.get("muon", {}), "checkpoint.info.schedule.mini_dist_muon.muon")
    if "ns_backend" in mini and (
        mini["ns_backend"] != "torchtitan"
        or mini.get("compile_ns") is not False
        or muon.get("muon_ns_dtype") != "bf16"
        or "source_mesh" not in info
    ):
        raise ValueError("Mini DistMuon ns_backend requires a source_mesh and the eager BF16 TorchTitan header.")
    expected = muon_recipe(train)
    expected["muon_include_router"] = dist_muon.include_router
    for key, value in muon.items():
        if key not in expected or type(value) is not type(expected[key]) or value != expected[key]:
            raise ValueError(f"checkpoint.info.schedule.mini_dist_muon.muon conflicts with train.optimizer.{key}.")
    if not header_complete or muon.keys() != expected.keys():
        if complete:
            raise ValueError("checkpoint.info.schedule.mini_dist_muon is incomplete. Restore the matching optimizer.")
        pending.append("Supply the complete checkpoint.info.schedule.mini_dist_muon to verify the optimizer settings.")


def plan_recovery(
    model: ModelConfig,
    train: TrainConfig,
    *,
    dp: int,
    checkpoint: Mapping[str, object] | None,
    next_step: Mapping[str, object] | None = None,
    streams: list[StreamConfig] | None = None,
) -> RecoveryPlan:
    """Check Grain v3 metadata against one proposed allocation.

    Accept the decoded data_plan, its loader state_dict, the DCP dataloader,
    train_state and lr_scheduler mapping, or the data and info fields of a
    Grain Selection. Binary grain.snapshot is never unpickled. For a physical
    placement pass dataclasses.asdict(StepPlan) from the next planner advance.
    The snapshot itself contains no such rows. Live source replay, DCP seals
    and tensor state checks remain mandatory at launch.
    """
    from titaninfra.config._dist_muon import saved_matrix_layout
    from titaninfra.config._execution import grain_graph_schedule, resolve_execution, uses_grain_graph
    from titaninfra.config.data import check_grain_mix_cursor, saved_packed_trace, saved_preload_v2
    from titaninfra.planning.inputs import plan_inputs, saved_record_pairs

    check_grain_policy({"grain_end_policy": train.grain_end_policy})
    if not train.uses_grain:
        raise ValueError("checkpoint input planning requires train.data_loading='streaming'. Omit Grain metadata here.")
    _count(dp, "dp")
    source = _record(checkpoint if checkpoint is not None else {}, "checkpoint")
    check_grain_policy(source)
    if isinstance(recipe := source.get("config"), Mapping):
        check_grain_policy(recipe)
        if isinstance(saved_train := recipe.get("train"), Mapping):
            check_grain_policy(saved_train)
    if isinstance(saved_train := source.get("train"), Mapping):
        check_grain_policy(saved_train)
    if not source and next_step is None:
        if getattr(train.speculative, "draft_only", False):
            raise ValueError("Grain draft_only recovery requires a sealed checkpoint with the frozen target digest.")
        check_grain_mix_cursor(train, None)
        return RecoveryPlan(
            saved_target=None,
            pending=("Supply the Grain data_plan and DCP header to check the cursor, budget and DP placement.",),
        )
    pending: list[str] = []
    if "data" in source and "dataloader" in source:
        raise ValueError("Supply one checkpoint.data or checkpoint.dataloader to avoid mixing snapshots.")
    content = _record(source.get("data", source.get("dataloader", source)), "checkpoint.data")
    snapshot = _record(source.get("grain", {}), "checkpoint.grain").get("snapshot")
    info = _record(source.get("info", snapshot if isinstance(snapshot, Mapping) else {}), "checkpoint.info")
    check_grain_policy(info)
    if isinstance(schedule := info.get("schedule"), Mapping):
        check_grain_policy(schedule)
    saved_dp = _source_dp(info, model, train, dp, pending)
    draft_target = info.get("schedule", {}).get("draft_target_sha256")
    if draft_target is not None and any(
        str(key).partition(".")[0] in ("optimizer", "lr_scheduler") for key in source
    ):
        raise ValueError("Grain draft_only checkpoints cannot contain target optimizer or lr_scheduler state.")
    calibration = getattr(train.moe_bias_schedule, "calibration_steps", 0)
    if "calibration" in info and _count(info["calibration"], "checkpoint.info.calibration", minimum=0) != calibration:
        raise ValueError("checkpoint.info.calibration conflicts with train.moe_bias_schedule. Keep calibration_steps.")

    phased = "main" in content or "calibration" in content
    if phased:
        check_grain_policy(content)
    if ("planner" in content or "data_plan" in content or phased) and phased != train.grain_phased:
        raise ValueError("checkpoint.data phase layout conflicts with train.grain_phased. Restore the saved schedule.")
    data = _decode(content.get("main", {}) if phased else content)
    horizon = train.steps if "steps" in train.model_fields_set else None
    planner, cursor = _snapshot(data, train, train.grain_end_policy, horizon, pending)
    paired = saved_record_pairs(info, model, train)
    if paired and (
        "record_batch_size" not in data or data.get("mode") != "strict" or data.get("weighted") is not True
    ):
        raise ValueError("checkpoint.info.record_layout requires a finite supervised record cursor.")
    if "group_layout" in planner:
        finite = "finite_budget" in data
        if (
            info.get("auto", finite) is not finite or finite and horizon is not None
            or model.num_pp_microbatches != planner["group_layout"][2]
        ):
            raise ValueError("Grain group_layout requires the saved steps policy and pipeline microbatch layout.")
    if "record_batch_size" in data:
        from titaninfra.planning.inputs import validate_record_geometry

        if data["mode"] == "infinite":
            if (
                horizon is None or train.global_batch_size != data["record_batch_size"]
                or info.get("auto", False) is not False or train.mtp is not None
            ):
                raise ValueError("Fixed-step no_pack requires explicit steps, the saved global_batch_size and no MTP.")
        elif horizon is not None or train.global_batch_size != data["record_batch_size"]:
            raise ValueError(
                "Record recovery requires automatic steps and train.global_batch_size equal to the saved "
                "record_batch_size. Omit train.steps and restore the explicit batch size."
            )
        elif info.get("auto", True) is not True:
            raise ValueError("Finite record batches require automatic steps.")
        if calibration or model.pp != 1 or model.num_pp_microbatches != 1:
            raise ValueError("checkpoint.data.record_batch_size requires PP1 and no calibration.")
        # Only pairs-v1 fixes the source microbatch width. Legacy headers do not record it.
        saved_width = train.local_batch_size if paired else 1
        if saved_dp is not None and data["record_batch_size"] % (saved_dp * saved_width):
            wave = f"checkpoint.info.dp × {saved_width}" if paired else "checkpoint.info.dp"
            raise ValueError(f"{wave} must divide checkpoint.data.record_batch_size.")
        validate_record_geometry(
            data["record_batch_size"],
            dp=dp,
            local_batch_size=train.local_batch_size,
            repeating=data["mode"] == "infinite",
        )
    # The schedule and recipe bind the main phase, even during calibration.
    main_path = "checkpoint.data.main" if phased else "checkpoint.data"
    main_unit = _cursor_mix_unit(data, planner, main_path)
    row_sampler = saved_preload_v2(data, planner)
    if row_sampler and (phased or saved_dp != 1 or dp != 1):
        raise ValueError("Grain preload_v2 needs its original single-rank, single-phase replay.")
    trace = saved_packed_trace(data)
    if row_sampler and planner.get("text_admission") and trace is None:
        raise ValueError("Grain full_sample preload_v2 requires its original packed_trace.")
    if trace is not None:
        if (
            phased
            or saved_dp != 1
            or dp != 1
            or train.local_batch_size != 1
            or train.shuffle
            or model.pp != 1
            or model.tp != 1
            or model.cp != 1
        ):
            raise ValueError("Grain packed_trace requires its original single-rank sequential placement.")
        sources = data.get("streams")
        if row_sampler or main_unit in ("input_tokens", "loss_tokens"):
            counts = _record(planner.get("trained"), "checkpoint.data.planner.trained")
            if (
                data.get("mix_unit", "row") != main_unit
                or planner.get("mix_unit", "row") != main_unit
                or not isinstance(sources, (tuple, list))
                or len(sources) < 2
                or len(counts) != len(sources)
                or data.get("mode") != "strict"
                or data.get("budget_policy", "exact") != "exact"
                or data.get("weighted") is not False
                or not {"size", "steps"} <= data.keys()
                or not {"target", "cursor"} <= planner.keys()
            ):
                raise ValueError("Grain mixed packed_trace requires the original per-stream token counts.")
            if row_sampler and (
                planner.get("text_admission") != "full_sample-v1"
                or cursor is None
                or _count(planner["target"], "checkpoint.data.planner.target") % train.seq_len
                or calibration
                or info.get("auto", False) is not False
                or info.get("world_size", 1) != 1
                or model.dp_replicate != 1
                or model.ep != 1
                or model.num_pp_microbatches != 1
                or train.mtp is not None
                or data.get("terminal") is not None
                or "finite_budget" in data
            ):
                raise ValueError("Grain preload_v2 packed_trace requires its original full_sample row layout.")
        elif isinstance(sources, (tuple, list)) and len(sources) > 1:
            raise ValueError("Grain mixed row packed_trace requires its original preload_v2 sampler.")
    check_grain_mix_cursor(train, main_unit)
    if main_unit is not None and train.mix_unit is not None and train.mix_unit != main_unit:
        raise ValueError(
            f"train.mix_unit={train.mix_unit!r} conflicts with {main_path}.mix_unit={main_unit!r}. "
            "Start with a fresh cursor to switch units."
        )
    key = planner.get("key")
    end = data["steps"] + calibration if "steps" in data else None
    target = _count(planner["target"], "checkpoint.data.planner.target") if "target" in planner else None
    step = planner.get("cursor", {}).get("step")
    plan_hash = _digest(data) if "checksum" in data else None
    if phased:
        prefix = _decode(content.get("calibration", {}))
        before, previous = _snapshot(prefix, train, "infinite", calibration, pending)
        if _cursor_mix_unit(prefix, before, "checkpoint.data.calibration") not in (None, "row"):
            raise ValueError("checkpoint.data.calibration.mix_unit must preserve row sampling.")
        if "target" in before:
            prefix_target = _count(before["target"], "checkpoint.data.calibration.planner.target")
            if target is not None and prefix_target != target:
                raise ValueError(
                    "checkpoint.data calibration and main targets differ. Supply phases from the same run."
                )
        if "target" not in before or target is None:
            pending.append("Supply checkpoint.data calibration and main targets to check the phase budget.")
        if "key" in before and before["key"] == key:
            raise ValueError("checkpoint.data calibration and main planner keys must identify distinct phases.")
        key = _digest([before["key"], key]) if "key" in before and key else None
        plan_hash = {"calibration": _digest(prefix), "main": plan_hash} if "checksum" in prefix and plan_hash else None
        if cursor and previous:
            step = cursor.step + previous.step
            if previous.step != min(step, calibration):
                raise ValueError(
                    "checkpoint.data phase cursors disagree. Supply consecutive calibration and main phases."
                )
            if previous.step < calibration:
                if target is not None:
                    _progress(data, planner, cursor, target, pending)
                data, planner, cursor = prefix, before, previous
            elif target is not None:
                _progress(prefix, before, previous, target, pending)
        else:
            step = cursor = None
    if "plan" in info and plan_hash is not None and plan_hash != info["plan"]:
        raise ValueError("checkpoint.info.plan hash mismatch. Use the matching checkpoint.data and info.")
    if "plan" not in info or plan_hash is None:
        pending.append("Supply checkpoint.info.plan and the complete data_plan to check the DCP plan hash.")
    for state, field, path in (
        (info, "step", "checkpoint.info.step"),
        (_record(source.get("train_state", {}), "checkpoint.train_state"), "step", "checkpoint.train_state.step"),
        (
            _record(source.get("lr_scheduler", {}), "checkpoint.lr_scheduler"),
            "last_epoch",
            "checkpoint.lr_scheduler.last_epoch",
        ),
    ):
        if field in state:
            observed = _count(state[field], path)
            if step is not None and observed != step:
                raise ValueError(f"{path} conflicts with the committed step. Use a single DCP checkpoint.")
            step = observed
    if "end" in info:
        saved_end = _count(info["end"], "checkpoint.info.end", minimum=calibration + 1)
        if horizon is not None and saved_end != horizon + calibration:
            raise ValueError("checkpoint.info.end conflicts with train.steps and calibration_steps.")
        if end is not None and saved_end != end:
            raise ValueError(
                "checkpoint.info.end conflicts with the saved schedule. Restore the same training horizon."
            )
        end = saved_end
    if end is None and horizon is not None:
        end = horizon + calibration
    execution = None
    if "schedule" in info:
        end = _check_schedule(info["schedule"], train, end, calibration, pending, cursor_unit=main_unit)
        if "text_input" in info["schedule"]:
            from titaninfra.config._grain_schedule import text_input_binding

            saved = _record(info["schedule"]["text_input"], "checkpoint.info.schedule.text_input")
            tokenizer = saved.get("tokenizer")
            if not isinstance(tokenizer, str) or not train.tokenizer_path:
                raise ValueError("checkpoint.info.schedule.text_input requires the original tokenizer_path")
            _check_schedule_field("text_input", saved, text_input_binding(model, tokenizer))
            pending.append("Verify the alternate text tokenizer and original stream identities at Grain startup.")
        if "dense_freeze" in info["schedule"] or train.freeze_params:
            from titaninfra.config._grain import supports_grain_adamw_freeze

            if supports_grain_adamw_freeze(model, train):
                _check_schedule_field("dense_freeze", info["schedule"].get("dense_freeze"), list(train.freeze_params))
            elif "dense_freeze" in info["schedule"]:
                raise ValueError("checkpoint.info.schedule.dense_freeze requires the original train.freeze_params")
        execution = resolve_execution(train, model, saved_schedule=info["schedule"])
        if not execution.disable_accelerator_graphs:
            if saved_dp not in (None, dp):
                raise ValueError("checkpoint.info.schedule.accelerator_graph requires the original DP layout")
            if target is None:
                pending.append("Supply the saved token target to verify the accelerator_graph layout.")
            else:
                requested = grain_graph_schedule(train, model, dp=dp, target=target, execution=execution)
                _check_schedule_field(
                    "accelerator_graph", info["schedule"]["accelerator_graph"], requested["accelerator_graph"]
                )
    else:
        pending.append("Supply checkpoint.info.schedule to check the saved optimizer and learning rate settings.")
    if "next" in info and (not isinstance(info["next"], str) or not re.fullmatch("[a-f0-9]{64}", info["next"])):
        raise ValueError("checkpoint.info.next must be the saved Grain SHA-256 digest.")
    receipt = source.get("receipt")
    if receipt is not None and (not isinstance(receipt, str) or not re.fullmatch("[a-f0-9]{64}", receipt)):
        raise ValueError("checkpoint.receipt must be the SHA-256 receipt from the selected Grain checkpoint.")
    if end is not None and step is not None and step > end:
        raise ValueError("checkpoint.data.planner.cursor.step exceeds the training horizon. Use an earlier checkpoint.")

    # Pre-marker infinite plans could commit a short final row at global EOF.
    # Rebinding the same text recipe must preserve its saved budget.
    bound = streams if not phased and checkpoint_rollover(data) != "legacy" else None
    if target is None:
        pending.append("Supply checkpoint.data.planner.target to preserve the saved Grain budget.")
    else:
        plan_inputs(model, train, dp=dp, saved_target=target, execution=execution, streams=bound)
    captured = uses_grain_graph(train, execution)
    if captured:
        check_grain_graph_data(data)
    full_rows = False
    if bound and train.exact_grain_loop:
        from titaninfra.config.data import grain_full_row_layout

        full_rows = grain_full_row_layout(bound, train.grain_end_policy, train.grain_budget_policy)
    committed = (
        _progress(data, planner, cursor, target, pending, captured=captured, full_rows=full_rows)
        if cursor and target is not None else None
    )
    if draft_target is not None:
        if (
            pending or not receipt or not info.get("run") or not info.get("next")
            or not {"end", "calibration"} <= info.keys() or calibration
        ):
            raise ValueError("Grain draft_only requires a sealed, complete single-phase checkpoint and receipt.")
        pending.append("Verify the frozen HF snapshot against draft_target_sha256 and the private decoder at launch.")
    grid = next_step_digest = None
    if end is not None and step == end:
        if next_step is not None:
            raise ValueError("next_step exceeds the saved horizon. Omit next_step for a completed checkpoint.")
        if "next" in info and "terminal" in data and info["next"] != _digest(["end", step, data["terminal"]]):
            raise ValueError("checkpoint.info.next conflicts with the terminal audit. Use the completed checkpoint.")
    elif next_step is not None:
        proposed = _record(next_step, "next_step")
        if not phased and step is not None and "step" in proposed and proposed["step"] != step:
            raise ValueError("next_step.step is stale. Supply the StepPlan at the committed checkpoint step.")
        grid, next_step_digest = _place(
            proposed,
            data,
            cursor,
            target,
            committed,
            train,
            dp,
            pending,
            pipeline_microbatches=model.num_pp_microbatches,
            captured=captured or full_rows,
            balance_records=paired,
        )
    else:
        pending.append(
            "Supply the saved cursor, target and next_step from the same Grain planner to check DP placement."
        )
    pending.append("Verify stream identity, cursor replay, realized row hashes and the full DCP state at launch.")
    return RecoveryPlan(
        saved_target=target,
        saved_dp=saved_dp,
        matrix_layout=saved_matrix_layout(info),
        graph_mode=execution.mode if execution is not None else None,
        draft_target_sha256=draft_target,
        step=step,
        cursor=(cursor.step, cursor.epoch, cursor.offset, cursor.last_row_id) if cursor else None,
        plan_key=key,
        row_indices=grid,
        pending=tuple(dict.fromkeys(pending)),
        receipt=receipt,
        run_hash=_digest(info["run"]) if "run" in info else None,
        data_hash=_digest(info.get("plan", plan_hash)) if "plan" in info or plan_hash is not None else None,
        next_hash=info.get("next"),
        next_step_digest=next_step_digest,
    )
