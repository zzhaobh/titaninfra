"""Inspect caller-supplied Grain metadata. No files, deserialization of pickles or worker setup."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, TrainConfig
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

    @classmethod
    def from_report(cls, raw: _Record) -> RecoveryPlan:
        """Restore the immutable projection without replaying the source."""
        values = dict(raw)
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


def _snapshot(
    data: _Record, train: TrainConfig, mode: str, steps: int | None, pending: list[str]
) -> tuple[_Record, Cursor | None]:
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
    if "finite_budget" in data:
        from titaninfra.planning.inputs import finite_steps

        budget = data["finite_budget"]
        if not isinstance(budget, (list, tuple)) or len(budget) != 2:
            raise ValueError("checkpoint.data.finite_budget needs the saved total and longest row length.")
        total, longest = (_count(x, "checkpoint.data.finite_budget") for x in budget)
        if mode != "strict" or train.grain_budget_policy != "cumulative" or longest > min(total, train.seq_len):
            raise ValueError("checkpoint.data.finite_budget needs cumulative strict mode and a valid longest row.")
        if "steps" in data and "target" in planner:
            target = _count(planner["target"], "checkpoint.data.planner.target")
            if finite_steps(total, longest, target) != data["steps"]:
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
    elif cursor and cursor.step:
        pending.append("Supply checkpoint.data.planner.anchor to check the previous committed transition.")
    return planner, cursor


def _budget(data: _Record, target: int, step: int, tokens: int) -> None:
    if data.get("budget_policy", "exact") == "exact":
        valid = tokens == step * target
    elif "finite_budget" in data:
        total, longest = data["finite_budget"]
        horizon = data["steps"]
        error = tokens * horizon - step * total
        valid = -longest * horizon <= 2 * error < longest * horizon and (
            tokens == total if step == horizon else tokens < total
        )
    else:
        valid = -data["size"] <= 2 * (tokens - step * target) < data["size"]
    if not valid:
        raise ValueError("Input tokens conflict with checkpoint.data.planner.target. Keep the saved logical budget.")


def _progress(data: _Record, planner: _Record, cursor: Cursor, target: int, pending: list[str]) -> int | None:
    if "trained" not in planner or "size" not in data or "steps" not in data:
        pending.append("Supply checkpoint.data.planner.trained, size and steps to reconcile the token ledger.")
        return None
    ledger = _record(planner["trained"], "checkpoint.data.planner.trained")
    tokens = 0
    for counts in ledger.values():
        if (
            not isinstance(counts, (list, tuple))
            or len(counts) != 3
            or any(type(x) is not int or x < 0 for x in counts)
            or max(counts[1:]) > counts[0]
        ):
            raise ValueError("checkpoint.data.planner.trained is invalid. Supply the original per-stream counts.")
        if data.get("mode") == "cycle" and (counts[0] % data["size"] or counts[1] != counts[0] or counts[2]):
            raise ValueError("checkpoint.data.planner.trained requires complete, fully supervised cycle text rows.")
        tokens += counts[0]
    _budget(data, target, cursor.step, tokens)
    rows = cursor.last_row_id + 1
    longest = data["finite_budget"][1] if "finite_budget" in data else data["size"]
    if not rows <= tokens <= rows * longest:
        raise ValueError(
            "checkpoint.data.planner.cursor.last_row_id conflicts with trained tokens. Restore one snapshot."
        )
    if data.get("mode") == "cycle" and (
        cursor.epoch or cursor.offset != cursor.last_row_id + 1 or cursor.offset * data["size"] != tokens
    ):
        raise ValueError("checkpoint.data.planner.cursor conflicts with cycle rows. Restore the original cursor.")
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
) -> tuple[_Grid | None, str | None]:
    from titaninfra.data.elastic_plan import PackedRow, StepPlan, place_rows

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
    for i, row in enumerate(rows, cursor.last_row_id + 1 if cursor else rows[0].row_id):
        if row.row_id != i or row.input_tokens > train.seq_len or ledger is not None and row.stream_id not in ledger:
            raise ValueError(
                "next_step.rows conflict with the Grain cursor, streams or train.seq_len. Replan the step."
            )
        if train.grain_end_policy == "cycle" and (
            row.input_tokens != train.seq_len
            or row.loss_tokens != row.input_tokens
            or row.trajectories
            or row.visual_patches
        ):
            raise ValueError("next_step.rows must be complete, fully supervised cycle text rows. Replan the step.")
        if "finite_budget" in data and row.input_tokens > data["finite_budget"][1]:
            raise ValueError("next_step.rows exceed the longest row in checkpoint.data.finite_budget. Replan the step.")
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
        _budget(data, target, cursor.step + 1, committed + plan.global_input_tokens)
    return place_rows(plan, dp=dp, local_batch_size=train.local_batch_size), plan.digest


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


def _check_schedule(
    schedule: _Record, train: TrainConfig, end: int | None, calibration: int, pending: list[str]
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
    for field in ("deterministic_training", "grain_trim_alignment", "layer_lr_overrides"):
        if field in schedule or complete and field in settings:
            if field not in settings:
                raise ValueError(f"checkpoint.info.schedule.{field} is missing from the requested training settings.")
            _check_schedule_field(field, schedule.get(field), settings[field])

    if "scheduler" in schedule:
        saved = _record(schedule["scheduler"], "checkpoint.info.schedule.scheduler")
        main_steps = end - calibration if end is not None else None
        _check_scheduler(saved, train, main_steps, pending)
    return end


def _source_dp(info: _Record, model: ModelConfig, train: TrainConfig, dp: int, pending: list[str]) -> int | None:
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
    schedule = _record(info.get("schedule", {}), "checkpoint.info.schedule")
    complete = {"end", "calibration", "scheduler", "recipe"} <= schedule.keys()
    if "expert_parallel_degree" in schedule:
        ep = _count(schedule["expert_parallel_degree"], "checkpoint.info.schedule.expert_parallel_degree")
        if ep != model.ep or "source_mesh" in info and ep != info["source_mesh"]["ep"]:
            raise ValueError(
                "checkpoint.info.schedule.expert_parallel_degree conflicts with model.ep. Keep the saved EP."
            )
    elif model.family != "inkling2_loop" and (
        ("source_mesh" in info and info["source_mesh"]["ep"] != model.ep) or (complete and model.ep != 1)
    ):
        # Generic Grain MoE writes this field only when EP > 1. Mini has
        # a separate optimizer contract and does not use the generic flag.
        raise ValueError("checkpoint.info.schedule.expert_parallel_degree conflicts with model.ep. Keep the saved EP.")
    if "mini_dist_muon" in schedule:
        mini = _record(schedule["mini_dist_muon"], "checkpoint.info.schedule.mini_dist_muon")
        _check_mini_optimizer(info, mini, model, train, saved, dp, pending)
    elif optimizer.name == "DistMuon" and optimizer.dist_muon_compile_ns is not None:
        if complete:
            raise ValueError("checkpoint.info.schedule lacks Mini DistMuon state. Restore the matching optimizer.")
        # Missing optimizer details cannot override a known source topology.
        _check_mini_optimizer(info, {}, model, train, saved, dp, pending)
    return saved


def _check_mini_optimizer(
    info: _Record,
    mini: _Record,
    model: ModelConfig,
    train: TrainConfig,
    saved: int | None,
    dp: int,
    pending: list[str],
) -> None:
    from titaninfra.config._dist_muon import mini_dist_muon_layout, muon_recipe

    optimizer = train.optimizer
    if model.name != "inkling2_loop/Mini" or optimizer.name != "DistMuon" or optimizer.dist_muon_compile_ns is None:
        raise ValueError("checkpoint.info.schedule.mini_dist_muon requires Mini DistMuon Grain training.")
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
    if "compile_ns" in mini and mini["compile_ns"] is not optimizer.dist_muon_compile_ns:
        raise ValueError("Keep train.optimizer.dist_muon_compile_ns from checkpoint.info.schedule.mini_dist_muon.")

    # Headers for the original implementation omit ns_backend. Missing
    # fields in partial offline metadata never identify a different backend.
    complete = {"layout", "compile_ns", "muon"} <= mini.keys()
    if "ns_backend" in mini or complete:
        if mini.get("ns_backend", "titaninfra") != (optimizer.dist_muon_ns_backend or "titaninfra"):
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
    for key, value in muon.items():
        if key not in expected or type(value) is not type(expected[key]) or value != expected[key]:
            raise ValueError(f"checkpoint.info.schedule.mini_dist_muon.muon conflicts with train.optimizer.{key}.")
    if not complete or muon.keys() != expected.keys():
        pending.append("Supply the complete checkpoint.info.schedule.mini_dist_muon to verify the optimizer settings.")


def plan_recovery(
    model: ModelConfig,
    train: TrainConfig,
    *,
    dp: int,
    checkpoint: Mapping[str, object] | None,
    next_step: Mapping[str, object] | None = None,
) -> RecoveryPlan:
    """Check Grain v3 metadata against one proposed allocation.

    Accept the decoded data_plan, its loader state_dict, the DCP dataloader,
    train_state and lr_scheduler mapping, or the data and info fields of a
    Grain Selection. Binary grain.snapshot is never unpickled. For a physical
    placement pass dataclasses.asdict(StepPlan) from the next planner advance.
    The snapshot itself contains no such rows. Live source replay, DCP seals
    and tensor state checks remain mandatory at launch.
    """
    from titaninfra.planning.inputs import plan_inputs

    if not train.uses_grain:
        raise ValueError("checkpoint input planning requires train.data_loading='streaming'. Omit Grain metadata here.")
    _count(dp, "dp")
    source = _record(checkpoint if checkpoint is not None else {}, "checkpoint")
    if not source and next_step is None:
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
    saved_dp = _source_dp(info, model, train, dp, pending)
    calibration = getattr(train.moe_bias_schedule, "calibration_steps", 0)
    if "calibration" in info and _count(info["calibration"], "checkpoint.info.calibration", minimum=0) != calibration:
        raise ValueError("checkpoint.info.calibration conflicts with train.moe_bias_schedule. Keep calibration_steps.")

    phased = "main" in content or "calibration" in content
    if ("planner" in content or "data_plan" in content or phased) and phased != train.grain_phased:
        raise ValueError("checkpoint.data phase layout conflicts with train.grain_phased. Restore the saved schedule.")
    data = _decode(content.get("main", {}) if phased else content)
    horizon = train.steps if "steps" in train.model_fields_set else None
    planner, cursor = _snapshot(data, train, train.grain_end_policy, horizon, pending)
    key = planner.get("key")
    end = data["steps"] + calibration if "steps" in data else None
    target = _count(planner["target"], "checkpoint.data.planner.target") if "target" in planner else None
    step = planner.get("cursor", {}).get("step")
    plan_hash = _digest(data) if "checksum" in data else None
    if phased:
        prefix = _decode(content.get("calibration", {}))
        before, previous = _snapshot(prefix, train, "infinite", calibration, pending)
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
    if "schedule" in info:
        end = _check_schedule(info["schedule"], train, end, calibration, pending)
    else:
        pending.append("Supply checkpoint.info.schedule to check the saved optimizer and learning rate settings.")
    if "next" in info and (not isinstance(info["next"], str) or not re.fullmatch("[a-f0-9]{64}", info["next"])):
        raise ValueError("checkpoint.info.next must be the saved Grain SHA-256 digest.")
    receipt = source.get("receipt")
    if receipt is not None and (not isinstance(receipt, str) or not re.fullmatch("[a-f0-9]{64}", receipt)):
        raise ValueError("checkpoint.receipt must be the SHA-256 receipt from the selected Grain checkpoint.")
    if end is not None and step is not None and step > end:
        raise ValueError("checkpoint.data.planner.cursor.step exceeds the training horizon. Use an earlier checkpoint.")

    if target is None:
        pending.append("Supply checkpoint.data.planner.target to preserve the saved Grain budget.")
    else:
        plan_inputs(model, train, dp=dp, saved_target=target)
    committed = _progress(data, planner, cursor, target, pending) if cursor and target is not None else None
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
        grid, next_step_digest = _place(proposed, data, cursor, target, committed, train, dp, pending)
    else:
        pending.append(
            "Supply the saved cursor, target and next_step from the same Grain planner to check DP placement."
        )
    pending.append("Verify stream identity, cursor replay, realized row hashes and the full DCP state at launch.")
    return RecoveryPlan(
        saved_target=target,
        saved_dp=saved_dp,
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
