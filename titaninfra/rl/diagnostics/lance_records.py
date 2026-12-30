"""Lossless action and image replay for linear, scalar-advantage rollouts."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

from titaninfra.rl.diagnostics.rollouts import rollout_json_records
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    SessionScore,
    TreeRollout,
    Turn,
)
from titaninfra.rl.vision import RenderedImage, placeholder_ranges

if TYPE_CHECKING:
    from torchtitan.rl.trainer.training_sample_builder import TrainingSample

Rejections = tuple[tuple[str | None, ...], ...]


@dataclass(frozen=True)
class LanceDraw:
    step: int
    groups: tuple[RolloutGroup, ...]
    admitted: tuple[RolloutGroup, ...] | None
    rejections: Rejections | None
    drawn_groups: int
    committed: bool
    committed_version: int
    optimizer_updated: bool
    rank_by_group: Mapping[str, int] | None = None
    index_by_group: Mapping[str, int] | None = None
    identity: Mapping[str, str | int] | None = None
    columns: tuple[dict, ...] | None = None
    schema_version: int = 2

    @property
    def training_samples(self) -> tuple[TrainingSample, ...]:
        """Rebuild the exact admitted documents without a renderer or external services."""
        return tuple(self.samples_by_slot().values())

    def samples_by_slot(self) -> dict[tuple[str, int], TrainingSample]:
        from titaninfra.rl.training import rollout_to_training_sample

        result = {}
        for ordinal, group in enumerate(self.admitted or ()):
            if group.advantages is None:
                raise ValueError("Lance replay requires controller-assigned scalar advantages")
            index = ordinal if self.index_by_group is None else self.index_by_group[group.group_id]
            for i in group.candidate_indices:
                advantage = group.advantages[i]
                if advantage is None:
                    raise ValueError("missing advantage")
                result[group.group_id, i] = rollout_to_training_sample(
                    group.rollouts[i], advantage, group_index=index, rollout_index=i
                )
        return result

    @property
    def rank_loss_tokens(self) -> dict[int, int] | None:
        """Absent when the controller did not observe actual rank assignments."""
        if self.columns is not None:
            return {column["rank"]: column["tokens"] for column in self.columns}
        if self.rank_by_group is None:
            return None
        totals: dict[int, int] = {}
        for (group_id, _), sample in self.samples_by_slot().items():
            rank = self.rank_by_group[group_id]
            totals[rank] = totals.get(rank, 0) + int(sample.loss_mask.sum())
        return totals


def _check(valid, reason):
    if not valid:
        raise ValueError(reason)


def _fingerprint(inputs, labels, mask):
    import numpy as np

    digest = hashlib.sha256()
    for array, dtype in ((inputs, "<i8"), (labels, "<i8"), (mask, "?")):
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def capture_column(rank, world, indices, microbatch_groups, global_tokens):
    """Record only the final local host column after rank assignment and trimming."""
    _check(global_tokens.device.type == "cpu", "expected a host denominator")
    documents = []
    tokens = 0
    for row, mb in enumerate(leaf for group in microbatch_groups for leaf in group):
        _check(mb.loss_mask.device.type == mb.loss_token_counts.device.type == "cpu", "expected a host microbatch")
        tokens += int(mb.loss_token_counts.item())
        for origin, start, width in mb.lance_spans:
            span = slice(start, start + width)
            _check(origin.turn_id == 0 and not mb.padding_mask[span].any(), "invalid document extent")
            digest = _fingerprint(mb.input[span], mb.labels[span], mb.loss_mask[span])
            documents.append([origin.group_id, origin.rollout_id, row, start, width, digest])
    return {
        "rank": rank, "world": world, "indices": indices, "documents": documents,
        "tokens": tokens, "global_tokens": int(global_tokens.item()),
    }


def _validate_columns(draw: LanceDraw, samples):
    columns = draw.columns
    if columns is None:
        return  # Older and standalone archives can lack physical placement.
    _check(draw.optimizer_updated and columns and draw.rank_by_group is None, "ambiguous placement")
    _check(draw.index_by_group is not None, "missing trainer indices")
    names = {i: gid for gid, i in draw.index_by_group.items()}
    _check(len(names) == len(draw.index_by_group), "duplicate trainer index")
    _check({c["rank"] for c in columns} == set(range(len(columns))), "missing or duplicate DP rank")
    total = sum(int(s.loss_mask[1:].sum()) for s in samples.values())
    remaining = dict(samples)
    for column in columns:
        _check(
            column.keys() == {"world", "rank", "indices", "documents", "tokens", "global_tokens"}
            and column["world"] == len(columns) and column["indices"] == draw.index_by_group,
            "inconsistent trainer assignment",
        )
        tokens = 0
        end = (0, 0)
        for index, sibling, row, start, width, digest in column["documents"]:
            _check(index in names and (row, start) >= end and start >= 0 and width > 0, "invalid placement")
            end = (row, start + width)
            sample = remaining.pop((names[index], sibling), None)
            _check(sample is not None and len(sample.token_ids) == width + 1, "wrong packed slot")
            _check(
                _fingerprint(sample.token_ids[:-1], sample.token_ids[1:], sample.loss_mask[1:]) == digest,
                "packed slot or mask mismatch",
            )
            tokens += int(sample.loss_mask[1:].sum())
        _check(tokens == column["tokens"] and total == column["global_tokens"], "packed denominator mismatch")
    _check(not remaining, "admitted samples missing from training")


def _validate(draw: LanceDraw) -> None:
    groups = {group.group_id: group for group in draw.groups}
    _check(len(groups) == len(draw.groups) > 0 and draw.drawn_groups >= len(groups), "invalid consumed groups")
    _check(type(draw.committed) is bool and type(draw.optimizer_updated) is bool, "invalid commit evidence")
    _check(type(draw.committed_version) is int and draw.committed_version >= 0, "invalid committed version")
    admitted = {g.group_id: g for g in draw.admitted or ()}
    _check(len(admitted) == len(draw.admitted or ()), "duplicate admission")
    _check(not draw.optimizer_updated or admitted, "update lacks admission evidence")
    for gid, group in admitted.items():
        _check(
            gid in groups and groups[gid].rollouts == group.rollouts and groups[gid].sample_id == group.sample_id,
            "admission does not match drawn trajectory",
        )
    for placement in (draw.rank_by_group, draw.index_by_group):
        if placement is not None:
            _check(
                placement.keys() == admitted.keys() and all(type(i) is int and i >= 0 for i in placement.values()),
                "invalid group assignment",
            )
    if draw.rejections is not None:
        for group, reasons in zip(draw.groups, draw.rejections, strict=True):
            _check(len(group.rollouts) == len(reasons), "incomplete admission reasons")
            for i, reason in enumerate(reasons):
                accepted = group.group_id in admitted and i in group.candidate_indices
                _check(
                    (reason is None) == accepted and (accepted or re.fullmatch("[a-z_]{1,64}", reason)),
                    "rejection disagrees with admission",
                )


def _image_bytes(image: RenderedImage, folder: Path, *, writing: bool) -> bytes:
    _check(re.fullmatch("[0-9a-f]{64}", image.digest), "invalid media digest")
    path = folder / (image.digest + ".png")
    _check(not path.is_symlink() and not folder.is_symlink(), "unsafe media path")
    raw = base64.b64decode(image.png, validate=True) if writing else path.read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == image.digest, "corrupt media")
    if writing:
        try:
            with path.open("xb") as handle:
                handle.write(raw)
        except FileExistsError:
            _check(path.read_bytes() == raw, "corrupt existing media")
    return raw


def _public(rollout: Rollout, *, require_binding: bool) -> Rollout:
    """Only export sampled assistant content and weights, never arbitrary metadata or rubric internals."""
    _check(not isinstance(rollout, TreeRollout), "tree replay requires branch metadata")
    score = rollout.environment_score
    if (
        require_binding
        and rollout.status in (RolloutStatus.COMPLETED, RolloutStatus.ERROR_PARSE)
        and not rollout.is_truncated
        and "success" in (rollout.tool_events or ())
        and any(turn.images for turn in rollout.turns)
    ):
        _check(score is not None and score.observation_sha256 is not None, "missing tool observation binding")
    if score is not None and score.observation_sha256 is not None:
        _check(
            score.sample_id == rollout.sample_id
            and score.policy_version == rollout.policy_version
            and score.turn_count == len(rollout.turns) > 1
            and "success" in (rollout.tool_events or ())
            and rollout.reward is not None
            and score.score == rollout.reward.reward
            and len(rollout.turns[-1].images) > len(rollout.turns[-2].images)
            and score.observation_sha256 == rollout.turns[-1].images[-1].digest
            and all(
                turn.completion.request_id == f"{score.session_id}-turn-{i}" for i, turn in enumerate(rollout.turns)
            ),
            "session score does not match tool observation",
        )
    _check(
        all(event in {"parse", "schema", "failure", "success"} for event in rollout.tool_events or ()),
        "unknown tool event",
    )
    turns = []
    for turn in rollout.turns:
        c = turn.completion
        _check(
            c.routed_experts is None and turn.compaction_event is None and turn.history_rewrite is None,
            "Lance supports linear trajectories without routed experts or context rewrites",
        )
        message = {k: c.message[k] for k in ("role", "content", "weight") if k in c.message}
        if "weight" in message:
            _check(type(message["weight"]) in (int, float) and 0 <= message["weight"] <= 1, "invalid message weight")
        if turn.message_mask_json is not None:
            from titaninfra.config import MessageMaskConfig

            MessageMaskConfig.model_validate_json(turn.message_mask_json)
        turns.append(replace(turn, completion=replace(c, message=message)))
    reward = replace(rollout.reward, breakdown=None) if rollout.reward is not None else None
    return replace(rollout, reward=reward, turns=tuple(turns))


def _packed(sample):
    if sample is None:
        return None
    weights = getattr(sample, "loss_weight", None)
    return {
        "loss_mask": sample.loss_mask.tolist(),
        "loss_weights": weights.tolist() if weights is not None else sample.loss_mask.astype(float).tolist(),
    }


def encode_rows(draw: LanceDraw, media: Path, *, writing: bool) -> list[dict]:
    _check(draw.schema_version == 2 or (not writing and draw.schema_version == 1), "invalid Lance draw schema")
    _validate(draw)
    samples = draw.samples_by_slot()
    _validate_columns(draw, samples)
    rows = []
    for group_index, group in enumerate(draw.groups):
        public = replace(
            group, rollouts=tuple(_public(r, require_binding=draw.schema_version == 2) for r in group.rollouts)
        )
        records = iter(rollout_json_records([public]))
        for index, rollout in enumerate(public.rollouts):
            _check(rollout.sample_id == group.sample_id, "sample identity mismatch")
            partial = getattr(rollout, "partial_rollout", None)
            previous = ()
            for i, turn in enumerate(rollout.turns or (None,)):
                record = next(records)
                if draw.schema_version == 2:
                    record["schema_version"] = 2
                    record["observation_bound"] = "observation_sha256" in record.get("environment_score", {})
                record.update(
                    group_index=group_index,
                    sibling=index,
                    tool_events=rollout.tool_events,
                    block_observed=rollout.block_observed,
                    mixed_version_policy=None if partial is None else partial.mixed_version_policy,
                    packed=_packed(samples.get((group.group_id, index))) if i == 0 else None,
                    truncated=rollout.is_truncated,
                    eligible=index in group.candidate_indices,
                    accepted=(group.group_id, index) in samples,
                    rejection=draw.rejections[group_index][index] if draw.rejections is not None else None,
                )
                if turn is not None:
                    c = turn.completion
                    _check(turn.images[: len(previous)] == previous, "image prefix changed")
                    previous = turn.images
                    if writing:
                        for image in turn.images:
                            _image_bytes(image, media, writing=True)
                    record.update(
                        completion_policy_version=c.policy_version,
                        provenance=c.provenance.value,
                        weight_version_spans=c.weight_version_spans,
                        tokenizer_version=c.tokenizer_version,
                        behavior_request_ids=c.behavior_request_ids,
                        block_spans=turn.block_spans,
                        scales=turn.token_scales,
                        message_mask_json=turn.message_mask_json,
                        images=[(im.family, im.grid_thw) for im in turn.images],
                        ranges=placeholder_ranges(turn.prompt_token_ids, turn.images) if turn.images else [],
                    )
                rows.append(record)
    return rows


def _turn(row, media: Path) -> Turn:
    images = []
    for digest, (family, grid) in zip(row.get("image_sha256", ()), row["images"], strict=True):
        image = RenderedImage("", tuple(grid), digest, family)
        png = base64.b64encode(_image_bytes(image, media, writing=False)).decode("ascii")
        images.append(replace(image, png=png))
    completion = Completion(
        token_ids=row["completion_token_ids"],
        behavior_logprobs=row["behavior_logprobs"],
        finish_reason=row["finish_reason"],
        stop_reason=row["stop_reason"],
        policy_version=row["completion_policy_version"],
        message=row["message"],
        request_id=row["request_id"],
        rollout_id=row["rollout_id"],
        provenance=row["provenance"],
        tokenizer_version=row["tokenizer_version"],
        weight_version_spans=row["weight_version_spans"],
        behavior_request_ids=row["behavior_request_ids"],
        sampling_seed=row.get("sampling_seed"),
        spec_decode_metrics=row.get("spec_decode_metrics"),
    )
    return Turn(
        completion,
        tuple(row["prompt_token_ids"]),
        prompt_prefix_len=row.get("prompt_prefix_len"),
        bridge_action=row.get("bridge_action"),
        query_start=row.get("query_start"),
        images=tuple(images),
        token_scales=tuple(row["scales"]),
        block_spans=tuple(row["block_spans"]),
        message_mask_json=row["message_mask_json"],
    )


def _rollout(rows, media: Path) -> Rollout:
    row = rows[0]
    score = row.get("environment_score")
    policy = row["mixed_version_policy"]
    fields = dict(
        sample_id=row["sample_id"],
        policy_version=row["policy_version"],
        status=row["status"],
        turns=tuple(_turn(r, media) for r in rows if r["turn_index"] is not None),
        reward=None if row["reward"] is None else RubricOutput(row["reward"], success=row["success"]),
        environment_score=None if score is None else SessionScore(**score),
        block_observed=row["block_observed"],
        tool_events=None if row["tool_events"] is None else tuple(row["tool_events"]),
    )
    if policy is not None:
        from titaninfra.config import PartialRolloutConfig
        from titaninfra.rl.environments.message import MessageRollout

        return MessageRollout(**fields, partial_rollout=PartialRolloutConfig(mixed_version_policy=policy))
    return Rollout(**fields)


def metadata(draw: LanceDraw) -> dict:
    return {
        "step": draw.step,
        "drawn_groups": draw.drawn_groups,
        "committed": draw.committed,
        "committed_version": draw.committed_version,
        "optimizer_updated": draw.optimizer_updated,
        "rank_by_group": draw.rank_by_group,
        "index_by_group": draw.index_by_group,
        "columns": draw.columns,
        "rejections": draw.rejections,
        "advantages": [g.advantages for g in draw.groups],
        "admitted": None if draw.admitted is None else [(g.group_id, g.advantages) for g in draw.admitted],
    }


def restore(rows: list[dict], meta: dict, media: Path) -> LanceDraw:
    groups = {}
    for i, part in groupby(rows, key=lambda r: r["group_index"]):
        records = list(part)
        first = records[0]
        rollouts = tuple(_rollout(list(turns), media) for _, turns in groupby(records, key=lambda r: r["sibling"]))
        groups[first["group_id"]] = RolloutGroup(first["group_id"], first["sample_id"], rollouts, meta["advantages"][i])
    fields = dict(meta)
    # v2 always declares columns, even for empty draws. Re-encoding also checks every part's row marker.
    fields["schema_version"] = 2 if "columns" in meta else 1
    if fields.get("columns") is not None:
        fields["columns"] = tuple(fields["columns"])
    fields.pop("advantages")
    admitted = fields.pop("admitted")
    if admitted is not None:
        admitted = tuple(replace(groups[gid], advantages=values) for gid, values in admitted)
    if fields["rejections"] is not None:
        fields["rejections"] = tuple(tuple(reasons) for reasons in fields["rejections"])
    draw = LanceDraw(groups=tuple(groups.values()), admitted=admitted, **fields)
    _check(
        json.dumps(encode_rows(draw, media, writing=False), sort_keys=True) == json.dumps(rows, sort_keys=True),
        "inconsistent Lance turns or training masks",
    )
    return draw
