"""Verified policy transitions and restart validation for buffered RL group consumption."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from titaninfra.rl.scheduling.group_buffer import GroupIdentity
from titaninfra.rl.types import Completion, PoolWeightVerification, WeightVerification

if TYPE_CHECKING:
    from titaninfra.rl.services.trainer import WeightPublishReceipt


def verify_stream_publication(
    previous_version: int,
    trained_version: int,
    receipt: WeightPublishReceipt,
    verification: WeightVerification,
    probe: Completion | tuple[Completion, ...],
) -> None:
    """Require the real publish, receiver and fresh decode receipts before commit."""
    if (
        type(previous_version) is not int
        or previous_version < 0
        or type(trained_version) is not int
        or trained_version != previous_version + 1
    ):
        raise ValueError("stream publication must advance the frozen policy by one version")

    label = str(trained_version)
    replicas = getattr(receipt, "num_generators", None)
    if (
        type(getattr(receipt, "policy_version", None)) is not int
        or receipt.policy_version != trained_version
        or receipt.weight_version != label
        or type(replicas) is not int
        or replicas < 1
    ):
        raise ValueError(f"stream publish receipt does not attest policy {label} and its receivers")
    if not isinstance(verification, WeightVerification):
        raise ValueError("missing stream receiver verification")
    if (
        verification.policy_version != trained_version
        or verification.previous_policy_version != previous_version
        or verification.weight_version != label
    ):
        raise ValueError("stream verification does not attest the published policy transition")
    checks = verification.replicas if isinstance(verification, PoolWeightVerification) else (verification,)
    probes = probe if isinstance(probe, tuple) else (probe,)
    if len(checks) != replicas or len(probes) != replicas:
        raise ValueError("stream publication requires verification and a probe from every receiver")

    for index, (receiver, completion) in enumerate(zip(checks, probes, strict=True)):
        if (
            (replicas > 1 and (type(receiver.generator_index) is not int or receiver.generator_index != index))
            or receiver.policy_version != trained_version
            or receiver.previous_policy_version != previous_version
            or receiver.weight_version != label
            or not 0 < receiver.checksum_count <= receiver.total_tensor_count
            or receiver.changed < 0
            or receiver.unchanged < 0
            or receiver.changed + receiver.unchanged != receiver.checksum_count
            or receiver.added
            or receiver.removed
        ):
            raise ValueError(f"invalid stream weight verification from receiver {index}")
        if receiver.verification_mode == "full":
            if (
                receiver.checksum_count != receiver.total_tensor_count
                or receiver.last_full_verified_version != trained_version
                or not receiver.inventory_sha256
            ):
                raise ValueError(f"incomplete full stream weight verification from receiver {index}")
        elif receiver.verification_mode == "sampled":
            if len(receiver.sampled_digests) != receiver.checksum_count:
                raise ValueError(f"incomplete sampled stream weight verification from receiver {index}")
        else:
            raise ValueError(f"unknown stream weight verification mode from receiver {index}")

        if (
            not isinstance(completion, Completion)
            or completion.policy_version != trained_version
            or not completion.request_id.startswith(f"rl-probe-v{label}-")
        ):
            raise ValueError(f"invalid stream fresh probe from receiver {index}")


def _checkpoint_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"async group checkpoint {field} must be a nonempty string")
    return value


def restore_async_group_state(
    state: object, *, cursor: int, policy_version: int
) -> tuple[dict[int, str], dict[int, GroupIdentity]]:
    """Validate the saved source partition and require an available behavior policy."""
    if state is None:
        return {}, {}
    if not isinstance(state, Mapping):
        raise ValueError("async_group_state must be a mapping")
    consumed_records = state.get("consumed_positions")
    pending_records = state.get("pending_groups")
    if not isinstance(consumed_records, Mapping) or not isinstance(pending_records, (list, tuple)):
        raise ValueError("async_group_state requires consumed_positions and pending_groups")

    consumed: dict[int, str] = {}
    for key, sample_id in consumed_records.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal():
            raise ValueError("async consumed position must be a decimal source index")
        position = int(key)
        if key != str(position) or position <= cursor:
            raise ValueError("async consumed position must be canonical and beyond the cursor")
        consumed[position] = _checkpoint_id(sample_id, "sample_id")

    pending: dict[int, GroupIdentity] = {}
    pending_ids: set[tuple[str, str]] = set()
    for record in pending_records:
        if not isinstance(record, Mapping):
            raise ValueError("invalid async pending group record")
        position = record.get("position")
        if type(position) is not int or position < cursor or position in consumed or position in pending:
            raise ValueError("async pending position is invalid, duplicate or already consumed")
        attempt = _checkpoint_id(record.get("run_attempt"), "run_attempt")
        group_id = _checkpoint_id(record.get("group_id"), "group_id")
        sample_id = _checkpoint_id(record.get("sample_id"), "sample_id")
        if (attempt, group_id) in pending_ids:
            raise ValueError("duplicate async pending group identity")
        version = record.get("behavior_version")
        if type(version) is not int or version < 0 or version > policy_version:
            raise ValueError(f"invalid async pending behavior policy for group {group_id}")
        if version != policy_version:
            raise ValueError(
                f"cannot replay pending group {group_id}: behavior policy "
                f"{version} unavailable at restore version {policy_version}"
            )
        pending_ids.add((attempt, group_id))
        pending[position] = GroupIdentity(attempt, position, sample_id, version, group_id)

    positions = consumed.keys() | pending.keys()
    if positions and max(positions) - cursor + 1 != len(positions):
        raise ValueError("async group checkpoint has an unaccounted source position")
    return consumed, pending
