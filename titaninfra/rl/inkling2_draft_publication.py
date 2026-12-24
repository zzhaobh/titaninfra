"""Bind the detached Mini draft to the existing synchronous target publication."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from titaninfra.rl.inkling2_draft import MINI_DRAFT_SHA256, is_full_mini_draft_count
from titaninfra.rl.types import WeightVerification

ROOT_ENV = "TITANINFRA_INKLING2_DRAFT_ROOT"
WARM_BOOTSTRAP_ENV = "TITANINFRA_INKLING2_WARM_BOOTSTRAP_SHA256"
WARM_TARGET_PAIR_ENV = "TITANINFRA_INKLING2_WARM_TARGET_PAIR_SHA256"


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _full_target_counts(row: dict, version: int, owner: str) -> tuple[int, int, int]:
    """Validate one online target scan or the sum across its replicas."""
    fields = (
        "policy_version",
        "last_full_verified_version",
        "checksum_count",
        "total_tensor_count",
        "changed",
        "unchanged",
    )
    if (
        not isinstance(row, dict)
        or any(type(row.get(key)) is not int or row[key] < 0 for key in fields)
        or row["policy_version"] != version
        or row["last_full_verified_version"] != version
        or row.get("weight_version") != str(version)
        or row.get("verification_mode") != "full"
        or not row["checksum_count"] == row["total_tensor_count"] > 0
        or row["changed"] + row["unchanged"] != row["checksum_count"]
        or row.get("added")
        or row.get("removed")
    ):
        raise ValueError(f"{owner} did not verify the complete online target")
    return row["checksum_count"], row["changed"], row["unchanged"]


def validate_live_draft_replies(export: dict | None, version: int, replies: list[WeightVerification]) -> None:
    """Bind unanimous receiver evidence to the sender before the first probe.

    Generator services validate the export against their configured assets.
    Transport can still drop the draft fields on *every* reply. Reuse the
    checkpoint scan rules without duplicating any per-tensor key lists.
    """
    receipt = export.get("draft_receipt") if isinstance(export, dict) else None
    if (
        export is None
        or not isinstance(receipt, dict)
        or type(receipt.get("policy_version")) is not int
        or receipt["policy_version"] != version
        or "target_inventory_sha256" in export
    ):
        raise ValueError("no matching online draft export for replies starting at generator-0")
    target = replies[0].inventory_sha256
    expected = {**export, "target_inventory_sha256": target}
    for index, reply in enumerate(replies):
        owner = f"generator-{index}"
        if (
            not _digest(target)
            or not isinstance(reply, DraftVerification)
            or reply.draft_pair != expected
            or not _digest(reply.draft_resident_sha256)
            or reply.total_tensor_count != replies[0].total_tensor_count
        ):
            raise ValueError(f"{owner} did not acknowledge the published target and online draft")
        _full_target_counts({f.name: getattr(reply, f.name) for f in fields(WeightVerification)}, version, owner)


def warm_target_pair_sha256(model_sha256: str, target_inventory_sha256: str) -> str:
    """Bind an independently calibrated converted target and born worker inventory."""
    if not _digest(model_sha256) or not _digest(target_inventory_sha256):
        raise ValueError("expected SHA-256 digests of the converted model and complete born target inventory")
    pair = {"model_sha256": model_sha256, "target_inventory_sha256": target_inventory_sha256}
    return hashlib.sha256(json.dumps(pair, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class DraftBinding:
    """One attempt directory and independently pinned recipe and HF model identities."""

    root: Path
    model_sha256: str
    recipe_sha256: str
    warm_manifest_sha256: str | None = None
    warm_target_pair_sha256: str | None = None

    def __post_init__(self):
        if not self.root.is_absolute() or not _digest(self.model_sha256) or not _digest(self.recipe_sha256):
            raise ValueError("online draft needs an absolute attempt root and two pinned identities")
        if self.warm_manifest_sha256 is not None and not _digest(self.warm_manifest_sha256):
            raise ValueError("online draft bootstrap needs a pinned SFT manifest")
        if (self.warm_manifest_sha256 is None) != (self.warm_target_pair_sha256 is None) or (
            self.warm_target_pair_sha256 is not None and not _digest(self.warm_target_pair_sha256)
        ):
            raise ValueError("online draft bootstrap needs both the SFT manifest and a calibrated target pair digest")

    def export(self, trainer, version: int) -> dict:
        from titaninfra.rl.inkling2_draft_export import publish_draft

        receipt = trainer.receipt(version)
        if receipt["recipe_sha256"] != self.recipe_sha256:
            raise ValueError("online draft recipe differs from the controller")
        directory, manifest = publish_draft(
            self.root,
            Path(trainer.config.raw_model_path),
            trainer.decoder.state_dict(),
            draft_receipt=receipt,
            model_sha256=self.model_sha256,
        )
        return {
            "basename": directory.name,
            "draft_receipt": receipt,
            "manifest_sha256": manifest["manifest_sha256"],
            "model_sha256": self.model_sha256,
        }

    def validate_export(self, export: dict, version: int, *, bootstrap: bool = False) -> None:
        """Validate the trainer receipt before a worker is allowed to install it."""
        if not isinstance(export, dict) or set(export) != {
            "basename",
            "model_sha256",
            "manifest_sha256",
            "draft_receipt",
        }:
            raise ValueError("missing or malformed online draft export")
        receipt = export["draft_receipt"]
        if not isinstance(receipt, dict):
            raise ValueError("invalid online draft receipt")
        draft = receipt.get("draft_version")
        valid_version = type(version) is int and (
            (version == 0 and self.warm_manifest_sha256 is not None) if bootstrap else version >= 1
        )
        if (
            not valid_version
            or type(draft) is not int
            or not 0 <= draft <= version
            or type(receipt.get("policy_version")) is not int
            or receipt
            != {
                "policy_version": version,
                "draft_version": draft,
                "recipe_sha256": self.recipe_sha256,
                "asset_sha256": MINI_DRAFT_SHA256,
            }
            or export["basename"] != f"policy-{version}-draft-{draft}"
            or export["model_sha256"] != self.model_sha256
            or not _digest(export["manifest_sha256"])
        ):
            raise ValueError("online draft export differs from committed policy, model or recipe")

    def bootstrap_export(self) -> dict:
        """Read the immutable v0 artifact emitted by the initialized trainer."""
        path = self.root / "policy-0-draft-0" / "manifest.json"
        data = path.read_bytes()
        manifest = json.loads(data)
        export = {
            "basename": path.parent.name,
            "draft_receipt": manifest["draft_receipt"],
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
            "model_sha256": manifest["model_sha256"],
        }
        self.validate_export(export, 0, bootstrap=True)
        return export

    def request(self, export: dict, version: int, target: str, *, bootstrap: bool = False) -> dict:
        self.validate_export(export, version, bootstrap=bootstrap)
        if not _digest(target):
            raise ValueError("online draft requires a verified target inventory")
        request = {**export, "target_inventory_sha256": target}
        if bootstrap:
            if warm_target_pair_sha256(self.model_sha256, target) != self.warm_target_pair_sha256:
                raise ValueError("SFT draft bootstrap target does not match the independently calibrated target pair")
            request["warm_start_manifest_sha256"] = self.warm_manifest_sha256
        return request

    def validate_bootstrap(self, export: dict, rows: list, replicas: int) -> None:
        """Require every distinct worker to acknowledge the same fresh pair."""
        if len(rows) != replicas or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("missing online SFT bootstrap acknowledgements")
        first = rows[0]
        request = self.request(export, 0, first.get("target_inventory_sha256"), bootstrap=True)
        seen = set()
        for row in rows:
            worker = row.get("worker")
            if not isinstance(worker, dict):
                raise ValueError("missing worker identity in SFT draft bootstrap acknowledgement")
            host, pid, gpu = (worker.get(key) for key in ("host", "pid", "gpu_uuid"))
            if (
                any(row.get(key) != value for key, value in request.items())
                or row.get("weight_version") != "default"
                or row.get("installed_weights") is not True
                or not is_full_mini_draft_count(row.get("verified_tensors"))
                or not _digest(row.get("resident_draft_sha256"))
                or row["resident_draft_sha256"] != first["resident_draft_sha256"]
                or not _digest(row.get("draft_sha256"))
                or row["draft_sha256"] != first["draft_sha256"]
                or not isinstance(host, str)
                or not host
                or type(pid) is not int
                or pid <= 0
                or not isinstance(gpu, str)
                or not gpu
                or (host, pid) in seen
            ):
                raise ValueError("stale, duplicate or mismatched SFT draft bootstrap acknowledgement")
            seen.add((host, pid))
        if len({(row["worker"]["host"], row["worker"]["gpu_uuid"]) for row in rows}) != replicas:
            raise ValueError("SFT draft bootstrap acknowledgements repeat a device")

    def validate_barrier(self, state: dict, replicas: int) -> dict:
        """Require each replica's verified pair in addition to the trainer's export."""
        version = state.get("policy_version")
        proof = state.get("weight_verification")
        sender = state.get("weight_receipt")
        if (
            type(replicas) is not int
            or replicas < 1
            or not isinstance(sender, dict)
            or not isinstance(proof, dict)
            or type(sender.get("num_generators")) is not int
            or sender["num_generators"] != replicas
            or type(sender.get("policy_version")) is not int
            or sender["policy_version"] != version
            or sender.get("weight_version") != str(version)
        ):
            raise ValueError("online draft publication disagrees with the policy or generator count")
        request = self.request(sender.get("draft_export"), version, proof.get("inventory_sha256"))
        if request["draft_receipt"] != state.get("inkling2_mtp"):
            raise ValueError("draft publication disagrees with the committed DCP pair")
        if replicas == 1 and "replicas" in proof:
            raise ValueError("unexpected pool receipt for a single online draft replica")
        rows = proof.get("replicas") if replicas > 1 else (proof,)
        if not isinstance(rows, (tuple, list)) or len(rows) != replicas or not all(isinstance(r, dict) for r in rows):
            raise ValueError("missing online draft replica acknowledgements")
        first = rows[0].get("draft_resident_sha256")
        if not _digest(first):
            raise ValueError("missing online draft resident digest")
        counts = []
        for index, row in enumerate(rows):
            counts.append(_full_target_counts(row, version, f"generator-{index}"))
            if (
                (replicas > 1 and (type(row.get("generator_index")) is not int or row["generator_index"] != index))
                or counts[-1][0] != counts[0][0]
                or row.get("inventory_sha256") != request["target_inventory_sha256"]
                or row.get("draft_pair") != request
                or row.get("draft_resident_sha256") != first
            ):
                raise ValueError(f"generator-{index} did not verify the committed online draft pair")
        if replicas > 1 and _full_target_counts(proof, version, "pool") != tuple(map(sum, zip(*counts, strict=True))):
            raise ValueError("online draft pool counts differ from replica receipts")
        return request

    def validate_restored_pair(self, saved: dict, restored: dict, replicas: int) -> None:
        """Compare complete scans across restarts, allowing different starting weights."""
        def identity(state):
            pair = self.validate_barrier(state, replicas)
            proof = state["weight_verification"]
            first = proof["replicas"][0] if replicas > 1 else proof
            return pair, first["draft_resident_sha256"], proof["total_tensor_count"]

        if identity(saved) != identity(restored):
            raise ValueError("restored target and online draft differ from the committed checkpoint")


@dataclass(frozen=True, slots=True, kw_only=True)
class DraftVerification(WeightVerification):
    """Only online verification adds these fields to serialized checkpoint evidence."""

    draft_pair: dict[str, Any]
    draft_install_seconds: float
    draft_resident_sha256: str

    @classmethod
    def from_target(
        cls,
        target: WeightVerification,
        request: dict,
        seconds: float,
        resident: str,
        *,
        joint_receipt: dict | None = None,
    ):
        if not _digest(resident):
            raise ValueError("missing online draft resident digest")
        fields = dict(
            **asdict(target), draft_pair=request, draft_install_seconds=seconds, draft_resident_sha256=resident
        )
        if joint_receipt is None:
            return cls(**fields)
        return JointDraftVerification(
            **fields,
            joint_rpc_wall_seconds=joint_receipt["joint_rpc_wall_seconds"],
            target_scan_seconds=joint_receipt["target_checksum_seconds"],
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class JointDraftVerification(DraftVerification):
    """The scan is nested inside the single checksum and install RPC."""

    joint_rpc_wall_seconds: float
    target_scan_seconds: float
