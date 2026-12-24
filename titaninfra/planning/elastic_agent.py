"""Bind an ordinary training worker to its launcher and completed rendezvous."""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass

PREFIX = "titaninfra/agent/v1"
KEYS = tuple("TITANINFRA_ELASTIC_" + name for name in ("OWNER", "EPOCH", "GENERATION", "BINDING"))
ADMITTED = "TITANINFRA_ADMITTED_PLAN"
ROLE = "rank"  # launch_multinode.sh launches a single homogeneous role.


def encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(f"Elastic membership: {reason}")


def is_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


@dataclass(frozen=True, slots=True)
class Scope:
    run_id: str
    role: str
    plan_sha256: str | None

    def __post_init__(self) -> None:
        require(all(isinstance(v, str) and v for v in (self.run_id, self.role)), "missing run id or role")
        require(self.plan_sha256 is None or is_digest(self.plan_sha256), "invalid plan digest")


@dataclass(frozen=True, slots=True)
class Membership:
    owner: str
    epoch: str
    generation: int

    def __post_init__(self) -> None:
        require(is_digest(self.owner) and is_digest(self.epoch) and self.owner != self.epoch, "invalid owner or epoch")
        require(type(self.generation) is int and self.generation >= 0, "invalid generation")

    def environment(self, scope: Scope, rank: int, size: int) -> dict[str, str]:
        require(type(rank) is int and type(size) is int and 0 <= rank < size, "invalid agent coordinates")
        binding = digest([PREFIX, asdict(scope), asdict(self), rank, size])
        return dict(zip(KEYS, (self.owner, self.epoch, str(self.generation), binding), strict=True))


def worker_membership(plan_sha256: str | None) -> Membership | None:
    """Use the bound report digest. A managed worker cannot fall back to the legacy path."""
    env = os.environ
    if ADMITTED not in env and not any(key in env for key in KEYS):
        return None
    require(all(env.get(key) for key in KEYS), "missing agent proof")
    require(env.get(ADMITTED, "") == (plan_sha256 or ""), "admitted plan mismatch")
    scope = Scope(env.get("TORCHELASTIC_RUN_ID", ""), env.get("ROLE_NAME", ""), plan_sha256 or None)
    require(scope.role == ROLE and env.get("TORCHELASTIC_USE_AGENT_STORE") == "True", "role or store mismatch")
    try:
        rank, size = int(env["GROUP_RANK"]), int(env["GROUP_WORLD_SIZE"])
        local, world = int(env["LOCAL_WORLD_SIZE"]), int(env["WORLD_SIZE"])
        slot, worker = int(env["LOCAL_RANK"]), int(env["RANK"])
        generation = int(env[KEYS[2]])
    except (KeyError, ValueError) as exc:
        raise ValueError("Elastic membership: invalid worker coordinates or generation") from exc
    require(0 <= slot < local and size * local == world and rank * local + slot == worker, "layout mismatch")
    proof = Membership(env[KEYS[0]], env[KEYS[1]], generation)
    require(all(env[key] == value for key, value in proof.environment(scope, rank, size).items()), "binding mismatch")
    return proof
