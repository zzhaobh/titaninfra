"""Register a c10d wrapper for planned training, then run the stock torchrun CLI."""

import json
import os
import secrets
import time
from dataclasses import asdict
from datetime import timedelta

from torch.distributed.elastic.rendezvous.api import (
    RendezvousHandler,
    RendezvousInfo,
    RendezvousParameters,
    RendezvousStoreInfo,
    rendezvous_handler_registry,
)
from torch.distributed.elastic.rendezvous.registry import get_rendezvous_handler

from .elastic_agent import ADMITTED, KEYS, PREFIX, ROLE, Membership, Scope, digest, encode, is_digest, require

BACKEND = "titaninfra_c10d"


def agree(info: RendezvousInfo, scope: Scope, previous: Membership | None, *, timeout: float = 60) -> Membership:
    """Exchange fresh agent contributions in the completed round's Store, before worker launch."""
    rank, size, store = info.rank, info.world_size, info.store
    require(type(rank) is int and type(size) is int and 0 <= rank < size, "invalid membership")
    deadline = time.monotonic() + timeout

    def exchange(stage: str, record: object) -> list:
        keys = [f"{PREFIX}/{stage}/{i}" for i in range(size)]
        body = encode(record)
        require(store.compare_set(keys[rank], b"", body) == body, "reused rendezvous key")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Elastic membership deadline exceeded")
        store.wait(keys, timedelta(seconds=remaining))
        rows = store.multi_get(keys)
        require(len(rows) == size and rows[rank] == body, "membership readback mismatch")
        return [json.loads(item) for item in rows]

    context = digest([PREFIX, asdict(scope), size])
    members = exchange("offer", [context, rank, secrets.token_hex(32), asdict(previous) if previous else None])
    prior: set[Membership] = set()
    seen: set[str] = set()
    for idx, (key, sender, nonce, old) in enumerate(members):
        require(key == context and type(sender) is int and sender == idx, "scope mismatch")
        require(is_digest(nonce) and nonce not in seen, "duplicate or invalid nonce")
        seen.add(nonce)
        if old is not None:
            prior.add(Membership(**old))
    require(len(prior) <= 1, "divergent survivor histories")
    last = next(iter(prior), None)
    # Only a surviving agent can carry a history. Even a reused run ID starts fresh otherwise.
    epoch = digest([PREFIX, members])
    result = Membership(last.owner if last else members[0][2], epoch, last.generation + 1 if last else 0)
    require(not last or last.epoch != result.epoch, "replayed epoch")
    ack = digest(asdict(result))
    require(exchange("ack", ack) == [ack] * size, "membership acknowledgement mismatch")
    return result


def _round_bootstrap(info: RendezvousInfo) -> RendezvousInfo:
    """Publish the existing agent TCPStore endpoint in each new rendezvous namespace."""
    cached = info.bootstrap_store_info
    addr = cached.master_addr if cached else None
    port = cached.master_port if cached else None
    if info.rank == 0:
        # build() would otherwise fall back to this host or an unrelated free port.
        require(
            isinstance(addr, str)
            and bool(addr)
            and not any(c.isspace() or c == "\x00" for c in addr)
            and type(port) is int
            and 0 < port <= 65535,
            "invalid rank-zero bootstrap endpoint",
        )
    # A newcomer waits for these keys inside c10d, before it can offer membership.
    # Surviving nonzero ranks may still have the old leader's endpoint cached.
    current = RendezvousStoreInfo.build(info.rank, info.store, local_addr=addr, server_port=port)
    return RendezvousInfo(info.store, info.rank, info.world_size, current)


def _clear() -> None:
    for key in KEYS:
        os.environ.pop(key, None)


class Agent(RendezvousHandler):
    def __init__(self, inner: RendezvousHandler, plan_sha256: str | None):
        self.inner = inner
        self.scope = Scope(inner.get_run_id(), ROLE, plan_sha256)
        self.previous: Membership | None = None

    def get_backend(self) -> str:
        return BACKEND

    @property
    def use_agent_store(self) -> bool:
        return self.inner.use_agent_store

    def next_rendezvous(self) -> RendezvousInfo:
        _clear()
        info = self.inner.next_rendezvous()
        require(self.get_run_id() == self.scope.run_id and self.use_agent_store, "run or store changed")
        info = _round_bootstrap(info)
        current = agree(info, self.scope, self.previous)
        os.environ.update(current.environment(self.scope, info.rank, info.world_size))
        self.previous = current
        return info

    def is_closed(self) -> bool:
        return self.inner.is_closed()

    def set_closed(self) -> None:
        self.inner.set_closed()

    def num_nodes_waiting(self) -> int:
        return self.inner.num_nodes_waiting()

    def get_run_id(self) -> str:
        return self.inner.get_run_id()

    def shutdown(self) -> bool:
        _clear()
        return self.inner.shutdown()


def create_handler(params: RendezvousParameters) -> Agent:
    _clear()
    plan = os.environ.get(ADMITTED) or None
    require(params.backend == BACKEND, "unexpected outer backend")
    require(is_digest(plan) or (plan is None and "TITANINFRA_PLAN" not in os.environ), "missing or invalid admission")
    c10d = RendezvousParameters(
        backend="c10d",
        endpoint=params.endpoint,
        run_id=params.run_id,
        min_nodes=params.min_nodes,
        max_nodes=params.max_nodes,
        local_addr=params.local_addr,
        **params.config,
    )
    return Agent(get_rendezvous_handler(c10d), plan)


if __name__ == "__main__":
    from torch.distributed.run import main

    rendezvous_handler_registry.register(BACKEND, create_handler)
    main()
