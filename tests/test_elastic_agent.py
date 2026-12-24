"""CPU only. Each participant has its own TCPStore connection."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from functools import partial
from unittest.mock import Mock

import pytest
import torch.distributed as dist
from torch.distributed.elastic.rendezvous.api import RendezvousInfo, RendezvousParameters, RendezvousStoreInfo

from titaninfra.planning import _elastic_launch
from titaninfra.planning._elastic_launch import BACKEND, agree, create_handler
from titaninfra.planning.elastic_agent import ADMITTED, KEYS, PREFIX, Membership, Scope, worker_membership

SCOPE = Scope("same-job-name", "rank", "a" * 64)
OLD = Membership("1" * 64, "2" * 64, 4)


@pytest.fixture
def group():
    host = "127.0.0.1"
    server = dist.TCPStore(host, 0, None, True, timeout=timedelta(seconds=8), wait_for_workers=False)

    def build(name, size):
        nodes = []
        for rank in range(size):
            client = dist.TCPStore(host, server.port, None, False, timeout=timedelta(seconds=8))
            store = dist.PrefixStore(name, client)
            nodes.append(RendezvousInfo(store, rank, size, RendezvousStoreInfo(host, server.port)))
        return nodes

    return build


def _collect(group, label, histories, scopes=None, error=None):
    nodes = group(label, len(histories))
    scopes = scopes or [SCOPE] * len(nodes)
    with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
        calls = [
            executor.submit(agree, info, scope, before, timeout=5)
            for info, scope, before in zip(nodes, scopes, histories, strict=True)
        ]
        if error:
            for call in calls:
                with pytest.raises(ValueError, match=error):
                    call.result(timeout=10)
            return None
        (one,) = set(call.result(timeout=10) for call in calls)
        return one


def test_growth_shrink_retry_and_job_name_reuse(group):
    first = _collect(group, "first", [None, None])
    bigger = _collect(group, "bigger", [None, first, first])
    smaller = _collect(group, "smaller", [bigger])
    retry = _collect(group, "retry", [smaller])
    series = (first, bigger, smaller, retry)
    assert [m.generation for m in series] == [0, 1, 2, 3]
    assert len({m.owner for m in series}) == 1
    assert len({m.epoch for m in series}) == 4
    fresh = _collect(group, "fresh", [None, None])
    assert fresh.generation == 0 and fresh.owner != first.owner


@pytest.mark.parametrize(
    "foreign",
    [replace(OLD, generation=3), replace(OLD, owner="3" * 64), replace(OLD, epoch="3" * 64)],
)
def test_inconsistent_survivors_fail_on_every_member(group, foreign):
    _collect(group, "history", [OLD, foreign, None], error="divergent survivor histories")


@pytest.mark.parametrize(
    "foreign",
    [replace(SCOPE, role="other"), replace(SCOPE, run_id="other"), replace(SCOPE, plan_sha256=None)],
)
def test_inconsistent_admission_fails_on_every_member(group, foreign):
    _collect(group, "scope", [None, None], [SCOPE, foreign], error="scope mismatch")


def test_store_reuse_stale_ack_and_absent_member(group):
    _collect(group, "same", [None])
    _collect(group, "same", [None], error="reused rendezvous key")
    node = group("receipt", 1)[0]
    node.store.set(f"{PREFIX}/ack/0", "old")
    with pytest.raises(ValueError, match="reused rendezvous key"):
        agree(node, SCOPE, None)
    with pytest.raises(dist.DistStoreError):
        agree(group("missing", 2)[0], SCOPE, None, timeout=1.5)


@pytest.fixture
def worker(monkeypatch):
    for key in (*KEYS, ADMITTED):
        monkeypatch.delenv(key, raising=False)
    for key, value in {
        "TORCHELASTIC_RUN_ID": SCOPE.run_id,
        "TORCHELASTIC_USE_AGENT_STORE": "True",
        "TORCHELASTIC_RESTART_COUNT": "0",
        "ROLE_NAME": "rank",
        "RANK": "3",
        "LOCAL_RANK": "1",
        "LOCAL_WORLD_SIZE": "2",
        "GROUP_WORLD_SIZE": "2",
        "GROUP_RANK": "1",
        "WORLD_SIZE": "4",
    }.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_worker_requires_complete_current_proof(worker):
    assert worker_membership(SCOPE.plan_sha256) is None
    worker.setenv(ADMITTED, SCOPE.plan_sha256)
    with pytest.raises(ValueError, match="missing agent proof"):
        worker_membership(SCOPE.plan_sha256)
    for key, value in OLD.environment(SCOPE, 1, 2).items():
        worker.setenv(key, value)
    assert worker_membership(SCOPE.plan_sha256) == OLD
    worker.setenv("TORCHELASTIC_RESTART_COUNT", "9")
    assert worker_membership(SCOPE.plan_sha256) == OLD
    for key in (*KEYS, ADMITTED):
        with worker.context() as changed, pytest.raises(ValueError):
            changed.delenv(key)
            worker_membership(SCOPE.plan_sha256)
    for key, value in (
        (KEYS[0], "7" * 64),
        (KEYS[1], "7" * 64),
        (KEYS[2], "5"),
        (KEYS[2], "04"),
        (KEYS[3], ""),
        ("TORCHELASTIC_RUN_ID", "other"),
        ("ROLE_NAME", "other"),
        ("GROUP_RANK", "0"),
        ("WORLD_SIZE", "8"),
    ):
        with worker.context() as changed, pytest.raises(ValueError):
            changed.setenv(key, value)
            worker_membership(SCOPE.plan_sha256)
    with pytest.raises(ValueError, match="admitted plan mismatch"):
        worker_membership("d" * 64)
    worker.setenv(ADMITTED, "d" * 64)
    with pytest.raises(ValueError, match="binding mismatch"):
        worker_membership("d" * 64)
    with pytest.raises(ValueError, match="invalid generation"):
        Membership(OLD.owner, OLD.epoch, True)


@pytest.mark.parametrize("survivor", [0, 1], ids=["cached-leader", "new-leader"])
def test_bootstrap_precedes_membership_and_refreshes_survivors(group, worker, survivor):
    nodes = group("rejoin", 2)
    live, peer = nodes[survivor], nodes[1 - survivor]
    current = peer.bootstrap_store_info
    assert current is not None
    # The existing rank zero keeps its TCPStore. A demoted leader still
    # carries the old server until it reads this round's published endpoint.
    cached = RendezvousStoreInfo("old.invalid", 12345) if survivor else current
    inner = Mock(use_agent_store=True)
    inner.get_run_id.return_value = SCOPE.run_id
    inner.next_rendezvous.return_value = RendezvousInfo(live.store, survivor, 2, cached)
    agent = _elastic_launch.Agent(inner, SCOPE.plan_sha256)
    agent.previous = OLD
    worker.setattr(_elastic_launch, "agree", partial(agree, timeout=5))

    def newcomer():
        # This is the blocking step in c10d before a fresh agent returns to our wrapper.
        endpoint = RendezvousStoreInfo.build(
            peer.rank, peer.store, local_addr=current.master_addr, server_port=current.master_port
        )
        assert endpoint == current
        return agree(peer, SCOPE, None, timeout=5)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            joined = pool.submit(newcomer)
            result = agent.next_rendezvous()
            assert joined.result(timeout=10) == agent.previous
    finally:
        agent.shutdown()
    assert agent.previous is not None
    assert agent.previous.owner == OLD.owner and agent.previous.generation == OLD.generation + 1
    assert (result.rank, result.world_size, result.store) == (survivor, 2, live.store)
    assert result is not inner.next_rendezvous.return_value
    assert result.bootstrap_store_info == current
    assert inner.next_rendezvous.return_value.bootstrap_store_info == cached


@pytest.mark.parametrize(
    "addr,port",
    [("", 12345), ("a b", 12345), ("localhost", 0), ("localhost", -1), ("localhost", 65536), ("localhost", True)],
)
def test_rank_zero_never_invents_a_bootstrap_endpoint(group, addr, port):
    store = group("bad-endpoint", 1)[0].store
    info = RendezvousInfo(store, 0, 1, RendezvousStoreInfo(addr, port))
    with pytest.raises(ValueError, match="invalid rank-zero bootstrap endpoint"):
        _elastic_launch._round_bootstrap(info)
    for key in (RendezvousStoreInfo.MASTER_ADDR_KEY, RendezvousStoreInfo.MASTER_PORT_KEY):
        assert not store.check([key])


def test_agent_keeps_only_its_own_history(group, worker):
    worker.setenv("TITANINFRA_PLAN", "must-not-be-reopened")
    params = RendezvousParameters(BACKEND, "leader:29400", SCOPE.run_id, 1, 4, local_addr="host", join_timeout=70)
    inner = Mock(use_agent_store=True)
    inner.get_run_id.return_value = SCOPE.run_id
    inner.next_rendezvous.side_effect = [group("first", 1)[0], group("second", 1)[0]]
    create = Mock(return_value=inner)
    worker.setattr(_elastic_launch, "get_rendezvous_handler", create)
    with pytest.raises(ValueError, match="missing or invalid admission"):
        create_handler(params)
    create.assert_not_called()
    worker.setenv(ADMITTED, SCOPE.plan_sha256)
    for key, value in OLD.environment(SCOPE, 1, 2).items():
        worker.setenv(key, value)
    worker.setenv("GROUP_RANK", "0")
    worker.setenv("GROUP_WORLD_SIZE", "1")
    worker.setenv("RANK", "1")
    worker.setenv("WORLD_SIZE", "2")
    agent = create_handler(params)
    assert agent.get_backend() == BACKEND
    base = create.call_args.args[0]
    assert base.backend == "c10d" and base.endpoint == params.endpoint and base.local_addr == params.local_addr
    assert (base.run_id, base.min_nodes, base.max_nodes, base.config) == (SCOPE.run_id, 1, 4, params.config)
    agent.next_rendezvous()
    first = worker_membership(SCOPE.plan_sha256)
    assert first.generation == 0 and first.owner != OLD.owner
    agent.next_rendezvous()
    second = worker_membership(SCOPE.plan_sha256)
    assert second.generation == 1 and second.owner == first.owner and second.epoch != first.epoch
    agent.shutdown()
    inner.shutdown.assert_called_once()
    with pytest.raises(ValueError, match="missing agent proof"):
        worker_membership(SCOPE.plan_sha256)
