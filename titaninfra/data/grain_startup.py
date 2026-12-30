"""Share verified local index references during one Grain launch, never in a checkpoint."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

from titaninfra.data import grain_index
from titaninfra.data.grain_cache import cache_directory
from titaninfra.data.grain_index import IndexSession


def _replica(cfg, directory: Path | None) -> str | None:
    """Nominate peers only. Each reader still validates every file stamp in IndexSession."""
    scope = grain_index.storage_scope()
    if not scope or directory is None:
        return None
    try:
        stat = directory.stat()
    except OSError:
        return None
    sources = [(str(Path(s.local).resolve()), s.remote, s.split, s.resolve_stream_id()) for s in cfg.streams]
    key = (scope, os.geteuid(), str(directory.resolve()), stat.st_dev, stat.st_ino, sources)
    return sha256(json.dumps(key).encode()).hexdigest()


def _open(cfg, opener, rank, collect):
    opened = None

    def prepare():
        root = cache_directory("index-v1", cfg.streams)
        cfg.index_directory = str(root) if root is not None else None
        return _replica(cfg, root) if collect is not None else None

    def resolve(refs):
        nonlocal opened
        if cfg.index_directory is None:
            cfg.index_refs = ()
            opened = opener(cfg)
            return None
        session = IndexSession(cfg.index_directory, refs=refs)
        opened = opener(cfg, index=session)
        cfg.index_refs = tuple(session.refs)
        return session

    if collect is None:
        prepare()
        resolve(cfg.index_refs)
        return opened

    # The same three exchanges on all ranks, including singleton replicas and
    # cache misses. Failures in either phase propagate before the next collective.
    replicas = collect(prepare)
    key = replicas[rank]
    leader = replicas.index(key) if key is not None else rank

    def verify():
        if rank == leader:
            session = resolve(cfg.index_refs)
            if key is not None and replicas.count(key) > 1:
                return session.export()
        return None

    references = collect(verify)

    def follow():
        if rank != leader:
            resolve(IndexSession.decode(references[leader]))

    collect(follow)
    return opened


def _before_process_group(cfg, opener, dist):
    # As in checkpoint discovery, use the launcher's store without taking
    # ownership of TorchTitan's default process group. Every call gets fresh
    # keys, even when a previous attempt in this agent failed mid-verification.
    rendezvous = dist.rendezvous("env://", timeout=timedelta(minutes=10))
    store, rank, size = next(rendezvous)
    restart = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    store = dist.PrefixStore(f"grain-index/{restart}", store)
    ordinal = store.add(f"round/{rank}", 1)
    store = dist.PrefixStore(f"rounds/{ordinal}", store)
    phase = 0

    def collect(fn):
        nonlocal phase
        phase += 1
        try:
            packet = json.dumps((None, fn()))
        except Exception as exc:
            packet = json.dumps((f"rank {rank}: {type(exc).__name__}: {exc}", None))
        store.set(f"{phase}/{rank}", packet)
        packets = [json.loads(store.get(f"{phase}/{i}")) for i in range(size)]
        for error, _ in packets:
            if error:
                raise ValueError(error)
        return [value for _, value in packets]

    try:
        return _open(cfg, opener, rank, collect)
    finally:
        # A rank-owned store must remain alive until peers have read the last result.
        store.set(f"done/{rank}", "1")
        store.wait([f"done/{i}" for i in range(size)])
        # Agent stores survive subsequent launches. Release potentially large
        # reference lists after all ranks have acknowledged their final read.
        if rank == 0 and phase >= 2:
            for i in range(size):
                store.delete_key(f"2/{i}")


def resolve_sources(cfg, opener, *, distributed: bool = False, group=None):
    """Resolve local streams, carrying only short-lived references into later readers.

    Standalone config construction is local even under a launcher environment.
    The ordinary training entry opts into pre-PG coordination. The loader later
    provides its existing CPU control group, including for direct loader builds.
    """
    if distributed and group is None:
        import torch.distributed as dist

        if dist.is_initialized():
            from titaninfra.data.grain_workers import Group

            group = Group()
        elif int(os.getenv("WORLD_SIZE", "1")) > 1:
            return _before_process_group(cfg, opener, dist)
    if group is not None and group.size > 1:
        return _open(cfg, opener, group.rank, group.collect)
    return _open(cfg, opener, 0, None)
