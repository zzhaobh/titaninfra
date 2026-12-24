import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist

from titaninfra.checkpointing.grain import Selection, discover


def test_repeated_discovery_before_init():
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", "-m", __name__]
    with subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}) as proc:
        try:
            assert proc.wait(timeout=90) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=40)


def worker():
    assert not dist.is_initialized()
    rendezvous = dist.rendezvous("env://", timeout=timedelta(seconds=20))
    gate, rank, size = next(rendezvous)
    assert size == 2
    first = Selection(Path("step-1"))
    second = Selection(Path("step-2"))
    assert discover(lambda: first) == first

    from titaninfra.checkpointing._generation import WriterGeneration

    writer = WriterGeneration("a" * 64, "b" * 64, 1, "c" * 64)
    before = os.environ["TORCHELASTIC_RESTART_COUNT"]
    try:
        os.environ["TORCHELASTIC_RESTART_COUNT"] = str(rank)
        admitted = discover(lambda: first, writer=writer)
        assert admitted.path == first.path and admitted.writer == writer
    finally:
        os.environ["TORCHELASTIC_RESTART_COUNT"] = before

    def select():
        if rank == 0:
            gate.set("entered", "1")
        else:
            gate.wait(["entered"])
            # A stale result lets rank 0 finish before we publish our new choice.
            try:
                gate.wait(["returned"], timedelta(seconds=2))
            except dist.DistStoreError:
                pass
            else:
                pytest.fail("rank 0 finished discovery before rank 1 published step-2")
        return second

    try:
        assert discover(select) == second
    finally:
        if rank == 0:
            gate.set("returned", "1")

    with pytest.raises(ValueError, match="inconsistent Grain FULL checkpoint"):
        discover(lambda: first if rank else second)

    def broken():
        if rank == 1:
            raise OSError("unreadable receipt")
        return second

    with pytest.raises(ValueError, match="rank 1: OSError: unreadable receipt"):
        discover(broken)
    assert discover(lambda: first) == first
    assert not dist.is_initialized()


if __name__ == "__main__":
    worker()
