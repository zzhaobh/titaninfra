"""Named vLLM extensions present only on opt-in Mini single-split servers."""

import os

from .digest_extension import DigestWorker
from .inkling2_decode_split import install_decode_split, read_decode_split
from .inkling2_dspark import DSparkDigestWorker


class SingleSplitControl:
    """Install once before sampling. No planner or callable crosses the RPC boundary."""

    def titaninfra_install_single_split(self) -> dict:
        install_decode_split(self)
        return {**read_decode_split(self), "worker_pid": os.getpid()}

    def titaninfra_read_single_split(self) -> dict:
        return {**read_decode_split(self), "worker_pid": os.getpid()}


class SingleSplitDigestWorker(SingleSplitControl, DigestWorker):
    """Mini target without speculative decoding."""


class SingleSplitDSparkWorker(SingleSplitControl, DSparkDigestWorker):
    """The intervention only affects the target, never DSpark attention."""
