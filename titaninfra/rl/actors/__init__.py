"""Thin Monarch actor layer for the synchronous P2 RL run.

Actor modules under this package wrap standalone services with Monarch
concurrent endpoints. They must never import ``vllm``: the vLLM server is a
separate subprocess owned by :class:`~titaninfra.rl.actors.monarch.VLLMServerProcess`
and controlled purely over the HTTP contract in ``titaninfra.rl.backends.vllm``.
"""

from __future__ import annotations
