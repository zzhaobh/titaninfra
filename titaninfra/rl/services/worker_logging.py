"""Shared logging configuration for Monarch-spawned RL worker processes.

Monarch-spawned procs (rollout workers, environment actors) configure no
Python logging of their own: with no handler on the worker's module logger
or the root, INFO records fall to ``logging.lastResort`` (WARNING) and die
in-process before ever reaching the fd Monarch forwards to the driver
console. :func:`configure_worker_logging` is the one idempotent seam every
worker-side service uses so its structured event lines reach stderr exactly
once; it is called at service construction, never at import time.

The contract is deliberately minimal: lower the given logger to INFO, then —
only when neither the logger nor the root logger has any handler — attach
exactly one ``StreamHandler`` with a bare ``%(message)s`` format (the exact
line shape the session verifiers parse) and disable propagation so each line
is emitted once, never doubled through the root. An existing handler setup
(an application root handler, pytest caplog) is left completely untouched:
nothing is added and propagation is unchanged. Separate worker kinds keep
separate module loggers in separate processes; this module only centralizes
the handler discipline so they cannot drift apart. No Monarch, vLLM,
TorchStore, torch or external-RL-framework imports.
"""

from __future__ import annotations

import logging

__all__ = ["configure_worker_logging"]


def configure_worker_logging(logger: logging.Logger) -> None:
    """Configure one worker logger so its INFO lines reach stderr exactly once.

    Idempotent: repeat calls never add a second handler. When the logger or
    the root logger already carries any handler, nothing is added and
    propagation is left unchanged, so application logging setups and pytest
    caplog keep working exactly as before.
    """
    logger.setLevel(logging.INFO)
    if logger.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
