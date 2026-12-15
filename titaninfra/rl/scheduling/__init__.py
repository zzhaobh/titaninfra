"""RL scheduling layer: synchronous, pipelined and bounded-async controllers.

The controllers own the update transaction state machine and the rollout
scheduling policies. Import the concrete modules directly
(``titaninfra.rl.scheduling.controller`` / ``titaninfra.rl.scheduling.pipelined``
/ ``titaninfra.rl.scheduling.async_controller``); this package deliberately
re-exports nothing so a single canonical path per name exists.
"""
