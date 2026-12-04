"""RL scheduling layer: synchronous and pipelined rollout/train controllers.

The controllers own the update transaction state machine and the rollout
scheduling policies. Import the concrete modules directly
(``titaninfra.rl.scheduling.controller`` / ``titaninfra.rl.scheduling.pipelined``);
this package deliberately re-exports nothing so a single canonical path per
name exists.
"""
