"""RL diagnostics layer: rollout summaries, train metrics and stability gates.

Import the concrete modules directly (``titaninfra.rl.diagnostics.rollouts``,
``train_metrics``, ``loss_observer``, ``logprob_ulp``, ``stability``); this
package deliberately re-exports nothing so a single canonical path per name
exists. Everything here is pure stdlib over the frozen domain records.
"""
