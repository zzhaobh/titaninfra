"""RL runtime layer: the Monarch-backed runtime and its thin actors.

Import the concrete modules directly (``titaninfra.rl.runtime.monarch`` /
``titaninfra.rl.runtime.actors``); this package deliberately re-exports
nothing so a single canonical path per name exists. Heavy backends (Monarch,
torch, vLLM) stay lazily imported inside the modules' spawn/build functions.
"""
