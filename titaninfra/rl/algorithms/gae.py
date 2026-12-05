"""Pure deterministic GAE for the actor-critic PPO arm.

The typed config lives in :mod:`titaninfra.rl.config` (``CriticConfig``);
this module is the hand-checkable math only: flat one-dimensional NumPy
arrays in, flat arrays out, no torch/backend imports.

``compute_gae`` runs the standard backwards recursion over ONE continuous
token stream (a single turn or a stitched multi-turn episode — there is no
per-turn reset, so values bootstrap across user/env spans):

    delta[t] = rewards[t] + gamma * next_v[t] - values[t]
    gae[t]   = delta[t] + gamma * lam * gae[t + 1]

where ``next_v[t]`` is ``values[t + 1]`` for every position except the last.
The final position bootstraps from zero when the episode terminated and from
its own visible value when it was truncated (e.g. by a length budget). The
episode reward is expected at the final completion action position; other
positions simply carry zero reward.

Returns are the UNNORMALIZED gae plus the values. Advantages are optionally
normalized over assistant positions only (population mean/std, ddof=0, with
the std floored at ``epsilon`` so a degenerate stream can never divide by
zero). Positions outside ``response_mask`` (prompt/user/env tokens) are zero
in all three outputs — they carry no policy or value target — but they stay
inside the recursion, which is what makes the stream continuous.

The contract is loud: empty streams, empty responses (no assistant tokens),
non-finite rewards/values/scalars, shape or dtype mismatches and
out-of-domain scalars raise ``ValueError`` before any training consumes the
result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["GAEOutput", "compute_gae"]


@dataclass(frozen=True)
class GAEOutput:
    """GAE targets for one continuous stream, aligned with its positions.

    ``advantages`` are the (optionally normalized) gae values, ``returns``
    the unnormalized gae plus values and ``old_values`` the behavior value
    predictions; positions outside the response mask are zero in all three.
    Arrays are float64 and never share memory with the inputs.
    """

    advantages: np.ndarray
    returns: np.ndarray
    old_values: np.ndarray


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    *,
    response_mask: np.ndarray,
    terminated: bool,
    gamma: float,
    lam: float,
    normalize: bool,
    epsilon: float,
) -> GAEOutput:
    """Compute GAE advantages/returns/old values for one continuous stream.

    ``rewards``, ``values`` and ``response_mask`` are one-dimensional NumPy
    arrays of identical length covering every position of the stream;
    ``response_mask`` (strict bool dtype) selects the assistant positions
    that carry policy/value targets. ``terminated`` distinguishes a terminal
    episode (final next value is zero) from a truncated one (final next value
    is the last visible value). ``normalize`` mean-centers and scales the
    advantages by the population std over masked positions, floored at
    ``epsilon``; returns and old values are never normalized.
    """
    rewards = _require_vector("rewards", rewards)
    values = _require_vector("values", values)
    mask = _require_vector("response_mask", response_mask)
    if mask.dtype != np.bool_:
        raise ValueError(
            f"response_mask must have bool dtype, got {mask.dtype}"
        )
    if rewards.shape != values.shape or rewards.shape != mask.shape:
        raise ValueError(
            "rewards, values and response_mask must share one shape, got "
            f"{rewards.shape}, {values.shape} and {mask.shape}"
        )
    if rewards.shape[0] == 0:
        raise ValueError("compute_gae requires at least one position")
    if not bool(mask.any()):
        raise ValueError(
            "response_mask selects no assistant positions (empty response): "
            "the stream carries no policy/value target"
        )
    rewards = rewards.astype(np.float64, copy=False)
    values = values.astype(np.float64, copy=False)
    if not (bool(np.isfinite(rewards).all()) and bool(np.isfinite(values).all())):
        raise ValueError("rewards and values must be finite")
    terminated = _require_bool("terminated", terminated)
    normalize = _require_bool("normalize", normalize)
    gamma = _require_unit_interval("gamma", gamma)
    lam = _require_unit_interval("lam", lam)
    epsilon = _require_positive("epsilon", epsilon)

    length = rewards.shape[0]
    gae = np.empty(length, dtype=np.float64)
    gae_next = 0.0
    for position in range(length - 1, -1, -1):
        if position == length - 1:
            next_v = 0.0 if terminated else float(values[position])
        else:
            next_v = float(values[position + 1])
        delta = float(rewards[position]) + gamma * next_v - float(values[position])
        gae_next = delta + gamma * lam * gae_next
        gae[position] = gae_next

    advantages = np.zeros(length, dtype=np.float64)
    masked_gae = gae[mask]
    if normalize:
        mean = float(masked_gae.mean())
        std = float(masked_gae.std())  # population std (ddof=0)
        advantages[mask] = (masked_gae - mean) / max(std, epsilon)
    else:
        advantages[mask] = masked_gae
    returns = np.zeros(length, dtype=np.float64)
    returns[mask] = masked_gae + values[mask]
    old_values = np.zeros(length, dtype=np.float64)
    old_values[mask] = values[mask]
    return GAEOutput(advantages=advantages, returns=returns, old_values=old_values)


def _require_vector(name: str, value: np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be a NumPy ndarray, got {type(value).__name__}")
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {value.shape}")
    return value


def _require_bool(name: str, value: bool) -> bool:
    # bool first: 1/0 are ints, never flags; np.bool_ is the one array-scalar
    # spelling admitted because callers naturally hold numpy masks.
    if isinstance(value, np.bool_):
        return bool(value)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _require_finite_number(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_unit_interval(name: str, value: float) -> float:
    number = _require_finite_number(name, value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return number


def _require_positive(name: str, value: float) -> float:
    number = _require_finite_number(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number
