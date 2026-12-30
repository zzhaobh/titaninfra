"""Arithmetic shared by FP32 logprob and BF16 publication measurements."""

import math

import torch

# Both formats have eight exponent bits. Each caller supplies its fraction width.
_MIN_NORMAL = 2.0**-126


def scalar_spacing(value: float, *, mantissa_bits: int) -> float:
    """Grid spacing at a finite value, including zero and subnormals."""
    magnitude = abs(value)
    if magnitude < _MIN_NORMAL:
        return math.ldexp(_MIN_NORMAL, -mantissa_bits)
    _, exponent = math.frexp(magnitude)
    return math.ldexp(1.0, exponent - 1 - mantissa_bits)


def tensor_spacing(values: torch.Tensor, *, mantissa_bits: int) -> torch.Tensor:
    """Elementwise spacing of finite reference values, computed in float64."""
    magnitude = values.detach().to(torch.float64).abs()
    _, exponent = torch.frexp(magnitude)
    ulp = torch.exp2((exponent - 1 - mantissa_bits).to(torch.float64))
    return torch.where(magnitude < _MIN_NORMAL, math.ldexp(_MIN_NORMAL, -mantissa_bits), ulp)


def sorted_quantile(sorted_values: torch.Tensor, q: float) -> float:
    """Deterministic linear-interpolation quantile of a 1-D sorted tensor."""
    count = sorted_values.numel()
    if count == 1:
        return float(sorted_values[0])
    position = q * (count - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, count - 1)
    fraction = position - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)
