"""Read back compatible metric values without changing their precision or reducing them."""

import sys
from collections.abc import Sequence


def read_cuda_scalars(values: Sequence[object]) -> list[float] | None:
    """Return ordered floats in one host transfer or leave conversion to the caller.

    Keep NaNs and infinities intact. Singletons, mixed precision, non-scalar
    tensors and tensor subclasses keep the caller's existing conversion path.
    """
    if len(values) < 2:
        return None
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    first = values[0]
    if type(first) is not torch.Tensor or first.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        return None
    for value in values:
        if (
            type(value) is not torch.Tensor
            or not value.is_cuda
            or value.layout != torch.strided
            or value.is_nested
            or value.ndim != 0
            or value.requires_grad
            or value.device != first.device
            or value.dtype != first.dtype
        ):
            return None
    return torch.stack(values).cpu().tolist()
