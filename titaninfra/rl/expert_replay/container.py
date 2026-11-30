"""Packed routed-experts forward input and its SPMD annotation.

``RoutedExpertsReplayInput`` wraps the one packed routing tensor of a
microbatch — ``(num_microbatch_tokens, num_hidden_layers, top_k)`` with ``-1``
on every padded row — and rides to the model inside the microbatch's
``model_kwargs`` under the ``routed_experts`` key. Upstream moving
(``TokenizedTrainingMicrobatch.to_input_dict``) only touches tensors, so the
container carries its own ``to(device)``; the ``spmd_types`` backend drives
non-tensor inputs through the ``SpmdAnnotatedInput`` protocol, which this
container implements by asserting the same token placement the decoder gives
``input_ids`` — the token (first) dimension is the packed sequence dim, the
layer/top-k dims are carried along. Both torchtitan-dependent imports stay
inside the methods so this module imports on a CPU-only host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["RoutedExpertsReplayInput"]


@dataclass(frozen=True, slots=True)
class RoutedExpertsReplayInput:
    """Non-tensor forward kwarg holding the packed routing tensor.

    ``tensor`` is ``(num_microbatch_tokens, num_hidden_layers, top_k)``;
    ``-1`` marks rows with no routing (per-sample padding and the microbatch
    tail), so the signed dtype is part of the contract, never uint.
    """

    tensor: torch.Tensor

    def annotate_spmd_types(self) -> None:
        """Assert the decoder token-id placement on the packed tensor.

        Lazy imports keep this module importable without torchtitan; the
        annotation matches how the upstream model types its ``(tokens,)``
        inputs (sequence dim sharded over DP/CP, TP replicated), applied to
        the leading token dimension of this rank-3 tensor. The placement's
        partition spec describes only the token dim (rank-1 upstream), so it
        is extended with explicit ``None`` (replicated) entries to the tensor
        rank: spmd_types requires ``len(partition_spec) == tensor.ndim`` and
        forbids passing a ``SpmdType`` together with a separate spec.
        """
        import spmd_types as spmd
        from torchtitan.models.common.decoder_sharding import token_id_placement

        placement = token_id_placement()
        spec = placement.partition_spec
        if self.tensor.ndim < len(spec):
            raise ValueError(
                f"routed experts tensor of rank {self.tensor.ndim} cannot carry "
                f"the token partition spec of length {len(spec)}"
            )
        spmd.assert_type(
            self.tensor,
            placement.local_type,
            partition_spec=spmd.PartitionSpec(
                *spec,
                *((None,) * (self.tensor.ndim - len(spec))),
            ),
        )

    def to(self, device: Any, **kwargs: Any) -> torch.Tensor:
        """The packed routing tensor moved to ``device`` (the container itself
        is not a tensor, so upstream device moving never touches it)."""
        return self.tensor.to(device, **kwargs)
