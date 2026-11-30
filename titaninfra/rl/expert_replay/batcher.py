"""R3 expert-replay Batcher: pack routing rows in upstream token order.

``ExpertReplayBatcher`` subclasses the upstream ``Batcher`` unchanged and
overrides only ``_pack_training_samples``: the token packing is the upstream
``super()`` call, then each sample's real routing rows (``token_ids[:-1]``,
i.e. ``token_ids.size - 1`` rows) land in exactly the upstream order —
per-sample padded to ``per_sample_pad_multiple`` with ``-1``, then a ``-1``
tail up to ``microbatch.input.numel()`` — and the packed tensor is injected as
the ``routed_experts`` model kwarg inside a :class:`RoutedExpertsReplayInput`.
Real IDs are preserved verbatim (all-zero IDs are legal routing); ``uint8``
artifacts (at most 256 experts) pack into ``torch.int16``, ``uint16`` into
``torch.int32``, so the ``-1`` padding is always representable. A sample
without routing, a row count that misaligns with its ``token_ids``, or a shape
inconsistent with the pinned ``ExpertReplayConfig`` raises ``ValueError``
instead of training without routing or silently zero-filling.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchtitan.rl.trainer.batcher import Batcher, TrainingMicrobatch
from torchtitan.rl.trainer.training_sample_builder import TrainingSample
from torchtitan.tools.utils import round_up

from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

__all__ = ["ExpertReplayBatcher"]


class ExpertReplayBatcher(Batcher):
    """Upstream ``Batcher`` that also packs captured MoE routing rows.

    Selected by the trainer service only when expert replay is enabled; the
    disabled run keeps the plain upstream ``Batcher`` with the exact legacy
    kwargs.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Batcher.Config):
        expert_replay: ExpertReplayConfig
        """The pinned routing topology (layers/top-k) and expert count."""

        def __post_init__(self) -> None:
            # Explicit base call: zero-argument super() fails in slots=True dataclasses.
            Batcher.Config.__post_init__(self)
            if not isinstance(self.expert_replay, ExpertReplayConfig):
                raise ValueError(
                    "expert_replay must be an ExpertReplayConfig, got "
                    f"{self.expert_replay!r}"
                )

    def __init__(self, config: Config, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._expert_replay = config.expert_replay

    def _pack_training_samples(
        self, training_samples: list[TrainingSample]
    ) -> TrainingMicrobatch:
        """Pack routing rows alongside the upstream-packed tokens.

        Real rows per sample are ``token_ids.size - 1`` (the upstream
        ``input_ids = raw[:-1]`` split); the per-sample extent rounds up with
        the Batcher's own ``per_sample_pad_multiple``, and the remaining tail
        up to ``microbatch.input.numel()`` is ``-1`` — the same layout the
        upstream token packing produces, so routing row ``i`` always describes
        packed token row ``i``.
        """
        microbatch = super()._pack_training_samples(training_samples)
        spec = self._expert_replay

        real_rows: list[int] = []
        routed: list[np.ndarray] = []
        for index, sample in enumerate(training_samples):
            rows = sample.token_ids.size - 1
            real_rows.append(rows)
            experts = (
                sample.routed_experts
                if isinstance(sample, ExpertReplayTrainingSample)
                else None
            )
            if experts is None:
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) is missing "
                    "routed_experts: expert replay is enabled, so every completion must "
                    "carry its captured routing rows"
                )
            array = np.asarray(experts)
            if array.ndim != 3 or array.shape[1:] != (
                spec.num_hidden_layers,
                spec.top_k,
            ):
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has routed "
                    f"expert shape {tuple(array.shape)!r}, expected "
                    f"(rows, {spec.num_hidden_layers}, {spec.top_k})"
                )
            if array.shape[0] != rows:
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has "
                    f"{array.shape[0]} routed expert rows for {rows} real tokens "
                    "(token_ids[:-1]): routing must align one row per input position"
                )
            routed.append(array)

        num_tokens = microbatch.input.numel()
        padded_rows = [round_up(rows, self._per_sample_pad_multiple) for rows in real_rows]
        tail = num_tokens - sum(padded_rows)
        assert tail >= 0, "routing rows cannot exceed the packed token count"

        # The wire contract pins uint8 for at most 256 experts and uint16
        # beyond, so the widest artifact dtype selects the packing dtype.
        pack_dtype = torch.int32 if any(a.dtype == np.uint16 for a in routed) else torch.int16
        packed = torch.full(
            (num_tokens, spec.num_hidden_layers, spec.top_k),
            -1,
            dtype=pack_dtype,
        )
        offset = 0
        for array, rows, padded in zip(routed, real_rows, padded_rows, strict=True):
            packed[offset : offset + rows] = torch.tensor(array, dtype=pack_dtype)
            offset += padded

        model_kwargs = dict(microbatch.model_kwargs)
        model_kwargs["routed_experts"] = RoutedExpertsReplayInput(packed)
        return dataclasses.replace(microbatch, model_kwargs=model_kwargs)
