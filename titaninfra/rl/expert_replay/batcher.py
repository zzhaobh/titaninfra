"""R3 expert-replay batch builder: pack routing rows in upstream token order.

``ExpertReplayBatcher`` subclasses upstream ``Batcher`` and
overrides only ``_pack_training_samples``: the token packing is the upstream
``super()`` call, then each sample's real routing rows (``token_ids[:-1]``,
i.e. ``token_ids.size - 1`` rows) land in exactly the upstream order —
per-sample padded to ``per_sample_pad_multiple`` with ``-1``, then a ``-1``
tail up to ``microbatch.input.numel()`` — and the packed tensor is injected as
the ``routed_experts`` model kwarg inside a :class:`RoutedExpertsReplayInput`.
Column ``slot`` of the packed tensor's layer axis is visit slot ``slot``
(physical layer index for non-loop models; ``layer_visit_ids`` visit index for
loop models, so each loop stage has its own column). Real IDs are preserved
verbatim (all-zero IDs are legal routing); ``uint8`` artifacts pack into
``torch.int16``, ``uint16`` into ``torch.int32``, so the ``-1`` padding is always
representable. A sample without routing, a row count that misaligns with its
``token_ids``, or a shape inconsistent with the pinned ``ExpertReplayConfig``
raises ``ValueError`` instead of training without routing or silently
zero-filling.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchtitan.rl.trainer.batcher import (
    Batcher,
    TrainingMicrobatch,
)
from torchtitan.rl.trainer.training_sample_builder import TrainingSample
from torchtitan.tools.utils import round_up

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample, ResponseOriginRange

__all__ = ["ExpertReplayBatcher"]


@dataclass(kw_only=True, slots=True)
class _ResponseOriginMicrobatch(TrainingMicrobatch):
    response_spans: tuple[PackedResponseSpan, ...]


class ExpertReplayBatcher(Batcher):
    """Upstream ``Batcher`` that also packs captured MoE routing rows.

    Selected by the trainer service only when expert replay is enabled; the
    disabled run keeps the plain upstream builder with the exact legacy
    kwargs.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Batcher.Config):
        expert_replay: ExpertReplayConfig
        """The pinned routing topology (route columns/top-k) and expert count."""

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
        the builder's own ``per_sample_pad_multiple``, and the remaining tail
        up to ``microbatch.input.numel()`` is ``-1`` — the same layout the
        upstream token packing produces, so routing row ``i`` always describes
        packed token row ``i``.
        """
        microbatch = super()._pack_training_samples(training_samples)
        spec = self._expert_replay
        num_route_layers = spec.num_route_layers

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
                num_route_layers,
                spec.top_k,
            ):
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has routed "
                    f"expert shape {tuple(array.shape)!r}, expected "
                    f"(rows, {num_route_layers}, {spec.top_k})"
                )
            if array.shape[0] != rows:
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has "
                    f"{array.shape[0]} routed expert rows for {rows} real tokens "
                    "(token_ids[:-1]): routing must align one row per input position"
                )
            if array.dtype.name not in ("uint8", "uint16"):
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has routed "
                    f"expert dtype {array.dtype!r}, expected uint8 or uint16"
                )
            if array.size and int(array.max()) >= spec.num_experts:
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has routed "
                    f"expert ID {int(array.max())} outside [0, {spec.num_experts})"
                )
            routed.append(array)

        num_tokens = microbatch.input.numel()
        padded_rows = [round_up(rows, self._per_sample_pad_multiple) for rows in real_rows]
        tail = num_tokens - sum(padded_rows)
        assert tail >= 0, "routing rows cannot exceed the packed token count"

        # The wire contract pins uint8 for at most 256 experts and uint16
        # beyond, so the widest artifact dtype selects the packing dtype.
        pack_dtype = torch.int32 if any(a.dtype.name == "uint16" for a in routed) else torch.int16
        packed = torch.full(
            (num_tokens, num_route_layers, spec.top_k),
            -1,
            dtype=pack_dtype,
        )
        offset = 0
        spans = []
        for sample, array, rows, padded in zip(training_samples, routed, real_rows, padded_rows, strict=True):
            native_dtype = np.uint16 if array.dtype.name == "uint16" else np.uint8
            packed[offset : offset + rows] = torch.tensor(array.astype(native_dtype, copy=False), dtype=pack_dtype)
            origins = getattr(sample, "response_origins", ())
            if origins:
                previous_stop = 0
                for origin in origins:
                    if not isinstance(origin, ResponseOriginRange) or not (
                        previous_stop <= origin.start < origin.stop <= rows
                    ):
                        raise ValueError("R3 response origin does not identify a packed label interval")
                    spans.append(
                        PackedResponseSpan(
                            offset + origin.start,
                            offset + origin.stop,
                            origin.request_id,
                            turn_index=origin.turn_index,
                            segment_index=origin.segment_index,
                            behavior_version=origin.behavior_version,
                        )
                    )
                    previous_stop = origin.stop
            else:
                # Keep compatibility with older callers that attach the first
                # label offset only. New training documents use response_origins.
                origin = getattr(sample, "response_origin", None)
                if origin is not None:
                    request_id, first_label = origin
                    if not 0 <= first_label < rows or not request_id:
                        raise ValueError("R3 response origin does not identify a packed label interval")
                    version = getattr(sample, "max_policy_version", None)
                    min_version = getattr(sample, "min_policy_version", None)
                    spans.append(
                        PackedResponseSpan(
                            offset + first_label,
                            offset + rows,
                            request_id,
                            turn_index=getattr(sample.rollout_id, "turn_id", None),
                            segment_index=0,
                            behavior_version=version if version == min_version else None,
                        )
                    )
            offset += padded

        model_kwargs = dict(microbatch.model_kwargs)
        model_kwargs["routed_experts"] = RoutedExpertsReplayInput(packed)
        microbatch = dataclasses.replace(microbatch, model_kwargs=model_kwargs)
        if not spans:
            return microbatch
        return _ResponseOriginMicrobatch(
            **{field.name: getattr(microbatch, field.name) for field in dataclasses.fields(microbatch)},
            response_spans=tuple(spans),
        )
