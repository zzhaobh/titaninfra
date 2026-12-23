"""Actor-critic batch builder: pack value fields in the upstream token order.

``ActorCriticBatcher`` subclasses the upstream ``TrainingBatchBuilder`` unchanged
and overrides only ``_pack_training_samples``: the token packing is the upstream
``super()`` call, then each sample's ``rewards``/``returns``/``old_values``
land in EXACTLY the upstream order — per-sample ``field[1:]`` (the same shift
as ``advantages``: packed row ``i`` carries the field of sample position
``i + 1``), ``0.0`` padding up to ``per_sample_pad_multiple``, then a ``0.0``
tail up to ``microbatch.input.numel()``. The packed tensors ride an
:class:`ActorCriticTrainingMicrobatch` whose ``as_input_dict`` adds
``returns``/``old_values`` to ``loss_kwargs`` for the value loss; ``rewards``
and the per-sample :class:`ActorCriticSampleSpan` tuple stay microbatch fields
for the value pre-pass + GAE write-back. A plain ``TrainingSample``, a
missing field, a field misaligned with ``token_ids`` or a non-finite value
raises ``ValueError`` instead of training on fabricated zeros.

:class:`ActorCriticExpertReplayBatcher` composes this packer with
the expert-replay one through plain MRO — value fields, spans AND the
``routed_experts`` model kwarg land in one microbatch for the combined
actor-critic x R3 arm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchtitan.rl.trainer.training_batch_builder import (
    TrainingBatchBuilder,
    TrainingMicrobatch,
)
from torchtitan.rl.trainer.training_sample_builder import TrainingSample
from torchtitan.tools.utils import round_up

from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher
from titaninfra.rl.training import (
    ActorCriticExpertReplayTrainingSample,
    ActorCriticTrainingSample,
)

__all__ = [
    "ActorCriticBatcher",
    "ActorCriticExpertReplayBatcher",
    "ActorCriticSampleSpan",
    "ActorCriticTrainingMicrobatch",
]

_VALUE_FIELDS = ("rewards", "returns", "old_values")


@dataclass(frozen=True, slots=True)
class ActorCriticSampleSpan:
    """One sample's real rows inside a packed actor-critic microbatch.

    ``start`` is the sample's first packed row (post-shift); ``num_tokens``
    its real row count (``token_ids.size - 1``); the next span starts
    ``round_up(num_tokens, per_sample_pad_multiple)`` later. ``terminated``
    carries the episode's terminal/truncated flag so the value pre-pass + GAE
    write-back can bootstrap truncated episodes without re-reading the rollout.
    """

    start: int
    num_tokens: int
    terminated: bool


@dataclass(kw_only=True, slots=True)
class ActorCriticTrainingMicrobatch(TrainingMicrobatch):
    """Upstream microbatch plus the packed actor-critic value fields.

    ``rewards``/``returns``/``old_values`` are ``[T]`` float32 tensors packed
    with the upstream shift (row ``i`` describes sample position ``i + 1``,
    padding zero-filled); ``sample_spans`` locates every packed sample's real
    rows. ``as_input_dict`` forwards ``returns``/``old_values`` to the loss as
    ``loss_kwargs``; ``rewards`` and ``sample_spans`` stay microbatch fields
    for the value pre-pass + GAE write-back, not loss inputs.
    """

    rewards: torch.Tensor  # [T]
    returns: torch.Tensor  # [T]
    old_values: torch.Tensor  # [T]
    sample_spans: tuple[ActorCriticSampleSpan, ...]

    def as_input_dict(self) -> dict[str, Any]:
        """Add the value-loss targets to the upstream per-token loss kwargs."""
        # Explicit base call: zero-argument super() fails in slots=True dataclasses.
        input_dict = TrainingMicrobatch.as_input_dict(self)
        loss_kwargs = dict(input_dict["loss_kwargs"])
        loss_kwargs["returns"] = self.returns
        loss_kwargs["old_values"] = self.old_values
        return {**input_dict, "loss_kwargs": loss_kwargs}


class ActorCriticBatcher(TrainingBatchBuilder):
    """Upstream ``TrainingBatchBuilder`` that also packs actor-critic value fields.

    Selected by the trainer service only for the actor-critic arm; the
    critic-free run keeps the plain upstream builder (or the expert-replay
    subclass) with the exact legacy kwargs.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TrainingBatchBuilder.Config):
        def __post_init__(self) -> None:
            # Explicit base call: zero-argument super() fails in slots=True dataclasses.
            TrainingBatchBuilder.Config.__post_init__(self)

    def _pack_training_samples(
        self, training_samples: list[TrainingSample]
    ) -> TrainingMicrobatch:
        """Pack value fields alongside the upstream-packed tokens.

        Real rows per sample are ``token_ids.size - 1``; each value field is
        placed shifted (``field[1:]``) at the same packed offset as the
        upstream ``advantages``, so value row ``i`` always describes the same
        token as advantage/loss-mask row ``i``. Spans advance by PADDED rows,
        exactly like the upstream packing.
        """
        microbatch = super()._pack_training_samples(training_samples)
        num_tokens = microbatch.input.numel()

        packed = {
            name: torch.zeros(num_tokens, dtype=torch.float32) for name in _VALUE_FIELDS
        }
        spans: list[ActorCriticSampleSpan] = []
        offset = 0
        for index, sample in enumerate(training_samples):
            if not isinstance(
                sample, (ActorCriticTrainingSample, ActorCriticExpertReplayTrainingSample)
            ):
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) is a "
                    f"{type(sample).__name__}: the actor-critic batcher requires "
                    "ActorCriticTrainingSample or ActorCriticExpertReplayTrainingSample "
                    "records carrying rewards/terminated/returns/old_values"
                )
            rows = sample.token_ids.size - 1
            for name in _VALUE_FIELDS:
                values = _aligned_value_field(sample, index, name)
                packed[name][offset : offset + rows] = torch.from_numpy(values[1:])
            terminated = sample.terminated
            if not isinstance(terminated, (bool, np.bool_)):
                raise ValueError(
                    f"training sample {index} ({sample.rollout_id.to_string()}) has "
                    f"terminated={terminated!r}: the actor-critic batcher requires an "
                    "explicit terminal/truncated bool per sample"
                )
            spans.append(
                ActorCriticSampleSpan(start=offset, num_tokens=rows, terminated=bool(terminated))
            )
            offset += round_up(rows, self._per_sample_pad_multiple)
        assert offset <= num_tokens, "actor-critic rows cannot exceed the packed token count"

        return ActorCriticTrainingMicrobatch(
            input=microbatch.input,
            labels=microbatch.labels,
            positions=microbatch.positions,
            generator_logprobs=microbatch.generator_logprobs,
            temperature=microbatch.temperature,
            loss_mask=microbatch.loss_mask,
            advantages=microbatch.advantages,
            padding_mask=microbatch.padding_mask,
            loss_token_counts=microbatch.loss_token_counts,
            routing_token_counts=microbatch.routing_token_counts,
            model_kwargs=microbatch.model_kwargs,
            vision_processor=microbatch.vision_processor,
            generator_topk_token_ids=microbatch.generator_topk_token_ids,
            generator_topk_logprobs=microbatch.generator_topk_logprobs,
            replays_kept_sets=microbatch.replays_kept_sets,
            rewards=packed["rewards"],
            returns=packed["returns"],
            old_values=packed["old_values"],
            sample_spans=tuple(spans),
        )


class ActorCriticExpertReplayBatcher(ActorCriticBatcher, ExpertReplayBatcher):
    """Actor-critic value fields plus R3 routing rows in one packed microbatch.

    The MRO composes the two single-purpose packers unchanged: the upstream
    token packing runs first, the expert-replay layer validates every sample's
    captured/stitched routing rows and injects the ``routed_experts`` model
    kwarg, and the actor-critic layer validates the value fields and adds the
    packed ``rewards``/``returns``/``old_values`` plus the sample spans. Every
    sample must therefore be an
    :class:`~titaninfra.rl.training.ActorCriticExpertReplayTrainingSample`;
    anything less fails loudly in one of the two layers — never a silent
    zero-fill or a native-routing fallback.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ActorCriticBatcher.Config, ExpertReplayBatcher.Config):
        def __post_init__(self) -> None:
            # Explicit base call: zero-argument super() fails in slots=True
            # dataclasses. The expert-replay base __post_init__ runs the
            # upstream TrainingBatchBuilder checks and validates the spec.
            ExpertReplayBatcher.Config.__post_init__(self)


def _aligned_value_field(
    sample: ActorCriticTrainingSample | ActorCriticExpertReplayTrainingSample,
    index: int,
    name: str,
) -> np.ndarray:
    """One value field as a finite float32 array aligned with ``token_ids``.

    The finite check runs AFTER the float32 cast: a value can be finite in
    its source dtype yet overflow the float32 packing dtype (e.g. 1e300 in
    float64), and packing that +inf silently would corrupt the GAE targets.
    """
    values = getattr(sample, name)
    if values is None:
        raise ValueError(
            f"training sample {index} ({sample.rollout_id.to_string()}) is missing "
            f"{name}: actor-critic samples carry rewards/terminated/returns/"
            "old_values aligned with token_ids"
        )
    array = np.ascontiguousarray(np.asarray(values), dtype=np.float32)
    if array.shape != sample.token_ids.shape:
        raise ValueError(
            f"training sample {index} ({sample.rollout_id.to_string()}) has {name} "
            f"with shape {array.shape!r}, misaligned with token_ids shape "
            f"{sample.token_ids.shape!r}: value fields align one entry per token"
        )
    if not bool(np.isfinite(array).all()):
        raise ValueError(
            f"training sample {index} ({sample.rollout_id.to_string()}) has "
            f"non-finite {name}: value fields must be finite in the float32 "
            "packing dtype before packing"
        )
    return array
