"""Transport message supervision alongside TorchTitan's shifted policy inputs."""

from dataclasses import dataclass, fields

import torch
from torchtitan.rl.trainer.batcher import Batcher, TrainingMicrobatch
from torchtitan.rl.trainer.losses.grpo import GRPOLoss
from torchtitan.tools.utils import round_up

from titaninfra.rl.token_counts import single_objective_count
from titaninfra.rl.training import WeightedTrainingSample


@dataclass(kw_only=True, slots=True)
class MessageMicrobatch(TrainingMicrobatch):
    loss_weight: torch.Tensor | None
    block_ids: torch.Tensor | None = None

    def as_input_dict(self):
        inputs = TrainingMicrobatch.as_input_dict(self)
        if self.loss_weight is not None:
            inputs["loss_kwargs"]["loss_weight"] = self.loss_weight
        return inputs


class MessageBatcher(Batcher):
    @dataclass(kw_only=True, slots=True)
    class Config(Batcher.Config):
        pass

    def _pack_training_samples(self, training_samples):
        mb = super()._pack_training_samples(training_samples)
        if not any(isinstance(sample, WeightedTrainingSample) for sample in training_samples):
            return mb
        ids = None
        weights = None
        offset = 0
        for sample in training_samples:
            rows = sample.token_ids.size - 1
            if getattr(sample, "block_ids", None) is not None:
                if ids is None:
                    ids = torch.zeros_like(mb.loss_mask, dtype=torch.uint8)
                ids[offset : offset + rows] = torch.from_numpy(sample.block_ids[1:])
            if isinstance(sample, WeightedTrainingSample) and sample.loss_weight is not None:
                if weights is None:
                    weights = mb.loss_mask.float()
                weights[offset : offset + rows] *= torch.from_numpy(sample.loss_weight[1:])
            offset += round_up(rows, self._per_sample_pad_multiple)
        return MessageMicrobatch(
            **{f.name: getattr(mb, f.name) for f in fields(mb)}, loss_weight=weights, block_ids=ids
        )


class MessageGRPOLoss(GRPOLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(GRPOLoss.Config):
        pass

    def __call__(self, logits, labels, global_loss_token_counts=None, *, advantages, loss_weight=None, **kwargs):
        if global_loss_token_counts is not None:
            single_objective_count(global_loss_token_counts)
        # For nonnegative w, min(w*r*A, w*clip(r)*A) = w*min(r*A, clip(r)*A).
        # Only form this product at the objective, after normalization and correction.
        return super().__call__(
            logits,
            labels,
            global_loss_token_counts,
            advantages=advantages if loss_weight is None else advantages * loss_weight,
            **kwargs,
        )
