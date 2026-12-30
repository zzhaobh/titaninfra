"""Apply message weights and optional MTP to TorchTitan's shifted policy inputs."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
from torchtitan.rl.trainer.batcher import Batcher, TrainingMicrobatch
from torchtitan.rl.trainer.losses.grpo import GRPOLoss
from torchtitan.tools.utils import round_up

from titaninfra.engine.mtp_objective import BuiltinMTPObjective
from titaninfra.monitoring.mtp_builtin import _ACTIVE, _LOSS
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan
from titaninfra.rl.token_counts import single_objective_count
from titaninfra.rl.training import WeightedTrainingSample
from titaninfra.speculative.targets import DepthTargets, depth_targets

if TYPE_CHECKING:
    from torchtitan.training_engine import ForwardBackwardResult

    from titaninfra.engine.train_step import TrainingEngine


@dataclass(kw_only=True, slots=True)
class MessageMicrobatch(TrainingMicrobatch):
    loss_weight: torch.Tensor | None
    block_ids: torch.Tensor | None = None
    lance_spans: tuple[tuple[object, int, int], ...] = ()
    # R3 packed response labels and Lance document extents share this host leaf.
    response_spans: tuple[PackedResponseSpan, ...] = ()

    def as_input_dict(self):
        inputs = TrainingMicrobatch.as_input_dict(self)
        if self.loss_weight is not None:
            inputs["loss_kwargs"]["loss_weight"] = self.loss_weight
        return inputs


class MessageBatcher(Batcher):
    record_lance = False

    @dataclass(kw_only=True, slots=True)
    class Config(Batcher.Config):
        pass

    def _pack_training_samples(self, training_samples):
        mb = super()._pack_training_samples(training_samples)
        if not self.record_lance and not any(isinstance(sample, WeightedTrainingSample) for sample in training_samples):
            return mb
        spans = [] if self.record_lance else None
        ids = None
        weights = None
        offset = 0
        for sample in training_samples:
            rows = sample.token_ids.size - 1
            if spans is not None:
                spans.append((sample.rollout_id, offset, rows))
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
            **{f.name: getattr(mb, f.name) for f in fields(mb)}, loss_weight=weights, block_ids=ids,
            lance_spans=tuple(spans or ()),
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


class GRPOMTPObjective(BuiltinMTPObjective):
    """Apply policy loss only at the original actions and CE only at eligible future actions."""

    def targets(
        self, labels: torch.Tensor, model_kwargs: Mapping[str, Any], loss_kwargs: Mapping[str, Any]
    ) -> DepthTargets:
        # Match TitanRL's effective mask. In particular, zero advantage does
        # not remove an action. Packed observations must break the chain.
        eligible = loss_kwargs["loss_mask"] & torch.isfinite(loss_kwargs["generator_logprobs"])
        return depth_targets(
            labels,
            model_kwargs["positions"],
            model_kwargs["padding_mask"],
            depths=self.depths,
            eligible=eligible,
            weights=loss_kwargs.get("loss_weight"),
        )

    def finish(
        self, engine: "TrainingEngine", result: "ForwardBackwardResult", counts: torch.Tensor
    ) -> "ForwardBackwardResult":
        """Publish one replicated, committed-step metric compatible with draft_loss_scalar."""
        from torchtitan.distributed import utils as dist_utils

        result = super().finish(engine, result, counts)
        if not self.monitor_builtin_mtp:
            return result
        # Keep these values out of the policy reducer. It would sum an
        # already-global scalar once per rank or count depth labels as actions.
        partials = []
        for group in result.loss_metrics:
            for row in group:
                partials.append(row.pop(_LOSS))
                row.pop(_ACTIVE)
        loss = torch.stack(partials).sum()
        context = engine.parallelism_context
        if context.dp_enabled:
            loss = dist_utils.dist_sum_tensor(loss, context.get_mesh("dp"))
        valid_counts = counts[1:].tolist()
        engine.builtin_mtp_metrics = {
            "mtp/updated": int(any(valid_counts)),
            **{f"mtp/depth-{i}/count": n for i, n in enumerate(valid_counts, 1)},
        }
        if any(valid_counts):
            engine.builtin_mtp_metrics["mtp/loss"] = loss.item()
        return result
