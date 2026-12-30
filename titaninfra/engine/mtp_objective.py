"""Train built-in multi-token predictors on packed, already shifted targets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torchtitan.components.loss import ChunkedLossWrapper, combine_loss_metrics

from titaninfra.config.mtp import materialized_prediction_depth
from titaninfra.data.loss import WeightedCELoss
from titaninfra.monitoring.mtp_builtin import _ACTIVE, _LOSS
from titaninfra.speculative.builtin import MTPCrossEntropyLoss
from titaninfra.speculative.objective import builtin_auxiliary_loss
from titaninfra.speculative.targets import DepthTargets, depth_targets

if TYPE_CHECKING:
    from torchtitan.components.data.types import TrainingMicrobatch
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.training_engine import ForwardBackwardResult

    from titaninfra.engine.train_step import TrainingEngine

_MAIN = "_builtin_mtp/main/mean"


class BuiltinMTPObjective(MTPCrossEntropyLoss):
    """Keep the original main objective inside TorchTitan's bound head wrapper."""

    def __init__(
        self,
        main_loss: Callable[..., tuple[torch.Tensor, dict[str, torch.Tensor]]],
        *,
        depths: int,
        mtp_scale: float,
    ) -> None:
        if depths < 1 or not 0 < mtp_scale < float("inf"):
            raise ValueError("Built-in MTP requires trainable prediction layers and a positive scale")
        super().__init__(self.Config(mtp_scale=mtp_scale))
        self.depths = depths
        self.main_loss = main_loss
        self.weighted_ce = WeightedCELoss(self.cross_entropy_loss)

    def targets(
        self, labels: torch.Tensor, model_kwargs: Mapping[str, Any], loss_kwargs: Mapping[str, Any]
    ) -> DepthTargets:
        return depth_targets(
            labels,
            model_kwargs["positions"],
            model_kwargs["padding_mask"],
            depths=self.depths,
            eligible=loss_kwargs.get("mtp_target_mask"),
            weights=loss_kwargs.get("loss_weights"),
        )

    def global_counts(
        self,
        microbatch_groups: list[list[TrainingMicrobatch]],
        *,
        main_loss_count: torch.Tensor | int,
        main_routing_count: torch.Tensor,
        context: ParallelismContext,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce only local auxiliary counts. Main counts have already been reduced."""
        from torchtitan.distributed import utils as dist_utils

        main = torch.as_tensor(main_loss_count, device=device).reshape(-1)
        routing = main_routing_count.to(device).reshape(-1)
        if main.numel() != 1 or routing.numel() != 1:
            raise ValueError("MTP expects one global main count and one global main routing count")
        if not microbatch_groups or any(len(group) != 1 for group in microbatch_groups):
            raise ValueError("Built-in MTP requires one microbatch per non-PP accumulation group")
        if main.item() <= 0:
            raise ValueError("Cannot update built-in MTP without any global main targets")
        local = []
        for (batch,) in microbatch_groups:
            data = batch.as_input_dict()
            targets = self.targets(data["labels"], data, data.get("loss_kwargs", {}))
            local.append(targets.counts())
        counts = torch.stack(local).sum(0).to(device)
        if context.dp_enabled:
            counts = dist_utils.dist_sum_tensor(counts, context.get_mesh("dp"))
        return torch.cat((main, counts[0])), torch.cat((routing, counts[1]))

    def __call__(
        self,
        pred: tuple[torch.Tensor, ...],
        labels: tuple[torch.Tensor, ...],
        global_loss_token_counts: torch.Tensor | None = None,
        *,
        mtp_weights: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if (
            not isinstance(pred, tuple)
            or not isinstance(labels, tuple)
            or len(pred) != self.depths + 1
            or len(labels) != len(pred)
        ):
            raise ValueError("Expected a prediction and target for the main model and every MTP depth")
        if global_loss_token_counts is None:
            # Validators collect the unnormalized main loss using their own denominator.
            if torch.is_grad_enabled():
                raise ValueError("MTP training requires global loss counts")
            return self.main_loss(pred[0], labels[0], None, **loss_inputs)
        if global_loss_token_counts.shape != (len(pred),):
            raise ValueError("Expected one global loss count per main and MTP prediction")
        if mtp_weights is None or mtp_weights.shape != (labels[0].numel(), self.depths):
            raise ValueError("Expected per-token MTP supervision for each prediction depth")

        counts = global_loss_token_counts.unbind()
        main, metrics = self.main_loss(pred[0], labels[0], counts[0], **loss_inputs)
        auxiliary = builtin_auxiliary_loss(
            pred,
            labels,
            counts,
            main=main,
            mtp_weights=mtp_weights,
            mtp_scale=self.mtp_scale,
            weighted_ce=self.weighted_ce,
        )
        metrics = {**metrics, _MAIN: main.detach()}
        if self.monitor_builtin_mtp:
            metrics[_LOSS] = auxiliary.detach()
            metrics[_ACTIVE] = global_loss_token_counts[1:].gt(0).any().int()
        return main + auxiliary, metrics

    def finish(
        self, engine: TrainingEngine, result: ForwardBackwardResult, counts: torch.Tensor
    ) -> ForwardBackwardResult:
        """Return the native main loss to reporters. The engine keeps the total for clipping."""
        main = torch.stack([row.pop(_MAIN) for group in result.loss_metrics for row in group]).sum()
        return result._replace(loss=main)


def bind_objective(
    engine: TrainingEngine,
    *,
    objective_type: type[BuiltinMTPObjective],
    mtp_scale: float,
    supervised: bool,
) -> BuiltinMTPObjective:
    """Compose after engine initialization so the bound lm_head and policy observer survive."""
    context = engine.parallelism_context
    if context.pp_enabled or context.cp_enabled or context.tp_enabled or len(engine.model_parts) != 1:
        raise ValueError("Built-in MTP requires PP=CP=TP=1")
    if getattr(engine, "builtin_mtp", None) is not None:
        raise ValueError("Expected unbound built-in MTP layers")
    depths = materialized_prediction_depth(engine.model_parts[0])
    owner = engine.loss_fn if isinstance(engine.loss_fn, ChunkedLossWrapper) else engine
    main = owner.loss_fn
    if supervised and not isinstance(main, WeightedCELoss):
        main = WeightedCELoss(main)
    objective = objective_type(main, depths=depths, mtp_scale=mtp_scale)
    engine.builtin_mtp = owner.loss_fn = objective
    return objective


def supervised_mtp_metrics(engine: TrainingEngine, result: ForwardBackwardResult) -> dict[str, torch.Tensor]:
    """Grain bypasses Trainer.train_step and therefore its reduction of loss metrics."""
    return dict(
        combine_loss_metrics(
            ({k: row[k] for k in (_LOSS, _ACTIVE) if k in row} for group in result.loss_metrics for row in group),
            mesh=engine.parallelism_context.get_optional_mesh("loss"),
        )
    )
