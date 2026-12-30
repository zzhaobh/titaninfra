"""Project built-in MTP objective metrics into the ordinary trainer's scalar stream."""

import math
from copy import copy

# TorchTitan sums /mean across GAS and the DP/CP loss mesh. The presence
# witness is replicated across that mesh when global counts are available.
_LOSS = "_builtin_mtp/objective/mean"
_ACTIVE = "_builtin_mtp/supervised/max"
_DRAFT_DETAILS = ("mtp/depth-", "mtp/optimizer/")


def draft_details(metrics):
    """Keep per-depth supervision and effective rates local to the current log point."""
    return {
        key: value
        for key, value in metrics.items()
        if key.startswith(_DRAFT_DETAILS) or key in ("mtp/updated", "mtp/grad_norm")
    }


class BuiltinMTPMetrics:
    def __init__(self, *, frozen_target=False):
        self.journal = None
        self.frozen_target = frozen_target

    def log(self, metrics, step):
        if self.frozen_target:
            # TorchTitan's throughput window is valid, its 6P estimate is not.
            metrics.pop("tflops", None)
            metrics.pop("mfu(%)", None)
        value = metrics.pop(_LOSS, None)
        active = metrics.pop(_ACTIVE, None)
        if active is None:
            return
        # All exporters share this mapping. Keep the upstream breakdown in
        # the local journal before the external loggers see the scalar view.
        details = {
            key: metrics.pop(key)
            for key in tuple(metrics)
            if key.startswith(("mtp/main/", *_DRAFT_DETAILS)) or key in ("mtp/updated", "mtp/grad_norm")
        }
        if "validation_metrics/loss" in metrics:
            return
        if active == 1 and type(value) in (int, float) and math.isfinite(value):
            metrics["mtp/loss"] = value
        if self.journal is not None:
            self.journal.log(metrics, step, diagnostics=details)

    def close(self):
        pass


class _ObservedUpstreamMTP:
    """Collect detached loss components from the pinned TorchTitan objective."""

    def __init__(self, loss):
        self.loss = loss

    def __call__(self, pred, labels, global_loss_token_counts=None, **loss_inputs):
        import spmd_types as spmd
        import torch
        from torchtitan.components.loss import IGNORE_INDEX

        # TorchTitan 0.5 returns (loss, {}) and calls its CE once for the main
        # output, then once per depth. Observe those calls on a private copy so
        # nested calls and exceptions never replace the shared objective's CE.
        objective = copy(self.loss)
        cross_entropy = objective.cross_entropy_loss
        metrics = {}
        calls = 0

        def record(*args, **kwargs):
            nonlocal calls
            term, details = cross_entropy(*args, **kwargs)
            prefix = "mtp/main/" if calls == 0 else f"mtp/depth-{calls}/"
            calls += 1
            metrics[prefix + "loss/mean"] = term.detach()
            metrics.update({prefix + name: value.detach() for name, value in details.items()})
            return term, details

        objective.cross_entropy_loss = record
        loss, native_metrics = objective(pred, labels, global_loss_token_counts, **loss_inputs)
        if calls != len(pred):
            raise RuntimeError("Expected one native MTP cross-entropy call per prediction")
        num_depths = len(pred) - 1
        with torch.no_grad(), spmd.no_typecheck():
            # Mirror the native objective's scalar accumulation order and
            # dtype using the exact detached inputs it has already emitted.
            weighted = pred[0].new_zeros((), dtype=torch.float32)
            weight = self.loss.mtp_scale / num_depths
            for depth in range(1, num_depths + 1):
                weighted = weighted + metrics[f"mtp/depth-{depth}/loss/mean"] * weight
            if global_loss_token_counts is None:
                supervised = torch.stack([target.ne(IGNORE_INDEX).any() for target in labels[1:]]).any()
            else:
                supervised = global_loss_token_counts[1:].gt(0).any()
        return loss, {**native_metrics, **metrics, _LOSS: weighted, _ACTIVE: supervised.to(dtype=torch.int32)}


def bind_builtin_mtp_metrics(trainer) -> bool:
    """Enable logging on the built loss only when a built model owns MTP layers."""
    engine = trainer.engine
    if not any(
        getattr(module, "mtp_layers", None) for part in getattr(engine, "model_parts", ()) for module in part.modules()
    ):
        return False

    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.models.common.mtp import MTPCrossEntropyLoss as UpstreamMTPLoss

    from titaninfra.speculative.builtin import MTPCrossEntropyLoss

    loss = engine.loss_fn
    chunked = type(loss) is ChunkedLossWrapper
    objective = loss.loss_fn if chunked else loss
    if isinstance(objective, MTPCrossEntropyLoss) and objective.mtp_scale:
        objective.monitor_builtin_mtp = True
    elif type(objective) is UpstreamMTPLoss and objective.mtp_scale:
        owner = loss if chunked else engine
        owner.loss_fn = _ObservedUpstreamMTP(objective)
    elif not isinstance(objective, _ObservedUpstreamMTP):
        return False
    loggers = trainer.metrics_processor.loggers
    if not any(isinstance(logger, BuiltinMTPMetrics) for logger in loggers):
        loggers.insert(0, BuiltinMTPMetrics())
    return True
