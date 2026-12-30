"""Bridge the pinned TorchTitan full-preload loop and independent stream CE windows."""

from __future__ import annotations

import hashlib
import json
from functools import wraps
from typing import TYPE_CHECKING, Any

from titaninfra.monitoring.stream_loss import StreamLossWindow, emit_stream_metrics

if TYPE_CHECKING:
    import torch
    from torchtitan.components.validator import Validator

    from titaninfra.engine.train_step import OfflineTrainer


def _verify_stream_axes(
    train_ids: tuple[str, ...], eval_ids: tuple[str, ...], group: torch.distributed.ProcessGroup, device: torch.device
) -> None:
    """Check both ordered axes once, before any variable-width window reduction."""
    if group.size() == 1:
        return
    import torch
    import torch.distributed as dist

    encoded = json.dumps((train_ids, eval_ids), separators=(",", ":")).encode()
    local = torch.tensor(list(hashlib.sha256(encoded).digest()), dtype=torch.uint8, device=device)
    gathered = local.new_empty((group.size(), local.numel()))
    dist.all_gather_into_tensor(gathered.flatten(), local, group=group)
    if not torch.equal(gathered, local.expand_as(gathered)):
        raise ValueError("full_preload train or validation stream IDs differ in count, names or order across ranks")


class _ValidationModel:
    """Preserve the loss inputs that Validator drops after model preprocessing.

    With PP disabled TorchTitan immediately evaluates one prepared batch. Keep
    its CP-local IDs until the corresponding CE call, without a second device
    transfer or changing the actual model's methods or state.
    """

    def __init__(self, model: torch.nn.Module, loss: Any):
        self.model = model
        self.loss = loss
        self.stream_ids: torch.Tensor | None = None

    def modules(self):
        return self.model.modules()

    def eval(self):
        return self.model.eval()

    def preprocess_inputs(self, *args, **kwargs):
        prepared = self.model.preprocess_inputs(*args, **kwargs)
        self.stream_ids = prepared[3]["stream_ids"]
        return prepared

    def __call__(self, inputs, **kwargs):
        return self.model(inputs, **kwargs)

    def evaluate_loss(self, predictions, labels):
        ids, self.stream_ids = self.stream_ids, None
        if ids is None:
            raise RuntimeError("Expected a prepared full_preload validation batch with stream_ids")
        # Full-preload admits only binary supervision. Preserve the validator's
        # original unnormalized main objective and global denominator.
        return self.loss(predictions, labels, stream_ids=ids)


def _bind_validation(validator: Validator, window: StreamLossWindow, group: torch.distributed.ProcessGroup | None):
    validate = validator.validate
    processor = validator.metrics_processor
    log_validation = processor.log_validation

    @wraps(validate)
    def validate_streams(model_parts, step):
        (model,) = model_parts
        adapter = _ValidationModel(model, validator.loss_fn)
        validator.loss_fn = adapter.evaluate_loss
        try:
            with window.capture():
                return validate([adapter], step)
        finally:
            validator.loss_fn = adapter.loss

    @wraps(log_validation)
    def log_streams(loss, step, extra_metrics=None):
        # Only C/N is reported for the held-out streams.
        window.commit(0)
        metrics = window.flush(group=group, validation=True)
        return log_validation(loss=loss, step=step, extra_metrics={**(extra_metrics or {}), **metrics})

    validator.validate = validate_streams
    processor.log_validation = log_streams


class PreloadStreamLoss:
    """Aggregate successful optimizer updates and publish on the existing scalar clock."""

    def __init__(self, trainer: OfflineTrainer, train_ids: tuple[str, ...], eval_ids: tuple[str, ...]):
        self.trainer = trainer
        engine = trainer.engine
        mesh = engine.parallelism_context.get_optional_mesh("loss")
        self.group = mesh.get_group() if mesh is not None else None
        if self.group is not None and (train_ids or eval_ids):
            _verify_stream_axes(train_ids, eval_ids, self.group, engine.device)
        self.training = StreamLossWindow(train_ids, device=engine.device) if train_ids else None
        if self.training is not None:
            self._bind_training(self.training)
        if eval_ids:
            _bind_validation(trainer.validator, StreamLossWindow(eval_ids, device=engine.device), self.group)

    def _bind_training(self, window: StreamLossWindow) -> None:
        engine = self.trainer.engine
        processor = self.trainer.metrics_processor
        forward_backward = engine.forward_backward
        optim_step = engine.optim_step
        log_async = processor.log_async
        denominator: torch.Tensor | int | None = None

        @wraps(forward_backward)
        def collect(*, global_loss_token_counts, **kwargs):
            nonlocal denominator
            with window.capture():
                result = forward_backward(global_loss_token_counts=global_loss_token_counts, **kwargs)
            # TorchTitan has already pooled the count over DP. Component zero
            # is the main objective when a model has multiple prediction heads.
            counts = global_loss_token_counts
            denominator = counts[0] if getattr(counts, "ndim", 0) else counts
            return result

        @wraps(optim_step)
        def update():
            nonlocal denominator
            before = engine.num_completed_steps
            count, denominator = denominator, None
            if count is None:
                raise RuntimeError("Expected a full_preload CE denominator before optimizer update")
            try:
                result = optim_step()
            except BaseException:
                window.discard()
                raise
            if engine.num_completed_steps == before + 1:
                # This loader is synchronous. The cursor includes all GAS
                # microbatches and has not advanced into the next update.
                loader = getattr(self.trainer, "dataloader", None)
                window.commit(count, data_epochs=getattr(loader, "data_epochs", None))
            else:
                window.discard()
            return result

        @wraps(log_async)
        def log_streams(step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=None, **kwargs):
            metrics = window.flush(group=self.group)
            return log_async(
                step, global_avg_loss, global_max_loss, grad_norm,
                extra_metrics={**(extra_metrics or {}), **metrics}, **kwargs,
            )

        engine.forward_backward = collect
        engine.optim_step = update
        processor.log_async = log_streams

    def finish(self) -> None:
        """Drain a partial window after Trainer.train has flushed its last queued scalar event."""
        if self.training is not None:
            values = self.training.flush(group=self.group)
            emit_stream_metrics(self.trainer.metrics_processor, values, self.trainer.engine.num_completed_steps)
