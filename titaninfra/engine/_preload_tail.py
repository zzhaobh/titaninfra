"""Agree on the finite preload schedule and report means over supervised ranks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torchtitan.distributed import utils as dist_utils

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torchtitan.components.data.types import TrainingMicrobatch

    from titaninfra.engine.train_step import OfflineTrainer


def verify_preload_plan(trainer: OfflineTrainer) -> None:
    """Check one finite plan across all physical ranks before checkpoint replay or draws."""
    loader = trainer.dataloader
    plan = getattr(loader, "quota_plan", None)
    signature = None
    if plan is not None:
        waves = trainer.gradient_accumulation_steps * trainer.num_pp_microbatches
        batch = plan.global_batch_size
        if (
            plan.steps == trainer.config.training.steps
            and (plan.steps - 1) * batch < len(plan.rows) <= plan.steps * batch
            and loader.config.gas == waves
            and loader.dp_world_size * loader.local_bs * waves == batch
        ):
            signature = (
                plan.digest, plan.steps, len(plan.rows), batch, loader.dp_world_size,
                loader.local_bs, waves, trainer.num_pp_microbatches,
            )
    # Use WORLD, not just the loss mesh. PP and TP peers also depend on
    # identical input boundaries. Even a locally missing plan participates.
    if dist.is_initialized() and dist.get_world_size() > 1:
        digest = hashlib.sha256(json.dumps(signature).encode()).digest()
        local = torch.tensor(list(digest), dtype=torch.uint8, device=trainer.engine.device)
        gathered = local.new_empty((dist.get_world_size(), local.numel()))
        dist.all_gather_into_tensor(gathered.flatten(), local)
        if not torch.equal(gathered, local.expand_as(gathered)):
            raise ValueError("full_preload quota plan digest, horizon or layout differs across ranks")
    if signature is None:
        raise ValueError("Missing full_preload quota plan or inconsistent trainer horizon or layout")


@contextmanager
def _temporary_method(owner: Any, name: str, method: Callable) -> Iterator[None]:
    """Restore any existing instance wrapper, or expose the original class method."""
    missing = object()
    original = vars(owner).get(name, missing)
    setattr(owner, name, method)
    try:
        yield
    finally:
        if original is missing:
            delattr(owner, name)
        else:
            setattr(owner, name, original)


def _maximum(
    loss: torch.Tensor,
    local_count: int,
    total: torch.Tensor,
    expected: tuple[int, ...],
    rank: int,
    mesh: DeviceMesh | None,
    *,
    cp_mesh: DeviceMesh | None = None,
) -> torch.Tensor:
    # The reported loss is already normalized by the global main count.
    # A rank with no labels must contribute exactly zero. Reduce a failure
    # flag alongside the maximum so even a backend that ignores NaNs fails.
    invalid = total.ne(sum(expected)) | (local_count != expected[rank]) | ~torch.isfinite(loss)
    if not local_count:
        invalid |= loss.ne(0)
    # Counts come from the loader before CP sharding, while each loss is
    # only a partial numerator. Reassemble the DP contribution before max.
    if cp_mesh is not None:
        loss = dist_utils.dist_sum_tensor(loss, cp_mesh)
    candidate = loss * total / local_count if local_count else torch.full_like(loss, -torch.inf)
    maximum, failed = dist_utils.dist_max_tensor(torch.stack((candidate, invalid.to(loss.dtype))), mesh)
    if bool(failed.bool() | ~torch.isfinite(maximum)):
        raise RuntimeError("Invalid full_preload quota loss or supervised token count")
    return maximum


def train_quota_step(
    trainer: OfflineTrainer,
    train_step: Callable[[Iterator[TrainingMicrobatch]], None],
    iterator: Iterator[TrainingMicrobatch],
) -> None:
    """Keep TorchTitan's optimizer step and all scalar owners, including per-stream reporting."""
    engine, loader = trainer.engine, trainer.dataloader
    # Earlier pipeline stages return a sentinel instead of a loss. The
    # loss and CP meshes are both local to a single pipeline stage.
    if not engine.pp_has_last_stage:
        return train_step(iterator)
    plan = loader.quota_plan
    start = engine.num_completed_steps * plan.global_batch_size
    width = loader.local_bs * loader.dp_world_size
    # In the common case, one supervised row per rank in the first wave
    # suffices. Otherwise inspect only this update's precomputed row counts.
    first = plan.rows[start:start + width:loader.local_bs]
    if len(first) == loader.dp_world_size and all(row.loss_tokens for row in first):
        return train_step(iterator)
    expected = [0] * loader.dp_world_size
    for index, row in enumerate(plan.rows[start:start + plan.global_batch_size]):
        expected[(index // loader.local_bs) % loader.dp_world_size] += row.loss_tokens
    if all(expected):
        return train_step(iterator)
    if not any(expected):
        raise ValueError(f"full_preload quota step {engine.num_completed_steps + 1} has no supervised tokens")

    processor = trainer.metrics_processor
    forward_backward, log_async = engine.forward_backward, processor.log_async
    local_count = 0
    loss: torch.Tensor | None = None

    def capture(*, microbatch_groups, **kwargs):
        nonlocal local_count, loss
        local_count = sum(int(b.loss_token_counts.reshape(-1)[0]) for group in microbatch_groups for b in group)
        result = forward_backward(microbatch_groups=microbatch_groups, **kwargs)
        # Built-in MTP reports the main loss but keeps the combined objective on engine.loss.
        loss = result.loss.detach().reshape(())
        return result

    def report(step, global_avg_loss, global_max_loss, grad_norm, **kwargs):
        # The pinned Trainer computes 0/0 for an empty rank before reducing
        # global_max_loss. Replace only that scalar, on the same loss mesh.
        if loss is None:
            raise RuntimeError("Missing full_preload quota forward result")
        total = kwargs["trace_scalars"]["global_valid_tokens"]
        context = engine.parallelism_context
        maximum = _maximum(
            loss, local_count, total, tuple(expected), loader.dp_rank,
            context.get_optional_mesh("loss"), cp_mesh=context.get_optional_mesh("cp"),
        )
        return log_async(step, global_avg_loss, maximum, grad_norm, **kwargs)

    with (
        _temporary_method(engine, "forward_backward", capture),
        _temporary_method(processor, "log_async", report),
    ):
        return train_step(iterator)
