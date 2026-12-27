"""
titaninfra-owned Trainer/TrainingEngine extensions.

TitanInfra supports unmetered batch iteration, batch validation and MoE auxiliary-loss
step scaling plus sequence-position injection in TrainingEngine. The helpers
for process-group timeout compatibility and optional all-reduce toggling remain
independent of this override surface.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from torchtitan.components.data.types import TrainingMicrobatch
    from torchtitan.trainer import Trainer as _TorchTitanTrainer
    from torchtitan.training_engine import TrainingEngine as _TorchTitanTrainingEngine

logger = logging.getLogger(__name__)


_PARALLELISM_CONTEXTS: dict[tuple[Any, ...], Any] = {}


def _share_parallelism_context(context, parallelism):
    """Share meshes only within a process group, topology and FSDP policy."""
    key = (
        torch.distributed.group.WORLD,
        context.dp_replicate,
        context.dp_shard,
        context.cp,
        context.tp,
        context.pp,
        context.ep,
        context.world_size,
        context.enable_sequence_parallel,
        context._real_pp_group_for_fake_spmd,
        parallelism.fsdp_reshard_after_forward,
        parallelism.fsdp_defer_gradient_reduction,
        parallelism.fsdp_enable_cpu_offloading,
        parallelism.fsdp_symm_mem_scope,
        parallelism.fsdp_unshard_in_current_stream,
    )
    if key not in _PARALLELISM_CONTEXTS:
        _PARALLELISM_CONTEXTS[key] = context
    return _PARALLELISM_CONTEXTS[key]


def install_torch_dist_set_timeout_compat() -> None:
    """Shim ``torch.distributed.set_timeout`` when the installed torch lacks it.

    upstream torchtitan (`distributed/utils.py:set_pg_timeouts`) calls the
    module-level ``torch.distributed.set_timeout(timeout, group)`` — added in a
    torch newer than the node's 2.13. Missing it crashes after step 1
    (`AttributeError: module 'torch.distributed' has no attribute 'set_timeout'`).

    Do not patch TorchTitan. Delegate to ProcessGroup.set_timeout on older
    Torch versions and use the default process group when group is None. If the
    module-level function already exists, leave it untouched.
    """
    import torch.distributed as dist

    if hasattr(dist, "set_timeout"):
        return

    # Prefer ProcessGroup.set_timeout, then _set_default_timeout. Fake backends
    # do not support timeout configuration and are intentionally ignored.
    def _set_timeout_via_method(timeout, group=None):
        pg = group if group is not None else dist.distributed_c10d._get_default_group()
        try:
            if hasattr(pg, "set_timeout"):
                pg.set_timeout(timeout)
            else:
                pg._set_default_timeout(timeout)
        except RuntimeError as e:
            # Unsupported fake-backend timeout errors are harmless.
            if "does not support setting timeout" in str(e):
                return
            raise

    dist.set_timeout = _set_timeout_via_method


def _set_microbatch_all_reduce(model_parts, *, is_last_microbatch, enabled):
    """Toggle HSDP cross-node all-reduce for FSDP modules during GAS.

    Disabled mode is a no-op. Enabled mode suppresses reduction for intermediate
    microbatches and enables it for the last one. Objects without the FSDP
    method are ignored. This optional optimization is not currently wired into
    the new TrainingEngine and has no effect on numerical semantics.
    """
    if not enabled:
        return
    want = is_last_microbatch  # Reduce only for the last microbatch.
    for part in model_parts:
        fn = getattr(part, "set_requires_all_reduce", None)
        if fn is not None:
            fn(want, recurse=True)


def _microbatch_to_legacy_2d(
    microbatch: TrainingMicrobatch, *, local_batch_size: int, seq_len: int
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Reshape a flat TokenizedTrainingMicrobatch to [B, seq_len].

    _FlatTokenCollator guarantees exactly local_batch_size * seq_len tokens,
    including padded samples, so this reshape is safe for TitanInfra's own
    dataloader. loss_weights comes from model_kwargs["loss_kwargs"].
    """
    input_dict: dict[str, torch.Tensor] = {
        "input": microbatch.input.reshape(local_batch_size, seq_len),
        "positions": microbatch.positions.reshape(local_batch_size, seq_len),
    }
    loss_kwargs = microbatch.model_kwargs.get("loss_kwargs", {})
    loss_weights = loss_kwargs.get("loss_weights")
    if loss_weights is not None:
        input_dict["loss_weights"] = loss_weights.reshape(local_batch_size, seq_len)
    labels = microbatch.labels.reshape(local_batch_size, seq_len)
    return input_dict, labels


try:
    from torchtitan.trainer import Trainer as _TorchTitanTrainer
    from torchtitan.training_engine import ForwardBackwardResult
    from torchtitan.training_engine import TrainingEngine as _TorchTitanTrainingEngine
except ImportError:
    _TorchTitanTrainer = None
    _TorchTitanTrainingEngine = None


@dataclass
class _OpenTrainingUpdate:
    provisional_denominator: int
    ntokens_seen: int
    num_accumulation_steps: int
    loss: torch.Tensor | None
    cpu_rng: torch.Tensor
    device_rng: torch.Tensor | None
    router_buffers: list[tuple[torch.Tensor, torch.Tensor]]
    accumulated_loss: torch.Tensor | None = None
    microbatch_groups: int = 0


if _TorchTitanTrainingEngine is not None:

    class TitanInfraTrainingEngine(_TorchTitanTrainingEngine):
        """Add MoE auxiliary-loss support with microbatch-safe timing.

        Sequence positions are set immediately before each microbatch forward,
        not during prefetch. Step scale is set once per optimizer step when
        global valid-token count and GAS are known. A missing plugin makes both
        overrides transparent pass-throughs.
        """

        _moe_aux_plugin: Any = None
        kernel_override_receipt: dict[str, object] | None = None

        def load_checkpoint(self) -> bool:
            loaded = super().load_checkpoint()
            if loaded and self.kernel_override_receipt is not None:
                from titaninfra.engine.kernel_binding import observe_kernel_overrides

                observed = observe_kernel_overrides(self, rank=torch.distributed.get_rank())
                if observed != self.kernel_override_receipt:
                    raise ValueError("model.kernels binding changed after checkpoint restore")
            return loaded

        def _initialize_distributed_runtime(self) -> None:
            from titaninfra.compile_cache.observations import TorchTitanSeed

            seed = TorchTitanSeed.start()
            super()._initialize_distributed_runtime()
            self.parallelism_context = _share_parallelism_context(
                self.parallelism_context, self.config.parallelism
            )
            from torchtitan.distributed import utils as dist_utils

            dist_utils.set_pg_timeouts(
                timeout=timedelta(seconds=self.config.comm.init_timeout_seconds),
                parallelism_context=self.parallelism_context,
            )
            dist_utils.set_determinism(
                self.parallelism_context,
                self.device,
                self.config.debug,
                distinct_seed_mesh_axes=self.config.debug.distinct_seed_mesh_axes,
            )
            self.compiler_seed_change = seed.observed(torch.initial_seed()) if seed is not None else None

        def _non_pp_forward_backward_microbatch(
            self,
            *,
            inputs: torch.Tensor | tuple[torch.Tensor, ...],
            labels: torch.Tensor | tuple[torch.Tensor, ...],
            model_kwargs: dict[str, Any],
            loss_kwargs: dict[str, Any],
        ) -> torch.Tensor:
            aux_plugin = self._moe_aux_plugin
            if aux_plugin is not None and getattr(aux_plugin, "_aux_scope", "global") == "sequence":
                aux_plugin.set_positions(model_kwargs.get("positions"), model_kwargs.get("padding_mask"))
            return super()._non_pp_forward_backward_microbatch(
                inputs=inputs, labels=labels, model_kwargs=model_kwargs, loss_kwargs=loss_kwargs,
            )

        _apply_bias_schedule = None

        _open_training_update: _OpenTrainingUpdate | None = None

        def begin_update(self, provisional_denominator: int) -> None:
            """Freeze update state and clear gradients for eager split backward."""
            if self._open_training_update is not None:
                raise RuntimeError("a training update is already open")
            if (
                provisional_denominator <= 0
                or self.parallelism_context.pp_enabled
                or self.parallelism_context.cp_enabled
                or self._forward_backward_accelerator_graph_enabled
                or self._accelerator_graph_per_microbatch_group_enabled
                or self.sdc_replayer is not None
                or self._moe_aux_plugin is not None
                or self._apply_bias_schedule is not None
            ):
                raise ValueError("split backward requires one eager policy objective with PP=CP=1")
            from torchtitan.models.common.moe import MoE

            router_buffers = []
            seen = set()
            for part in self.model_parts:
                for module in part.modules():
                    router = module.router if isinstance(module, MoE) else None
                    if router is None or id(router) in seen:
                        continue
                    if getattr(router, "aux_loss", None) is not None:
                        raise ValueError("split backward does not support routing auxiliary losses")
                    seen.add(id(router))
                    value = getattr(router, "tokens_per_expert_E", None)
                    if isinstance(value, torch.Tensor):
                        router_buffers.append((value, value.detach().clone()))
                    balance = getattr(router, "quantile_balancer", None)
                    if balance is not None:
                        for value in balance.buffers():
                            router_buffers.append((value, value.detach().clone()))
            device = torch.device(self.device)
            device_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            self._open_training_update = _OpenTrainingUpdate(
                provisional_denominator=provisional_denominator,
                ntokens_seen=self.ntokens_seen,
                num_accumulation_steps=self.num_accumulation_steps,
                loss=getattr(self, "loss", None),
                cpu_rng=torch.random.get_rng_state(),
                device_rng=device_rng,
                router_buffers=router_buffers,
            )
            try:
                self.garbage_collector.run(self.num_completed_steps + 1)
                self.optim.zero_grad(set_to_none=True)
            except BaseException:
                self.abort_update()
                raise

        def accumulate(
            self,
            *,
            microbatch_groups: list[list[TrainingMicrobatch]],
            global_routing_token_counts: torch.Tensor,
        ) -> ForwardBackwardResult:
            """Run the upstream eager loop below its per-step gradient reset."""
            update = self._open_training_update
            if update is None or not microbatch_groups:
                raise ValueError("split backward requires an open update and at least one microbatch group")
            denominator = torch.as_tensor(update.provisional_denominator, device=self.device)
            routing_counts = global_routing_token_counts.to(self.device)
            self._forward_backward_num_flops = 0
            self.num_accumulation_steps = len(microbatch_groups)
            if self.config.training.preprocess_microbatch_groups_lazily:
                self._global_routing_token_counts = routing_counts
                step_inputs = microbatch_groups
            else:
                step_inputs = self._preprocess_microbatch_groups(
                    microbatch_groups, global_routing_token_counts=routing_counts,
                )
            # The last backward of each dispatch finishes FSDP and HSDP
            # reductions. FSDP accumulates the newly reduced result into .grad.
            loss, loss_metrics = self._run_forward_backward(step_inputs, denominator)
            if update.accumulated_loss is None:
                update.accumulated_loss = loss.detach().clone()
            else:
                update.accumulated_loss.add_(loss.detach())
            update.microbatch_groups += len(microbatch_groups)
            return ForwardBackwardResult(loss, loss_metrics, num_flops=self._forward_backward_num_flops)

        def finalize_gradients(self, loss_token_count: int) -> None:
            """Apply the global token denominator before optimizer clipping."""
            update = self._open_training_update
            if update is None or update.accumulated_loss is None or loss_token_count <= 0:
                raise ValueError("cannot finalize an empty training update")
            scale = update.provisional_denominator / loss_token_count
            if not math.isfinite(scale):
                raise ValueError("invalid split backward normalization")
            seen = set()
            with torch.no_grad():
                for part in self.model_parts:
                    for parameter in part.parameters():
                        gradient = parameter.grad
                        if gradient is not None and id(parameter) not in seen:
                            seen.add(id(parameter))
                            gradient.mul_(scale)
            self.loss = update.accumulated_loss * scale
            self.num_accumulation_steps = update.microbatch_groups

        def finish_update(self) -> None:
            """Release the rollback state after a confirmed optimizer commit."""
            self._open_training_update = None

        def abort_update(self) -> None:
            """Discard provisional gradients and restore forward-mutated state."""
            update = self._open_training_update
            if update is None:
                return
            self.optim.zero_grad(set_to_none=True)
            with torch.no_grad():
                for value, saved in update.router_buffers:
                    value.copy_(saved)
            torch.random.set_rng_state(update.cpu_rng)
            if update.device_rng is not None:
                torch.cuda.set_rng_state(update.device_rng, device=self.device)
            self.ntokens_seen = update.ntokens_seen
            self.num_accumulation_steps = update.num_accumulation_steps
            self.loss = update.loss
            self._open_training_update = None

        def forward_backward(
            self,
            *,
            microbatch_groups: list[list[TrainingMicrobatch]],
            global_loss_token_counts: int | torch.Tensor,
            global_routing_token_counts: torch.Tensor,
        ):
            if self._open_training_update is not None:
                raise RuntimeError("single-call backward cannot run during a split update")
            # TorchTitan registers its bias pre-hook before trainer setup.
            if self._apply_bias_schedule is not None:
                self._apply_bias_schedule(self.num_completed_steps + 1)
            aux_plugin = self._moe_aux_plugin
            if aux_plugin is not None:
                gvt = torch.as_tensor(global_loss_token_counts)
                main_gvt = gvt if gvt.ndim == 0 else gvt[0]
                aux_plugin.set_step_scale(gvt=main_gvt, gas=len(microbatch_groups))
            result = super().forward_backward(
                microbatch_groups=microbatch_groups,
                global_loss_token_counts=global_loss_token_counts,
                global_routing_token_counts=global_routing_token_counts,
            )
            if aux_plugin is not None:
                loss_mesh = self.parallelism_context.get_optional_mesh("loss")
                loss_pg = loss_mesh.get_group() if loss_mesh is not None else None
                aux_plugin.reduce_and_cache_counts(loss_pg=loss_pg)
            return result


def _unmetered_microbatches(batches):
    """Preserve the upstream partial-accumulation failure without timing each batch."""
    from torchtitan.components.data.loader import DataloaderExhaustedError

    yield from batches
    raise DataloaderExhaustedError()


if _TorchTitanTrainer is not None:

    class TitanInfraTrainer(_TorchTitanTrainer):
        """Run the optional batch validator before yielding microbatches.

        The validator belongs to Trainer because it inspects raw training
        batches rather than model execution. engine_cls also enables the MoE
        auxiliary-loss overrides. A missing validator is a pass-through.
        """

        engine_cls = TitanInfraTrainingEngine
        _batch_validator: Any = None

        def microbatch_generator(
            self, data_iterable: Iterable[TrainingMicrobatch]
        ) -> Iterator[TrainingMicrobatch]:
            local_batch_size = (
                self.config.training.num_tokens_per_microbatch_per_dp_rank
                // self.config.model.max_context_length
            )
            seq_len = self.config.model.max_context_length
            batches = (
                super().microbatch_generator(data_iterable)
                if getattr(self.metrics_processor, "scalars_enabled", True)
                else _unmetered_microbatches(data_iterable)
            )
            for microbatch in batches:
                validator = self._batch_validator
                if validator is not None:
                    step = self.engine.num_completed_steps + 1
                    input_dict, labels = _microbatch_to_legacy_2d(
                        microbatch, local_batch_size=local_batch_size, seq_len=seq_len,
                    )
                    if hasattr(data_iterable, "prepare_step"):
                        from functools import partial

                        data_iterable.group.collect(partial(validator, step, input_dict, labels))
                    else:
                        validator(step, input_dict, labels)
                yield microbatch
