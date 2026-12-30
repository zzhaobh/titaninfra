"""Offline training and shared extensions to TorchTitan's training engine.

OfflineTrainer binds the request on run() and inherits the native training
loop. TrainingEngine handles sequence positions, MoE loss scaling and
prediction updates. TorchTitan owns gradient synchronization across groups.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from torchtitan.components.data.types import TrainingMicrobatch

    from titaninfra.checkpointing.grain import Transaction
    from titaninfra.config import ModelConfig, StreamConfig, TrainConfig
    from titaninfra.data.block_metrics import BlockWindow
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.grain import _GrainCapture
    from titaninfra.engine.inkling2_mtp import SupervisedDraft
    from titaninfra.engine.mtp_objective import BuiltinMTPObjective
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput
    from titaninfra.monitoring.update_dispatch import UpdateDispatch
    from titaninfra.trainer import TrainResult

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
    from torchtitan.trainer import Trainer as TorchTitanTrainer
    from torchtitan.training_engine import ForwardBackwardResult
    from torchtitan.training_engine import TrainingEngine as TorchTitanTrainingEngine
except ImportError:
    TorchTitanTrainer = None
    TorchTitanTrainingEngine = None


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


if TorchTitanTrainingEngine is not None:

    class TrainingEngine(TorchTitanTrainingEngine):
        """Add MoE auxiliary-loss support with microbatch-safe timing.

        Sequence positions are set immediately before each microbatch forward,
        not during prefetch. Step scale is set once per optimizer step when
        global valid-token count and GAS are known. A missing plugin makes both
        overrides transparent pass-throughs.
        """

        _moe_aux_plugin: Any = None
        builtin_mtp: BuiltinMTPObjective | None = None
        builtin_mtp_metrics: dict[str, float | int]
        mini_draft: SupervisedDraft | None = None
        grain_group: Group | None = None
        mini_draft_metrics: dict[str, float | int | str]
        monitor_mini_draft: bool = False
        kernel_override_receipt: dict[str, object] | None = None

        @property
        def draft_only(self) -> bool:
            """Use the bound decoder's training request, independent of target LR or gradient flags."""
            return getattr(getattr(self.mini_draft, "draft", None), "draft_only", False)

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
            native = self.parallelism_context
            self.parallelism_context = _share_parallelism_context(native, self.config.parallelism)
            if self.parallelism_context is not native:
                # The engine seeded this rank and configured the new mesh.
                # Only a reused mesh may still have the previous job's timeout.
                from torchtitan.distributed import utils as dist_utils

                dist_utils.set_pg_timeouts(
                    timeout=timedelta(seconds=self.config.comm.init_timeout_seconds),
                    parallelism_context=self.parallelism_context,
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
            if self.builtin_mtp is not None:
                if not isinstance(labels, tuple):
                    raise ValueError("Built-in MTP requires shifted targets from the model")
                targets = self.builtin_mtp.targets(labels[0], model_kwargs, loss_kwargs)
                # The bound chunker splits loss kwargs along T. Shift the full
                # microbatch first so predictions can cross a chunk boundary.
                loss_kwargs = {**loss_kwargs, "mtp_weights": targets.weights}
                loss_kwargs.pop("mtp_target_mask", None)
                model_kwargs = {**model_kwargs, "mtp_input_valid_masks": targets.routing.unbind(1)}
            elif self.mini_draft is not None:
                if not isinstance(labels, torch.Tensor):
                    raise ValueError("Detached Mini training requires the main labels only")
                loss_kwargs = dict(loss_kwargs)
                self.mini_draft.record(
                    labels=labels, positions=model_kwargs["positions"], padding_mask=model_kwargs["padding_mask"],
                    loss_weights=loss_kwargs.get("loss_weights"),
                    mtp_target_mask=loss_kwargs.pop("mtp_target_mask", None),
                )
                if self.draft_only:
                    from torchtitan.distributed.fsdp import post_validate_fsdp_for_accelerator_graph

                    # The eager engine still aggregates real target CE for the
                    # finite check. ChunkedLossWrapper also skips inner backwards.
                    with torch.no_grad(), self.parallelism_context.activate_spmd(
                        typechecking=self.config.debug.spmd_typechecking,
                    ):
                        try:
                            predictions = self.model_parts[0](inputs, **model_kwargs)
                            loss, self.loss_metrics = self.loss_fn(predictions, labels, **loss_kwargs)
                            del predictions
                        finally:
                            # The loss may call a grouped head once per chunk.
                            # Finish the whole group before the next microbatch.
                            post_validate_fsdp_for_accelerator_graph(self.model_parts)
                    return loss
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
                or self.builtin_mtp is not None
                or self.mini_draft is not None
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
            # The last backward of each dispatch finishes FSDP and HSDP
            # reductions. FSDP accumulates the newly reduced result into .grad.
            result = self._run_eager_groups(
                microbatch_groups,
                update.provisional_denominator,
                global_routing_token_counts,
            )
            if update.accumulated_loss is None:
                update.accumulated_loss = result.loss.detach().clone()
            else:
                update.accumulated_loss.add_(result.loss.detach())
            update.microbatch_groups += len(microbatch_groups)
            return result

        def _run_eager_groups(
            self,
            microbatch_groups: list[list[TrainingMicrobatch]],
            global_loss_token_counts: int | torch.Tensor,
            global_routing_token_counts: torch.Tensor,
        ) -> ForwardBackwardResult:
            """Reuse TorchTitan's eager microbatch loop below the per-step target gradient reset."""
            denominator = torch.as_tensor(global_loss_token_counts, device=self.device)
            routing_counts = global_routing_token_counts.to(self.device)
            self._forward_backward_num_flops = 0
            self.num_accumulation_steps = len(microbatch_groups)
            if self.config.training.preprocess_microbatch_groups_lazily:
                self._global_routing_token_counts = routing_counts
                step_inputs = microbatch_groups
            else:
                step_inputs = self._preprocess_microbatch_groups(
                    microbatch_groups,
                    global_routing_token_counts=routing_counts,
                )
            loss, loss_metrics = self._run_forward_backward(step_inputs, denominator)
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

        def _frozen_draft_target(self) -> torch.nn.Module:
            if self.optim is not None and self.optim is not self.mini_draft:
                raise ValueError("draft_only requires no target optimizer or scheduler")
            if (
                self.mini_draft is None
                or not self.mini_draft.grain
                or self.builtin_mtp is not None
                or self._moe_aux_plugin is not None
                or self._apply_bias_schedule is not None
                or self.sdc_replayer is not None
                or self._forward_backward_accelerator_graph_enabled
                or self._accelerator_graph_per_microbatch_group_enabled
                or self.parallelism_context.pp_enabled
                or self.parallelism_context.cp_enabled
                or self.parallelism_context.tp_enabled
                or len(self.model_parts) != 1
            ):
                raise ValueError("draft_only requires one eager Grain target with PP=CP=TP=1")
            target = self.model_parts[0]
            if any(m.training for m in target.modules()) or any(
                p.requires_grad or p.grad is not None for p in target.parameters()
            ):
                raise ValueError("draft_only requires a frozen target in evaluation mode without gradients")
            if not 0 <= self.mini_draft.draft.version <= self.num_completed_steps:
                raise ValueError("draft_only version exceeds the completed data steps")
            return target

        def _forward_draft_only(
            self,
            draft: SupervisedDraft,
            microbatch_groups: list[list[TrainingMicrobatch]],
            global_loss_token_counts: int | torch.Tensor,
            global_routing_token_counts: torch.Tensor,
        ) -> ForwardBackwardResult:
            """Read frozen features in the normal eager loop and update only the private decoder."""
            from titaninfra.data.grain_workers import run_local

            def prepare():
                if not microbatch_groups or not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
                    raise ValueError("draft_only requires microbatches and enabled gradients for the draft")
                draft.receipt(0)
                return self._frozen_draft_target()

            try:
                # Fail on every rank before a peer enters a target all-gather.
                target = run_local(self.grain_group, prepare)
                self.garbage_collector.run(self.num_completed_steps + 1)
                with draft.capture(target, 0), torch.no_grad():
                    result = self._run_eager_groups(
                        microbatch_groups,
                        global_loss_token_counts,
                        global_routing_token_counts,
                    )
                    self.loss = result.loss
                    finite = torch.isfinite(self.loss).all().int()
                    if self.grain_group.size > 1:
                        # The private optimizer synchronizes all decoder replicas.
                        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
                    if not bool(finite):
                        raise FloatingPointError("Nonfinite draft_only target loss")
                # The private optimizer mutates here. optim_step only commits
                # the resulting version once all replicas agree.
                observe = vars(self).get("_observe_grain_optimizer")
                with observe() if observe is not None else nullcontext():
                    self._update_mini_draft(draft, result, policy_version=0)
                return result
            except BaseException:
                draft.abort()
                raise

        def _update_mini_draft(
            self,
            draft: SupervisedDraft,
            result: ForwardBackwardResult,
            *,
            policy_version: int,
        ) -> None:
            self.mini_draft_metrics = draft.update(self.model_parts[0], policy_version)
            if self.monitor_mini_draft:
                from titaninfra.monitoring.mtp_builtin import _ACTIVE, _LOSS

                # The detached objective already holds the global value.
                # Trainer sums this term over all waves and the loss mesh.
                mesh = self.parallelism_context.get_optional_mesh("loss")
                owner = mesh is None or mesh.get_local_rank() == 0
                row = result.loss_metrics[0][0]
                value = float(self.mini_draft_metrics["mtp/loss"]) if owner else 0.0
                row[_LOSS] = torch.tensor(value, device=self.device)
                row[_ACTIVE] = torch.tensor(int(self.mini_draft_metrics["mtp/updated"]), device=self.device)

        def forward_backward(
            self,
            *,
            microbatch_groups: list[list[TrainingMicrobatch]],
            global_loss_token_counts: int | torch.Tensor,
            global_routing_token_counts: torch.Tensor,
        ) -> ForwardBackwardResult:
            if self._open_training_update is not None:
                raise RuntimeError("single-call backward cannot run during a split update")
            draft = self.mini_draft
            if draft is not None and self.draft_only:
                return self._forward_draft_only(
                    draft,
                    microbatch_groups,
                    global_loss_token_counts,
                    global_routing_token_counts,
                )
            if self.builtin_mtp is not None:
                if draft is not None:
                    raise ValueError("Cannot train a detached and built-in MTP head together")
                global_loss_token_counts, global_routing_token_counts = self.builtin_mtp.global_counts(
                    microbatch_groups,
                    main_loss_count=global_loss_token_counts,
                    main_routing_count=global_routing_token_counts,
                    context=self.parallelism_context,
                    device=self.device,
                )
            # TorchTitan registers its bias pre-hook before trainer setup.
            if self._apply_bias_schedule is not None:
                self._apply_bias_schedule(self.num_completed_steps + 1)
            aux_plugin = self._moe_aux_plugin
            if aux_plugin is not None:
                gvt = torch.as_tensor(global_loss_token_counts)
                main_gvt = gvt if gvt.ndim == 0 else gvt[0]
                aux_plugin.set_step_scale(gvt=main_gvt, gas=len(microbatch_groups))
            with draft.capture(self.model_parts[0], self.num_completed_steps) if draft is not None else nullcontext():
                result = super().forward_backward(
                    microbatch_groups=microbatch_groups,
                    global_loss_token_counts=global_loss_token_counts,
                    global_routing_token_counts=global_routing_token_counts,
                )
            if self.builtin_mtp is not None:
                result = self.builtin_mtp.finish(self, result, global_loss_token_counts)
            elif draft is not None and self.grain_group is None:
                # Grain defers the private step until staging and the global
                # target finite check succeed. Standalone engines own it here.
                self._update_mini_draft(draft, result, policy_version=self.num_completed_steps)
            if aux_plugin is not None:
                loss_mesh = self.parallelism_context.get_optional_mesh("loss")
                loss_pg = loss_mesh.get_group() if loss_mesh is not None else None
                aux_plugin.reduce_and_cache_counts(loss_pg=loss_pg)
            return result

        def optim_step(self) -> torch.Tensor:
            if self.mini_draft is None:
                return super().optim_step()
            try:
                if self.draft_only:
                    self._frozen_draft_target()
                    if self.mini_draft.draft.pending is None:
                        raise RuntimeError("draft_only requires a pending private update before commit")
                    # The private step already clipped and applied its gradients.
                    # A consumed batch can have no eligible future labels. In
                    # that case only the trainer's data cursor advances.
                    grad_norm = torch.as_tensor(self.mini_draft_metrics["mtp/grad_norm"], device=self.device)
                    self.mini_draft.commit(policy_version=0)
                    self.num_completed_steps += 1
                    return grad_norm
                self.mini_draft.draft.validate_commit(self.num_completed_steps + 1)
                grad_norm = super().optim_step()
                self.mini_draft.commit(policy_version=self.num_completed_steps)
            except BaseException:
                self.mini_draft.abort()
                raise
            return grad_norm


def _unmetered_microbatches(batches):
    """Preserve the upstream partial-accumulation failure without timing each batch."""
    from torchtitan.components.data.loader import DataloaderExhaustedError

    yield from batches
    raise DataloaderExhaustedError()


if TorchTitanTrainer is not None:

    class OfflineTrainer(TorchTitanTrainer):
        """Prepare an offline recipe on run(), then use TorchTitan's native training loop."""

        engine_cls = TrainingEngine
        _batch_validator: Any = None

        if TYPE_CHECKING:
            # Assigned together in grain.build after the runtime is bound.
            grain_target: int
            grain_trim_alignment: int | None
            grain_key: str
            output: OrdinaryRunOutput
            transaction: Transaction
            # Installed by monitoring or on the first measured step.
            update_dispatch: UpdateDispatch
            _grain_blocks: BlockWindow
            _grain_window: dict[str, int]

        def __init__(
            self,
            model: ModelConfig,
            train: TrainConfig,
            streams: list[StreamConfig],
            *,
            hf_ckpt_path: str | None = None,
            task_name: str | None = None,
            _batch_validator: Callable | None = None,
        ) -> None:
            self._model_config = model
            self._train_config = train
            self._streams = streams
            self._hf_ckpt_path = hf_ckpt_path
            self._task_name = task_name
            self._batch_validator = _batch_validator
            self._started = False

        def run(self) -> TrainResult:
            """Validate, bind the requested plan and execute one training run."""
            from titaninfra.compile_cache.launch import training_cache
            from titaninfra.engine.pretrain import run_train
            from titaninfra.planning.inputs import resolve_grain_training
            from titaninfra.trainer import (
                _bind_training_plan,
                _build_training_inputs,
                _validate_training_inputs,
                _validate_training_request,
            )

            if self._started:
                raise RuntimeError("OfflineTrainer.run() already started. Construct a new trainer for another run.")
            self._started = True
            model, train = self._model_config, self._train_config
            _validate_training_request(model, train)
            train = resolve_grain_training(train, self._streams)
            binding = _bind_training_plan(model, train, self._streams)
            with training_cache(model, train):
                train, streams = _build_training_inputs(train, self._streams)
                _validate_training_inputs(model, train, streams)
                return run_train(
                    model, train, streams, self._hf_ckpt_path, self._task_name or train.task_name,
                    _batch_validator=self._batch_validator, _trainer=self,
                    **({"_binding": binding} if binding is not None else {}),
                )

        @classmethod
        def _from_runtime_config(cls, config, *, engine_cls=None) -> Self:
            """Bind an already-resolved TorchTitan config for low-level engine checks."""
            return cls.__new__(cls)._bind_runtime(config, engine_cls=engine_cls)

        def _bind_runtime(self, config, *, engine_cls=None) -> Self:
            # Engine selection is per instance. Never modify defaults on the shared class.
            if engine_cls is not None:
                self.engine_cls = engine_cls
            self._started = True
            super().__init__(config)
            return self

        def train_step(self, data_iterator: Iterator[TrainingMicrobatch]) -> None:
            if getattr(self, "grain_target", None) is not None:
                from titaninfra.engine.grain import dense_step, update

                # grain.build sets grain_target only after binding OfflineTrainingEngine.
                engine: _GrainCapture = self.engine
                return engine.grain_train_step(update, self, dense_step, data_iterator)

            loader = self.dataloader
            plan = getattr(loader, "quota_plan", None)
            if (
                plan is not None
                and loader.dp_world_size > 1
                and getattr(self.metrics_processor, "scalars_enabled", True)
            ):
                from titaninfra.engine._preload_tail import train_quota_step

                return train_quota_step(self, super().train_step, data_iterator)
            return super().train_step(data_iterator)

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
            # Closing the outer iterator must also unwind the metered
            # generator that still owns the final image batch.
            with closing(batches):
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
