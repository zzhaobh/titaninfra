"""Shared value-head actor-critic training engine (actor-critic R3 Task 3).

The gae arm (``PPOConfig(advantage_estimator="gae", critic=CriticConfig(...))``)
trains a tiny model-neutral value head on the SAME decoder hidden states the
policy loss consumes, reusing the existing ``_skip_lm_head`` hidden-state
protocol end to end:

* :class:`ValueHead` — one ``Linear(D, 1)`` over decoder hidden states,
  zero-initialized (``CriticConfig.value_head_init`` pins ``"zeros"`` as the
  only selection). No model names, layer counts or architecture switches.
* :class:`ActorCriticChunkedLossWrapper` — the ``ChunkedLossWrapper``
  composition of the Task 2 ``ActorCriticLossWrapper``. The engine attaches
  the value head once (``set_value_head``, mirroring the upstream
  ``set_lm_head``); each call computes the value predictions from a detached
  leaf of the SAME hidden states the chunked policy path consumes, passes
  them through the standard per-token loss-input chunking into the inner
  loss, and injects the value path's hidden gradient into the wrapper's
  single decoder backward — one ``loss.backward()`` carries policy + value
  gradients together, and the upstream ``Optim.step`` clips them in one
  combined grad-norm pass.
* :class:`ActorCriticEngineMixin` / :class:`ActorCriticTrainingEngine` — the
  engine integration. The head attaches to ``model_parts[0]`` inside
  ``_initialize_model`` — after the upstream model init/parallelization and
  before ``_initialize_optim``/``_initialize_checkpointer`` run, so the
  optimizer, scheduler and DCP checkpointer all see it — and the real path
  shards it as ONE independent FSDP unit with the decoder's dense-mesh
  resolution and mixed-precision dtypes. ``forward_values`` is the no-grad
  behavior-value pre-pass: it reuses the exact training preprocessing
  (``_preprocess_microbatch_groups``) on the same microbatch objects and
  restores the training counters afterwards. PP/CP/TP are loud construction
  errors (the root config already rejects them; this is the engine-seam
  re-check, exactly like the expert-replay mixin).
* :class:`ActorCriticExpertReplayEngineMixin` /
  :class:`ActorCriticExpertReplayTrainingEngine` (Task 5) — the actor-critic
  x R3 composition. The per-microbatch model call of the value pre-pass is
  the ``_forward_value_microbatch`` seam: the combined override pops the
  packed routes, activates its own ``ReplayState`` around the SAME forward
  and asserts exact layer-consumption closure, so the pre-pass consumes the
  identical routed experts as the training forward. Value-phase replay
  counters live in a separate accumulator and drain under
  ``expert_replay/value_*`` keys — never double-counted into, and never
  masking, the train phase.

The module imports torch/torchtitan at module level (like the sibling
batcher/loss modules); the RL trainer service imports it lazily inside its
factory functions only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config import TORCH_DTYPE_MAP

from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.engine import (
    ExpertReplayEngineMixin,
    _ReplayStepAccumulator,
)
from titaninfra.rl.expert_replay.state import activate_replay

__all__ = [
    "VALUE_HEAD_STATE_DICT_PREFIX",
    "ActorCriticChunkedLossWrapper",
    "ActorCriticEngineMixin",
    "ActorCriticExpertReplayEngineMixin",
    "ActorCriticExpertReplayTrainingEngine",
    "ActorCriticTrainingEngine",
    "ValueHead",
    "critic_checkpoint_type",
]

VALUE_HEAD_STATE_DICT_PREFIX = "value_head."
"""Train-side state-dict/FQN prefix of the attached value head.

The single source for the three consumers: the DCP checkpoint-type map
(NEW), the trainer service's HF/NCCL weight-source filter, and the optional
``lr_multiplier`` optimizer param-group pattern.
"""


class ValueHead(nn.Module):
    """Model-neutral scalar value head over decoder hidden states.

    One bias-carrying linear projection ``[D, 1]``; both parameters start at
    exactly zero, so the initial value function is identically zero and the
    first GAE targets are pure discounted rewards. ``forward`` maps ``[T, D]``
    hidden states to ``[T]`` value predictions.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim!r}")
        self.proj = nn.Linear(hidden_dim, 1, bias=True)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden).squeeze(-1)


def critic_checkpoint_type(fqn: str) -> ParamCheckpointType:
    """The critic arm's ``model_param_checkpoint_type_map`` function.

    ``value_head.*`` parameters are NEW: a fresh start keeps the zero init
    (the HF base snapshot carries no value head) and a resume reads them from
    the step checkpoint. Every other parameter is CHECKPOINT — saved, read
    from the base on a fresh start and from the checkpoint on a resume —
    which is exactly the pre-Task-3 save/load behavior. An old critic-free
    step checkpoint therefore misses the NEW keys and its resume fails loudly
    in DCP instead of silently re-initializing the critic mid-run.
    """
    if fqn.startswith(VALUE_HEAD_STATE_DICT_PREFIX):
        return ParamCheckpointType.NEW
    return ParamCheckpointType.CHECKPOINT


def _value_head_fsdp_config(
    *, parallelism_context: Any, precision: Any, parallelism: Any
) -> dict[str, Any]:
    """The ``fully_shard`` kwargs for the value head, mirroring the decoder.

    Same dense storage mesh (``resolve_fsdp_mesh``) and mixed-precision
    dtypes as the decoder's own FSDP units (the head holds no
    preserve-dtype parameters, so the policy is built directly without the
    per-parameter override), the same ``CPUOffloadPolicy`` when
    ``parallelism.fsdp_enable_cpu_offloading`` is set, and an explicit
    ``reshard_after_forward=False``: the head runs twice per training step
    (the no-grad value pre-pass and the training forward) with its backward
    detached from the decoder's, so keeping the tiny unit unsharded avoids a
    per-forward all-gather.
    """
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
    from torchtitan.distributed.fsdp import resolve_fsdp_mesh

    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
    fsdp_config: dict[str, Any] = {
        "mesh": dp_mesh,
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
            reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
            cast_forward_inputs=False,
        ),
        "reshard_after_forward": False,
    }
    if dp_mesh_dims is not None:
        fsdp_config["dp_mesh_dims"] = dp_mesh_dims
    if parallelism.fsdp_enable_cpu_offloading:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()
    return fsdp_config


def _distribute_value_head_params(value_head: nn.Module, parallelism_context: Any) -> None:
    """Materialize the head's plain parameters as SPMD-mesh DTensors.

    The decoder's parameters become DTensors on the dense SPMD mesh at model
    build time (``Module._spmd_distribute_state``); the late-attached head
    starts as plain tensors, and FSDP2 with ``dp_mesh_dims`` requires every
    parameter to be a DTensor on the full SPMD mesh. This mirrors the
    decoder's distribution exactly: the generic dense placement
    (``dense_param_placement(tp=spmd.R)`` — DP/CP/TP replicated; the DTensor
    bridge unfolds DP into storage axes), ``spmd_distribute_tensor`` and the
    ``spmd.assert_type`` annotation.
    """
    import spmd_types as spmd
    from torchtitan.distributed import spmd_types as tt_spmd
    from torchtitan.models.common.decoder_sharding import dense_param_placement

    layout = dense_param_placement(tp=spmd.R)
    mesh = parallelism_context.get_optional_mesh(
        [axis.value for axis in tt_spmd.spmd_axes(layout)],
        include_singleton_axes=True,
    )
    assert mesh is not None
    for module_name, module in value_head.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            requires_grad = param.requires_grad
            tensor = tt_spmd.spmd_distribute_tensor(param.detach(), mesh, layout)
            module.register_parameter(
                param_name, nn.Parameter(tensor, requires_grad=requires_grad)
            )
            registered = module._parameters[param_name]
            with tt_spmd.set_current_spmd_mesh(mesh):
                spmd.assert_type(registered, layout)


def _apply_value_head_fsdp(
    value_head: nn.Module, *, parallelism_context: Any, precision: Any, parallelism: Any
) -> None:
    """Shard the attached value head as ONE independent FSDP unit.

    Mirrors the decoder's own FSDP application: the parameters first become
    dense-placement DTensors on the SPMD mesh (see
    :func:`_distribute_value_head_params`), then ``fully_shard`` re-shards
    them along the data-parallel axes with the config from
    :func:`_value_head_fsdp_config`. FSDP's automatic gradient division is
    disabled exactly like the rest of the model — the RL losses are
    pre-normalized by the global token counts.
    """
    from torch.distributed.fsdp import FSDPModule, fully_shard
    from torchtitan.distributed.fsdp import disable_fsdp_gradient_division, enable_fsdp_symm_mem

    fsdp_config = _value_head_fsdp_config(
        parallelism_context=parallelism_context,
        precision=precision,
        parallelism=parallelism,
    )
    with parallelism_context.activate_spmd():
        _distribute_value_head_params(value_head, parallelism_context)
        fully_shard(value_head, **fsdp_config)
    # The decoder was configured before this head existed. Apply its communication
    # policy only to the new unit. The head has no ordered block prefetch chain.
    enable_fsdp_symm_mem(value_head, parallelism.fsdp_symm_mem_scope)
    disable_fsdp_gradient_division(value_head)
    if parallelism.fsdp_unshard_in_current_stream:
        assert isinstance(value_head, FSDPModule)
        value_head.set_unshard_in_current_stream(True)


class ActorCriticChunkedLossWrapper(ChunkedLossWrapper):
    """``ChunkedLossWrapper`` composition of the actor-critic loss.

    The wrapped inner loss is the Task 2 ``ActorCriticLossWrapper`` (policy
    loss + masked/clipped token-mean value loss). The value head is attached
    once by the engine via :meth:`set_value_head`; each call:

    1. detaches the incoming hidden states into a leaf that requires
       gradients exactly when they do,
    2. computes the value predictions from that leaf (so the per-chunk inner
       backwards never traverse the decoder),
    3. runs the standard chunked policy path with the predictions riding the
       per-token loss-input chunking, and
    4. injects the value path's accumulated hidden gradient into the
       wrapper's single decoder backward (:meth:`_gradient_backprop`).

    The returned loss therefore carries BOTH gradient contributions to the
    decoder hidden states in one ``loss.backward()``, while the value-head
    parameters accumulate their own gradients during the chunk backwards —
    the same lifecycle the lm_head follows.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        def __post_init__(self) -> None:
            # Explicit base call: zero-argument super() fails in slots=True dataclasses.
            ChunkedLossWrapper.Config.__post_init__(self)

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._value_head: nn.Module | None = None
        self._pending_value_input: torch.Tensor | None = None
        self._pending_values: torch.Tensor | None = None
        self._pending_values_leaf: torch.Tensor | None = None

    def set_value_head(self, value_head: nn.Module) -> None:
        """Set the shared value head. Must be called before the first __call__."""
        self._value_head = value_head

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self._value_head is None:
            raise RuntimeError(
                "ActorCriticChunkedLossWrapper requires set_value_head(...) "
                "before the first call; the actor-critic engine attaches the "
                "shared value head at model initialization"
            )
        if not isinstance(pred, torch.Tensor):
            raise ValueError(
                "the actor-critic arm supports a single hidden-state "
                f"prediction tensor, got {type(pred).__name__}; multi-output "
                "(tuple/MTP) models are rejected"
            )
        if (
            torch.is_grad_enabled()
            and not pred.requires_grad
            and any(param.requires_grad for param in self._value_head.parameters())
        ):
            raise RuntimeError(
                "the decoder output does not require gradients but the value "
                "head is trainable: the chunked wrapper would take the "
                "frozen-decoder early return, the value-gradient injection "
                "would never run and the critic would silently idle; unfreeze "
                "the decoder or freeze the value head explicitly"
            )
        value_input = pred.detach().requires_grad_(pred.requires_grad)
        values = self._value_head(value_input)
        # The chunked inner backwards accumulate into this detached leaf —
        # exactly the lifecycle the wrapper gives each hidden-state chunk —
        # so no chunk backward ever traverses the value-head graph twice.
        values_leaf = values.detach().requires_grad_(values.requires_grad)
        self._pending_value_input = value_input
        self._pending_values = values
        self._pending_values_leaf = values_leaf
        try:
            return super().__call__(
                pred,
                labels,
                global_loss_token_counts,
                values=values_leaf,
                **loss_inputs,
            )
        finally:
            self._pending_value_input = None
            self._pending_values = None
            self._pending_values_leaf = None

    def _gradient_backprop(
        self,
        hidden_states: tuple[torch.Tensor, ...],
        accumulated_grads: tuple[torch.Tensor, ...],
        total_loss: torch.Tensor,
    ) -> torch.Tensor:
        """Add the value path's hidden gradient to the decoder backward.

        The chunk backwards accumulated the value-loss gradient into the
        detached values leaf; one explicit backward through the value head
        (mirroring the decoder's GradAccumulator design) turns it into the
        value-head parameter gradients and the hidden-state contribution,
        which joins the policy path's accumulated gradient — so the ONE
        decoder backward carries the exact policy + value sum. A detached
        value output or a missing leaf gradient means the value path was
        severed from the hidden states — a wiring bug that would silently
        train on policy gradients only, so it fails loudly.
        """
        value_input = self._pending_value_input
        if value_input is not None and value_input.requires_grad:
            values = self._pending_values
            if values is None or not values.requires_grad:
                raise RuntimeError(
                    "the value path never backpropagated: the value head "
                    "output is detached from the hidden states, so the "
                    "decoder backward would silently miss the value gradient"
                )
            leaf_grad = self._pending_values_leaf.grad
            if leaf_grad is None:
                raise RuntimeError(
                    "the value path never backpropagated: no chunk backward "
                    "reached the value predictions, so the decoder backward "
                    "would silently miss the value gradient"
                )
            torch.autograd.backward(values, grad_tensors=leaf_grad)
            value_grad = value_input.grad
            if value_grad is None:
                raise RuntimeError(
                    "the value head backward produced no hidden-state "
                    "gradient; the value path is miswired"
                )
            accumulated_grads = (
                accumulated_grads[0] + value_grad.to(accumulated_grads[0].dtype),
                *accumulated_grads[1:],
            )
        return super()._gradient_backprop(hidden_states, accumulated_grads, total_loss)


class ActorCriticEngineMixin:
    """Shared value-head integration for the synchronous trainer engine.

    Composed with ``TitanInfraTrainingEngine`` (or a fake superclass in
    tests). Construction re-checks the non-pipeline, non-context-parallel,
    non-tensor-parallel boundary (the root config rejects critic x PP/CP/TP
    first; this is the engine-seam defense, mirroring the expert-replay
    mixin). TP>1 is rejected because the gathered decoder hidden states
    would replicate the value head on every TP rank and the hidden-gather
    backward would sum the redundant value gradients into a TP-fold
    amplification.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        parallelism_context = getattr(self, "parallelism_context", None)
        if parallelism_context is not None:
            if bool(getattr(parallelism_context, "pp_enabled", False)):
                raise ValueError(
                    "actor-critic PPO supports only the non-pipeline eager "
                    "path (pp=1): the value head reads decoder hidden states "
                    "on the last stage only and the value pre-pass shares the "
                    "non-PP preprocessing"
                )
            if bool(getattr(parallelism_context, "cp_enabled", False)):
                raise ValueError(
                    "actor-critic PPO does not support context parallelism "
                    "(cp=1 required): value targets align one value per packed "
                    "sequence position and CP shards that alignment"
                )
            if bool(getattr(parallelism_context, "tp_enabled", False)):
                raise ValueError(
                    "actor-critic PPO requires tensor parallelism tp=1: the "
                    "gathered hidden states would replicate the value head on "
                    "every TP rank and the hidden-gather backward would sum "
                    "the redundant value gradients into a TP-fold amplification"
                )

    def _initialize_model(self, *, hf_assets_path: str, create_seed_checkpoint: bool = False) -> None:
        super()._initialize_model(
            hf_assets_path=hf_assets_path,
            create_seed_checkpoint=create_seed_checkpoint,
        )
        model = self.model_parts[0]
        if getattr(model, "value_head", None) is not None:
            raise ValueError(
                "model_parts[0] already carries a value_head module; refusing "
                "to attach the actor-critic value head twice"
            )
        lm_head = getattr(model, "lm_head", None)
        hidden_dim = getattr(lm_head, "in_features", None)
        if lm_head is None or isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(
                "the actor-critic value head reads the decoder hidden size "
                "from model.lm_head.in_features; this model exposes no usable "
                f"lm_head (got {type(lm_head).__name__})"
            )
        device = lm_head.weight.device if hasattr(lm_head, "weight") else self.device
        # The lm_head's device IS the engine's init_device (cuda normally,
        # cpu under FSDP CPU offloading or seed checkpoints), so the head
        # materializes exactly where the decoder parameters live.
        value_head = ValueHead(hidden_dim).to(
            device=device, dtype=TORCH_DTYPE_MAP[self.precision.dtype]
        )
        model.add_module("value_head", value_head)
        if not create_seed_checkpoint:
            # The engine builds the optimizer and the checkpointer right
            # after this hook, so the sharded head is claimed by both.
            _apply_value_head_fsdp(
                value_head,
                parallelism_context=self.parallelism_context,
                precision=self.precision,
                parallelism=self.config.parallelism,
            )
        loss_fn = self.loss_fn
        if not isinstance(loss_fn, ActorCriticChunkedLossWrapper):
            raise ValueError(
                "the actor-critic engine requires the "
                "ActorCriticChunkedLossWrapper loss (got "
                f"{type(loss_fn).__name__}); wire the critic arm through the "
                "RL trainer service loss factory"
            )
        loss_fn.set_value_head(value_head)

    @torch.no_grad()
    def forward_values(
        self,
        *,
        microbatch_groups: list[Any],
        global_routing_token_counts: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        """No-grad behavior-value pre-pass over the training preprocessing.

        Runs the EXACT training preprocessing
        (``_preprocess_microbatch_groups``) on the same microbatch objects the
        training forward will consume, forwards each prepared input through
        the model (hidden states under ``_skip_lm_head``) and the value head,
        and returns one ``[T]`` value tensor per microbatch in the input
        ``[group][microbatch]`` nesting. The training counters
        (``ntokens_seen`` and the FLOP accumulator) are restored afterwards so
        only real training forwards advance them.
        """
        if not microbatch_groups:
            raise ValueError("microbatch_groups must not be empty.")
        value_head = getattr(self.model_parts[0], "value_head", None)
        if value_head is None:
            raise RuntimeError(
                "forward_values requires the attached value head; "
                "_initialize_model attaches it for the actor-critic engine"
            )
        # Mirror the training path (TrainingEngine.forward_backward): the
        # routing counts move onto the engine device BEFORE preprocessing —
        # the preprocessing/aux-loss consumers read device tensors.
        global_routing_token_counts = global_routing_token_counts.to(self.device)
        ntokens_seen = self.ntokens_seen
        num_flops = self._forward_backward_num_flops
        try:
            prepared_groups = self._preprocess_microbatch_groups(
                microbatch_groups,
                global_routing_token_counts=global_routing_token_counts,
            )
        finally:
            self.ntokens_seen = ntokens_seen
            self._forward_backward_num_flops = num_flops
        value_groups: list[list[torch.Tensor]] = []
        for prepared in prepared_groups:
            inputs, _labels, model_kwargs, _loss_kwargs = prepared
            if isinstance(inputs, tuple):
                raise ValueError(
                    "the actor-critic value pre-pass does not support "
                    "tuple/MTP microbatch inputs: value targets align exactly "
                    "one value per packed input position of a single tensor"
                )
            hidden = self._forward_value_microbatch(inputs, model_kwargs)
            if not isinstance(hidden, torch.Tensor):
                raise ValueError(
                    "the actor-critic value pre-pass expects the model to "
                    "return one hidden-state tensor (the _skip_lm_head "
                    f"protocol), got {type(hidden).__name__}"
                )
            value_groups.append([value_head(hidden)])
        return value_groups

    def _forward_value_microbatch(
        self, inputs: torch.Tensor, model_kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """One no-grad value pre-pass forward over one prepared microbatch.

        The base implementation is the plain model call under the SPMD
        context; the actor-critic x R3 composition
        (:class:`ActorCriticExpertReplayEngineMixin`) overrides it to pop the
        packed routes and activate the replay state around the SAME forward,
        so the pre-pass consumes the identical routed experts as the training
        microbatch path.
        """
        with self.parallelism_context.activate_spmd():
            return self.model_parts[0](inputs, **model_kwargs)


class ActorCriticExpertReplayEngineMixin(ActorCriticEngineMixin, ExpertReplayEngineMixin):
    """Actor-critic x R3: the value pre-pass replays the identical routes.

    Composes the two single-purpose mixins over one base (MRO: this mixin,
    :class:`ActorCriticEngineMixin`, :class:`ExpertReplayEngineMixin`, base).
    The training microbatch path is the expert-replay override unchanged —
    one ``ReplayState`` per microbatch around the parent delegation, exact
    layer-consumption closure, native fallback forbidden. The no-grad value
    pre-pass (``forward_values``) runs the SAME packed routes through its own
    per-microbatch ``ReplayState`` — the pre-pass values therefore come from
    the identical routed experts the training forward consumes, which is the
    equivalence the root config gate requires for this combination.

    Replay observability stays unambiguous by construction: the value phase
    notes into a SEPARATE accumulator (reset at the start of every
    ``forward_values`` call, exactly like the train-phase reset in
    ``forward_backward``), so the pre-pass never double-counts the train
    phase's route rows or consumed layers and can never mask a training
    forward that failed to consume a layer — each phase closes over its own
    state. ``drain_expert_replay_metrics`` returns the train snapshot
    unchanged plus the value snapshot under ``expert_replay/value_*`` keys
    (absent when no pre-pass ran), both bounded one-snapshot drains.
    """

    _expert_replay_value_accumulator: _ReplayStepAccumulator

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._expert_replay_value_accumulator = self._new_replay_accumulator()

    def forward_values(
        self,
        *,
        microbatch_groups: list[Any],
        global_routing_token_counts: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        # Per-step isolation for the value phase, mirroring the train-phase
        # reset in ExpertReplayEngineMixin.forward_backward: counters from a
        # failed or abandoned pre-pass never leak into the next drain.
        self._expert_replay_value_accumulator = self._new_replay_accumulator()
        return super().forward_values(
            microbatch_groups=microbatch_groups,
            global_routing_token_counts=global_routing_token_counts,
        )

    def _forward_value_microbatch(
        self, inputs: torch.Tensor, model_kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Replay-aware value pre-pass forward over one prepared microbatch.

        Pops the packed routes before the model call (the container is a
        trainer-side input, never a model kwarg), activates one
        ``ReplayState`` around the SAME forward the base mixin runs, and
        asserts exact layer-consumption closure before the values return —
        the pre-pass can no more fall back to native routing than the
        training path can. The prepared ``model_kwargs`` dict is built fresh
        by this pre-pass's own ``_preprocess_microbatch_groups`` call, so
        popping never disturbs the training forward's dict.
        """
        try:
            container = model_kwargs.pop("routed_experts")
        except KeyError:
            raise RuntimeError(
                "actor-critic x R3 value pre-pass: this microbatch carries no "
                "'routed_experts' model kwarg; the combined batcher must pack "
                "the recorded routes for every microbatch."
            ) from None
        if not isinstance(container, RoutedExpertsReplayInput):
            raise TypeError(
                "model_kwargs['routed_experts'] must be a RoutedExpertsReplayInput, got "
                f"{type(container).__name__}; native fallback is forbidden."
            )
        accumulator = self._expert_replay_value_accumulator
        state = accumulator.prepare_state(container, inputs.device, self._expert_replay_expected_layers)
        with activate_replay(state):
            hidden = super()._forward_value_microbatch(inputs, model_kwargs)
        if not state.all_layers_consumed():
            raise RuntimeError(
                "actor-critic x R3 value pre-pass closure violated: MoE layer(s) "
                f"{state.unconsumed_layer_indices} did not consume their recorded "
                f"routes column; expected exactly one consumption per layer in "
                f"{self._expert_replay_expected_layers}. Native fallback is forbidden."
            )
        accumulator.note_consumed_layers(len(state.consumed_layer_indices))
        # Only the state's per-microbatch counts move into the accumulator —
        # raw native/replay ID rows never do (same bound as the train phase).
        if state.compare_native_routes:
            accumulator.note_native_route_rows(state.native_route_rows, state.native_mismatch_rows)
        return hidden

    def drain_expert_replay_metrics(self) -> dict[str, Any]:
        """Train snapshot (unchanged keys) plus the value phase under ``value_``.

        Both accumulators reset on drain — a bounded, single-use-per-step
        interface. The value keys are absent when no pre-pass noted routes
        (e.g. a train-only step), never fabricated.
        """
        drained = super().drain_expert_replay_metrics()
        accumulator = self._expert_replay_value_accumulator
        self._expert_replay_value_accumulator = self._new_replay_accumulator()
        if not accumulator.empty:
            for key, value in accumulator.snapshot().items():
                drained[f"expert_replay/value_{key.removeprefix('expert_replay/')}"] = value
        return drained


try:
    from titaninfra.engine import train_step as _train_step
except ImportError:  # pragma: no cover - titaninfra.engine unavailable
    _train_step = None

_BaseTitanInfraEngine = (
    getattr(_train_step, "TitanInfraTrainingEngine", None) if _train_step is not None else None
)

if _BaseTitanInfraEngine is not None:

    class ActorCriticTrainingEngine(ActorCriticEngineMixin, _BaseTitanInfraEngine):
        """TitanInfraTrainingEngine with the shared value head (gae arm).

        Selected by the RL trainer service only for
        ``PPOConfig(advantage_estimator="gae")``; every other arm keeps the
        plain TitanInfraTrainingEngine (or the expert-replay subclass) with
        the exact legacy behavior. Synchronous non-PP/non-CP eager path only:
        PP/CP fail loudly at construction and tuple/MTP inputs in the value
        pre-pass.
        """

    class ActorCriticExpertReplayTrainingEngine(
        ActorCriticExpertReplayEngineMixin, _BaseTitanInfraEngine
    ):
        """TitanInfraTrainingEngine with the shared value head AND R3 replay.

        Selected by the RL trainer service only for the gae arm with
        ``algorithm.expert_replay.enabled``: the training microbatch path
        replays the recorded routes exactly like the critic-free R3 arm, and
        the no-grad value pre-pass activates its own ``ReplayState`` over the
        identical packed routes per microbatch, so the GAE targets and the
        policy/value update consume the same routed experts. The value and
        train replay observations drain under separate keys. Synchronous
        non-PP/non-CP/non-TP eager path only, exactly like both single arms.
        """
