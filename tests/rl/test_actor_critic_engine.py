"""Contract tests for the shared-head actor-critic training engine (R3 Task 3).

Expected production surface (``titaninfra.rl.services.actor_critic.engine``):

* ``ValueHead`` — the model-neutral scalar value head: one ``Linear(D, 1)``
  over decoder hidden states, zero-initialized (the only ``value_head_init``
  the config admits), mapping ``[T, D]`` hidden states to ``[T]`` values.
  No model names, layer counts or architecture switches.
* ``VALUE_HEAD_STATE_DICT_PREFIX`` — the single ``"value_head."`` prefix the
  trainer service filters out of the HF/NCCL weight source and the DCP
  checkpoint-type map matches on.
* ``critic_checkpoint_type(fqn)`` — the ``model_param_checkpoint_type_map``
  function: ``ParamCheckpointType.NEW`` for ``value_head.*`` (saved; a fresh
  start keeps the zero init, a resume reads the checkpoint), ``CHECKPOINT``
  for every other parameter (the pre-Task-3 save/load behavior).
* ``ActorCriticChunkedLossWrapper`` — the ``ChunkedLossWrapper`` composition
  of the Task 2 ``ActorCriticLossWrapper``: the engine attaches the value
  head once (``set_value_head``, mirroring the upstream ``set_lm_head``),
  each call computes the value predictions from the SAME hidden states the
  chunked policy path consumes (through a detached leaf), chunks them with
  the other per-token loss inputs, and injects the value path's hidden
  gradient into the wrapper's single decoder backward — one
  ``loss.backward()`` propagates policy + value gradients together.
* ``ActorCriticEngineMixin`` / ``ActorCriticTrainingEngine`` — the engine
  integration: the value head is attached to ``model_parts[0]`` after the
  upstream model init/parallelization and before the optimizer/checkpointer
  exist (an independent FSDP unit on the real path), the loss wrapper is
  wired to it, PP/CP are loud construction errors, and the no-grad
  ``forward_values`` pre-pass reuses the exact training preprocessing
  (``_preprocess_microbatch_groups``) without disturbing the training
  counters.

Scope limits (deliberate): the mixin tests use a fake superclass (the same
documented local boundary as the expert-replay engine tests); the real
FSDP/DCP numerics of the attached head run on the GPU dev node, while the
real CPU evidence here is the actual ``ChunkedLossWrapper`` + loss
composition and a real single-rank DCP save/load round trip.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torchtitan.components.checkpointer import CheckpointManager, ParamCheckpointType
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config.function import CallableFunction
from torchtitan.rl.trainer.losses.grpo import GRPOLoss

from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.state import current_replay_state
from titaninfra.rl.services.actor_critic.engine import (
    VALUE_HEAD_STATE_DICT_PREFIX,
    ActorCriticChunkedLossWrapper,
    ActorCriticEngineMixin,
    ActorCriticExpertReplayEngineMixin,
    ValueHead,
    critic_checkpoint_type,
)
from titaninfra.rl.services.actor_critic.loss import ActorCriticLossWrapper

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _engine_source_path() -> Path:
    spec = importlib.util.find_spec("titaninfra.rl.services.actor_critic.engine")
    assert spec is not None and spec.origin, "actor_critic engine module missing"
    return Path(spec.origin)


# ---------------------------------------------------------------------------
# ValueHead: zero-initialized, model-neutral scalar head
# ---------------------------------------------------------------------------


def test_value_head_is_zero_initialized_and_maps_hidden_states_to_scalars():
    head = ValueHead(8)
    for param in head.parameters():
        assert bool((param == 0).all()), "the value head must start at exactly zero"
    hidden = torch.randn(5, 8)
    values = head(hidden)
    assert values.shape == (5,)
    assert bool((values == 0).all()), "a zero head predicts exactly zero values"
    # Non-zero weights give the plain linear readout of the hidden states.
    with torch.no_grad():
        for param in head.parameters():
            param.add_(torch.randn_like(param))
    expected = torch.nn.functional.linear(
        hidden, head.proj.weight, head.proj.bias
    ).squeeze(-1)
    torch.testing.assert_close(head(hidden), expected)


def test_value_head_carries_no_model_specific_names():
    tree = ast.parse(_engine_source_path().read_text(encoding="utf-8"), filename="engine.py")
    banned = {"kimi", "moonshot", "deepseek", "qwen", "llama"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for name in names:
                root = name.split(".")[0].lower()
                assert root not in banned, f"engine must stay model-neutral, imports {name}"


def test_value_head_state_dict_prefix_is_the_shared_filter_constant():
    assert VALUE_HEAD_STATE_DICT_PREFIX == "value_head."
    head = ValueHead(4)
    model = nn.Module()
    model.add_module("value_head", head)
    assert all(
        name.startswith(VALUE_HEAD_STATE_DICT_PREFIX) for name in model.state_dict()
    )


# ---------------------------------------------------------------------------
# critic_checkpoint_type: value head is NEW, everything else CHECKPOINT
# ---------------------------------------------------------------------------


def test_critic_checkpoint_type_maps_value_head_to_new_and_the_rest_to_checkpoint():
    assert critic_checkpoint_type("value_head.proj.weight") is ParamCheckpointType.NEW
    assert critic_checkpoint_type("value_head.proj.bias") is ParamCheckpointType.NEW
    assert critic_checkpoint_type("layers.0.attn.wq.weight") is ParamCheckpointType.CHECKPOINT
    assert critic_checkpoint_type("lm_head.weight") is ParamCheckpointType.CHECKPOINT
    assert critic_checkpoint_type("tok_embeddings.weight") is ParamCheckpointType.CHECKPOINT


# ---------------------------------------------------------------------------
# ActorCriticChunkedLossWrapper: real ChunkedLossWrapper composition
# ---------------------------------------------------------------------------

_T, _D, _V = 8, 4, 6


def _loss_inputs(seed: int = 7, *, num_tokens: int = _T):
    generator = torch.Generator().manual_seed(seed)
    return {
        "labels": torch.randint(0, _V, (num_tokens,), generator=generator),
        "generator_logprobs": -torch.rand(num_tokens, generator=generator),
        "temperature": torch.ones(num_tokens),
        "advantages": torch.randn(num_tokens, generator=generator),
        "loss_mask": torch.rand(num_tokens, generator=generator) > 0.25,
        "returns": torch.randn(num_tokens, generator=generator),
        "old_values": torch.randn(num_tokens, generator=generator),
    }


def _wrapper(*, num_chunks: int, value_coef: float = 0.5, value_clip_eps: float | None = 0.3):
    wrapper = ActorCriticChunkedLossWrapper(
        ActorCriticChunkedLossWrapper.Config(
            num_chunks=num_chunks,
            loss_fn=ActorCriticLossWrapper.Config(
                policy_loss=GRPOLoss.Config(clip_eps=0.2, global_vocab_size=None),
                value_coef=value_coef,
                value_clip_eps=value_clip_eps,
            ),
        )
    )
    return wrapper


def _reference_modules(seed: int = 3):
    generator = torch.Generator().manual_seed(seed)
    lm_head = nn.Linear(_D, _V, bias=False)
    value_head = ValueHead(_D)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(_V, _D, generator=generator) * 0.5)
        value_head.proj.weight.copy_(torch.randn(1, _D, generator=generator) * 0.5)
        value_head.proj.bias.copy_(torch.randn(1, generator=generator) * 0.5)
    return lm_head, value_head


def _reference_backward(hidden, lm_head, value_head, inputs, *, value_coef, value_clip_eps, gvt):
    """The unchunked autograd reference: one loss, one backward."""
    logits = lm_head(hidden)
    values = value_head(hidden)
    loss_fn = ActorCriticLossWrapper.Config(
        policy_loss=GRPOLoss.Config(clip_eps=0.2, global_vocab_size=None),
        value_coef=value_coef,
        value_clip_eps=value_clip_eps,
    ).build()
    total, metrics = loss_fn(
        logits,
        inputs["labels"],
        gvt,
        generator_logprobs=inputs["generator_logprobs"],
        temperature=inputs["temperature"],
        advantages=inputs["advantages"],
        loss_mask=inputs["loss_mask"],
        values=values,
        returns=inputs["returns"],
        old_values=inputs["old_values"],
    )
    total.backward()
    return total.detach(), metrics


@pytest.mark.parametrize("num_chunks", (1, 2, 4))
def test_chunked_actor_critic_loss_matches_the_unchunked_reference(num_chunks):
    inputs = _loss_inputs()
    gvt = torch.tensor(6.0)
    hidden_seed = torch.randn(_T, _D, generator=torch.Generator().manual_seed(11))

    # Reference: plain unchunked autograd on the same modules/inputs.
    lm_head_ref, value_head_ref = _reference_modules()
    hidden_ref = hidden_seed.clone().requires_grad_(True)
    total_ref, metrics_ref = _reference_backward(
        hidden_ref,
        lm_head_ref,
        value_head_ref,
        inputs,
        value_coef=0.5,
        value_clip_eps=0.3,
        gvt=gvt,
    )

    # Chunked: the wrapper owns the value head and the hidden-gradient bridge.
    lm_head, value_head = _reference_modules()
    wrapper = _wrapper(num_chunks=num_chunks, value_coef=0.5, value_clip_eps=0.3)
    wrapper.set_lm_head(lm_head)
    wrapper.set_value_head(value_head)
    hidden = hidden_seed.clone().requires_grad_(True)
    total, metrics = wrapper(
        hidden,
        inputs["labels"],
        gvt,
        generator_logprobs=inputs["generator_logprobs"],
        temperature=inputs["temperature"],
        advantages=inputs["advantages"],
        loss_mask=inputs["loss_mask"],
        returns=inputs["returns"],
        old_values=inputs["old_values"],
    )
    total.backward()

    torch.testing.assert_close(total, total_ref)
    torch.testing.assert_close(hidden.grad, hidden_ref.grad)
    torch.testing.assert_close(lm_head.weight.grad, lm_head_ref.weight.grad)
    torch.testing.assert_close(value_head.proj.weight.grad, value_head_ref.proj.weight.grad)
    torch.testing.assert_close(value_head.proj.bias.grad, value_head_ref.proj.bias.grad)
    for key in ("value_loss/mean", "value_loss/clip_frac"):
        assert key in metrics, f"chunked metrics lost {key}"
        torch.testing.assert_close(metrics[key], metrics_ref[key])


def test_chunked_actor_critic_hidden_gradient_is_the_policy_plus_value_sum():
    """The single decoder backward carries BOTH gradient contributions."""
    inputs = _loss_inputs()
    gvt = torch.tensor(6.0)
    hidden_seed = torch.randn(_T, _D, generator=torch.Generator().manual_seed(13))
    lm_head, value_head = _reference_modules()

    # Unchunked references on identical modules: the full total and the
    # policy term alone (the difference is the value contribution).
    hidden_total = hidden_seed.clone().requires_grad_(True)
    _reference_backward(
        hidden_total, lm_head, value_head, inputs,
        value_coef=1.0, value_clip_eps=0.3, gvt=gvt,
    )
    hidden_policy = hidden_seed.clone().requires_grad_(True)
    policy_loss, _policy_metrics = GRPOLoss.Config(
        clip_eps=0.2, global_vocab_size=None
    ).build()(
        lm_head(hidden_policy),
        inputs["labels"],
        gvt,
        generator_logprobs=inputs["generator_logprobs"],
        temperature=inputs["temperature"],
        advantages=inputs["advantages"],
        loss_mask=inputs["loss_mask"],
    )
    policy_loss.backward()
    value_contribution = hidden_total.grad - hidden_policy.grad
    assert value_contribution.abs().sum() > 0, (
        "the value path must contribute to the decoder hidden gradient"
    )

    wrapper = _wrapper(num_chunks=2, value_coef=1.0, value_clip_eps=0.3)
    wrapper.set_lm_head(lm_head)
    wrapper.set_value_head(value_head)
    hidden = hidden_seed.clone().requires_grad_(True)
    total, _metrics = wrapper(
        hidden,
        inputs["labels"],
        gvt,
        generator_logprobs=inputs["generator_logprobs"],
        temperature=inputs["temperature"],
        advantages=inputs["advantages"],
        loss_mask=inputs["loss_mask"],
        returns=inputs["returns"],
        old_values=inputs["old_values"],
    )
    total.backward()
    # One backward on the chunked loss equals the reference total gradient,
    # which is exactly policy + value.
    torch.testing.assert_close(hidden.grad, hidden_total.grad)
    torch.testing.assert_close(
        hidden.grad - hidden_policy.grad, value_contribution
    )


def test_chunked_actor_critic_wrapper_requires_the_value_head():
    wrapper = _wrapper(num_chunks=1)
    wrapper.set_lm_head(nn.Linear(_D, _V, bias=False))
    hidden = torch.randn(_T, _D, requires_grad=True)
    inputs = _loss_inputs()
    with pytest.raises(RuntimeError, match="value head"):
        wrapper(
            hidden,
            inputs["labels"],
            None,
            generator_logprobs=inputs["generator_logprobs"],
            temperature=inputs["temperature"],
            advantages=inputs["advantages"],
            loss_mask=inputs["loss_mask"],
            returns=inputs["returns"],
            old_values=inputs["old_values"],
        )


def test_chunked_actor_critic_wrapper_rejects_multi_output_predictions():
    wrapper = _wrapper(num_chunks=1)
    wrapper.set_lm_head(nn.Linear(_D, _V, bias=False))
    wrapper.set_value_head(ValueHead(_D))
    inputs = _loss_inputs()
    with pytest.raises(ValueError, match="single hidden-state"):
        wrapper(
            (torch.randn(_T, _D), torch.randn(_T, _D)),
            (inputs["labels"], inputs["labels"]),
            None,
            generator_logprobs=inputs["generator_logprobs"],
            temperature=inputs["temperature"],
            advantages=inputs["advantages"],
            loss_mask=inputs["loss_mask"],
            returns=inputs["returns"],
            old_values=inputs["old_values"],
        )


def test_chunked_actor_critic_wrapper_fails_loud_when_the_value_path_never_backpropagates():
    """A value head whose output is detached from its input is a wiring bug:
    the bridge must refuse to run a decoder backward missing the value
    gradient instead of silently training on policy gradients only."""

    class _DetachedValueHead(nn.Module):
        def forward(self, hidden):
            return hidden.detach().sum(dim=-1) * 0.0

    wrapper = _wrapper(num_chunks=2)
    wrapper.set_lm_head(nn.Linear(_D, _V, bias=False))
    wrapper.set_value_head(_DetachedValueHead())
    hidden = torch.randn(_T, _D, requires_grad=True)
    inputs = _loss_inputs()
    with pytest.raises(RuntimeError, match="value"):
        wrapper(
            hidden,
            inputs["labels"],
            None,
            generator_logprobs=inputs["generator_logprobs"],
            temperature=inputs["temperature"],
            advantages=inputs["advantages"],
            loss_mask=inputs["loss_mask"],
            returns=inputs["returns"],
            old_values=inputs["old_values"],
        )


def test_chunked_actor_critic_wrapper_config_builds_the_subclass():
    config = ActorCriticChunkedLossWrapper.Config(
        num_chunks=2,
        loss_fn=ActorCriticLossWrapper.Config(
            policy_loss=GRPOLoss.Config(clip_eps=0.2, global_vocab_size=None),
            value_coef=0.5,
        ),
    )
    built = config.build()
    assert type(built) is ActorCriticChunkedLossWrapper
    assert isinstance(built, ChunkedLossWrapper)


# ---------------------------------------------------------------------------
# ActorCriticEngineMixin: attach, guards, forward_values (fake superclass)
# ---------------------------------------------------------------------------


class _FakeLMHead(nn.Module):
    def __init__(self, dim: int, vocab: int = 6):
        super().__init__()
        self.in_features = dim
        self.weight = nn.Parameter(torch.zeros(vocab, dim))


class _FakeModel(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.lm_head = _FakeLMHead(dim)
        self.embed = nn.Linear(dim, dim)

    def forward(self, inputs, **kwargs):
        return self.embed(inputs.float())


class _FakeParallelismContext:
    pp_enabled = False
    cp_enabled = False
    tp_enabled = False

    def __init__(self, *, pp: bool = False, cp: bool = False, tp: bool = False):
        self.pp_enabled = pp
        self.cp_enabled = cp
        self.tp_enabled = tp

    def activate_spmd(self, **kwargs):
        return contextlib.nullcontext()


class _FakeEngineBase:
    """The upstream surface the mixin drives, without torchtitan."""

    def __init__(self, *args, model=None, loss_fn=None, pp=False, cp=False, tp=False, **kwargs):
        self.model_parts = [model if model is not None else _FakeModel()]
        self.loss_fn = loss_fn
        self.parallelism_context = _FakeParallelismContext(pp=pp, cp=cp, tp=tp)
        self.precision = SimpleNamespace(dtype="float32", param_dtype="float32", reduce_dtype="float32")
        self.config = SimpleNamespace(
            parallelism=SimpleNamespace(
                fsdp_enable_cpu_offloading=False, fsdp_reshard_after_forward="default",
                fsdp_symm_mem_scope=None, fsdp_unshard_in_current_stream=False,
            )
        )
        self.device = torch.device("cpu")
        self.ntokens_seen = 0
        self._forward_backward_num_flops = 0
        self._moe_aux_plugin = None
        self.preprocessed_groups: list = []
        self.preprocessed_routing_counts: list = []
        super().__init__()

    def _initialize_model(self, *, hf_assets_path, create_seed_checkpoint=False):
        self.model_initialized = True

    def _preprocess_microbatch_group(self, microbatch_group, *, global_routing_token_counts):
        self.preprocessed_groups.append(microbatch_group)
        self.ntokens_seen += 1
        self._forward_backward_num_flops += 1
        # The real non-PP shape: (inputs, labels, model_kwargs, loss_kwargs).
        return (microbatch_group[0], microbatch_group[0], {}, {})

    def _preprocess_microbatch_groups(self, microbatch_groups, *, global_routing_token_counts):
        self.preprocessed_routing_counts.append(global_routing_token_counts)
        return [
            self._preprocess_microbatch_group(group, global_routing_token_counts=global_routing_token_counts)
            for group in microbatch_groups
        ]


class _MixinEngine(ActorCriticEngineMixin, _FakeEngineBase):
    pass


def _real_wrapper(dim: int = 4) -> ActorCriticChunkedLossWrapper:
    wrapper = _wrapper(num_chunks=1)
    wrapper.set_lm_head(_FakeLMHead(dim))
    return wrapper


def test_mixin_rejects_pipeline_parallelism_at_construction():
    with pytest.raises(ValueError, match="pp=1|pipeline"):
        _MixinEngine(pp=True)


def test_mixin_rejects_context_parallelism_at_construction():
    with pytest.raises(ValueError, match="cp=1|context"):
        _MixinEngine(cp=True)


def test_mixin_rejects_tensor_parallelism_at_construction():
    # TP>1 would replicate the value head behind the hidden-state gather on
    # every TP rank; the gather backward would sum the redundant value
    # gradients into a TP-fold amplification. Forged topology, loud error.
    with pytest.raises(ValueError, match="tp=1|tensor parallel"):
        _MixinEngine(tp=True)


def test_value_head_fsdp_config_mirrors_the_decoder_policy():
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy

    from titaninfra.rl.services.actor_critic.engine import _value_head_fsdp_config

    class _SizeOneMesh:
        def size(self):
            return 1

    class _Context:
        cp_enabled = False
        dp_replicate_enabled = False

        def get_activated_mesh(self, axes):
            return _SizeOneMesh()

    mesh = _SizeOneMesh()

    class _MeshContext(_Context):
        def get_activated_mesh(self, axes):
            return mesh

    precision = SimpleNamespace(
        dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"
    )
    parallelism = SimpleNamespace(
        fsdp_enable_cpu_offloading=False, fsdp_reshard_after_forward="default"
    )
    config = _value_head_fsdp_config(
        parallelism_context=_MeshContext(), precision=precision, parallelism=parallelism
    )
    assert config["mesh"] is mesh
    policy = config["mp_policy"]
    assert isinstance(policy, MixedPrecisionPolicy)
    assert policy.param_dtype is torch.bfloat16
    assert policy.reduce_dtype is torch.float32
    # The head runs twice per step (value pre-pass + training forward) with
    # its backward detached from the decoder's: the review-pinned policy
    # keeps the tiny unit unsharded instead of re-gathering per forward.
    assert config["reshard_after_forward"] is False
    assert "offload_policy" not in config

    offloaded = _value_head_fsdp_config(
        parallelism_context=_MeshContext(),
        precision=precision,
        parallelism=SimpleNamespace(
            fsdp_enable_cpu_offloading=True, fsdp_reshard_after_forward="default"
        ),
    )
    assert isinstance(offloaded["offload_policy"], CPUOffloadPolicy)
    assert offloaded["reshard_after_forward"] is False


def test_distribute_value_head_params_mirrors_the_decoder_dense_placement(monkeypatch):
    """The late-attached head's plain params must become dense-placement
    DTensors on the SPMD mesh BEFORE fully_shard (FSDP2 with dp_mesh_dims
    rejects plain tensors — first observed on the real GPU run)."""
    import spmd_types as spmd
    from torchtitan.distributed import spmd_types as tt_spmd
    from torchtitan.models.common.decoder_sharding import dense_param_placement

    from titaninfra.rl.services.actor_critic.engine import _distribute_value_head_params

    distributed: list = []
    asserted: list = []
    sentinel_mesh = object()
    monkeypatch.setattr(
        tt_spmd,
        "spmd_distribute_tensor",
        lambda tensor, mesh, layout: distributed.append((mesh, layout)) or tensor,
    )
    monkeypatch.setattr(
        spmd, "assert_type", lambda tensor, layout: asserted.append(layout)
    )
    monkeypatch.setattr(
        tt_spmd, "set_current_spmd_mesh", lambda mesh: contextlib.nullcontext()
    )

    class _Context:
        def get_optional_mesh(self, axes, *, include_singleton_axes=False):
            assert include_singleton_axes is True
            return sentinel_mesh

    head = ValueHead(4)
    _distribute_value_head_params(head, _Context())

    expected_layout = dense_param_placement(tp=spmd.R)
    # weight AND bias, each distributed once on the dense mesh and annotated.
    assert len(distributed) == 2
    assert len(asserted) == 2
    for mesh, layout in distributed:
        assert mesh is sentinel_mesh
        assert layout == expected_layout
    for layout in asserted:
        assert layout == expected_layout
    # Parameters stay registered, real tensors (the monkeypatched distribute
    # passes them through), and keep requires_grad.
    for param in head.parameters():
        assert isinstance(param, torch.nn.Parameter)
        assert param.requires_grad


def test_apply_value_head_fsdp_distributes_before_fully_shard(monkeypatch):
    """Static-order pin: distribution runs inside the SPMD region, before
    fully_shard claims the parameters."""
    tree = ast.parse(_engine_source_path().read_text(encoding="utf-8"), filename="engine.py")
    apply_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_value_head_fsdp"
    )
    calls = [
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(apply_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
    ]
    assert "_distribute_value_head_params" in calls
    assert calls.index("_distribute_value_head_params") < calls.index("fully_shard"), (
        "the head parameters must become SPMD DTensors before fully_shard"
    )


@pytest.mark.parametrize("scope", [None, "dense", "all"])
@pytest.mark.parametrize("current_stream", [False, True])
def test_late_value_head_applies_decoder_communication_policy_once(monkeypatch, scope, current_stream):
    from torch.distributed import fsdp as torch_fsdp
    from torchtitan.distributed import fsdp as titan_fsdp

    from titaninfra.rl.services.actor_critic import engine as critic

    engine = _MixinEngine(loss_fn=_real_wrapper())
    model = engine.model_parts[0]
    if scope is not None:
        engine.config.parallelism.fsdp_symm_mem_scope = scope
    if current_stream:
        engine.config.parallelism.fsdp_unshard_in_current_stream = True
    events = []

    def shard(head, **kwargs):
        assert head is model.value_head
        assert kwargs["reshard_after_forward"] is False
        events.append("shard")
        head.set_force_sum_reduction_for_comms = lambda enabled: events.append(("force_sum", enabled))
        head.set_symm_mem_for_comm = lambda: events.append("symmetric")
        head.set_gradient_divide_factor = lambda factor: events.append(("divide", factor))
        head.set_unshard_in_current_stream = lambda enabled: events.append(("current", enabled))

    enable = titan_fsdp.enable_fsdp_symm_mem

    def apply_scope(head, selected):
        assert head is model.value_head
        events.append(("scope", selected))
        enable(head, selected)

    # Use TorchTitan's own scope filter and gradient policy on a CPU stand-in
    # for the single FSDP unit, without a distributed process group.
    monkeypatch.setattr(critic, "_distribute_value_head_params", lambda head, context: events.append("place"))
    monkeypatch.setattr(torch_fsdp, "fully_shard", shard)
    monkeypatch.setattr(torch_fsdp, "FSDPModule", ValueHead)
    monkeypatch.setattr(titan_fsdp, "FSDPModule", ValueHead)
    monkeypatch.setattr(titan_fsdp, "resolve_fsdp_mesh", lambda context: (object(), None))
    monkeypatch.setattr(titan_fsdp, "enable_fsdp_symm_mem", apply_scope)
    engine._initialize_model(hf_assets_path="unused")
    expected = ["place", "shard", ("scope", scope)]
    if scope is not None:
        expected.extend([("force_sum", True), "symmetric"])
    expected.append(("divide", 1.0))
    if current_stream:
        expected.append(("current", True))
    assert events == expected
    with pytest.raises(ValueError, match="already"):
        engine._initialize_model(hf_assets_path="unused")
    assert events == expected


def test_initialize_model_places_the_head_on_the_lm_head_device(monkeypatch):
    monkeypatch.setattr(
        "titaninfra.rl.services.actor_critic.engine._apply_value_head_fsdp",
        lambda module, *, parallelism_context, precision, parallelism: None,
    )
    engine = _MixinEngine(loss_fn=_real_wrapper())
    engine._initialize_model(hf_assets_path="unused")
    head = engine.model_parts[0].value_head
    assert head.proj.weight.device == engine.model_parts[0].lm_head.weight.device
    assert head.proj.weight.dtype == torch.float32


def test_initialize_model_attaches_a_zeroed_value_head_and_wires_the_loss(monkeypatch):
    shard_calls = []
    monkeypatch.setattr(
        "titaninfra.rl.services.actor_critic.engine._apply_value_head_fsdp",
        lambda module, *, parallelism_context, precision, parallelism: shard_calls.append(module),
    )
    wrapper = _real_wrapper()
    engine = _MixinEngine(loss_fn=wrapper)
    engine._initialize_model(hf_assets_path="unused")

    model = engine.model_parts[0]
    head = getattr(model, "value_head", None)
    assert isinstance(head, ValueHead), "the value head must attach to model_parts[0]"
    for param in head.parameters():
        assert bool((param == 0).all()), "the attached head must be zero-initialized"
    assert head.proj.in_features == model.lm_head.in_features
    assert wrapper._value_head is head, "the loss wrapper must consume the attached head"
    assert shard_calls == [head], (
        "the real path shards the head as its own FSDP unit before the "
        "optimizer/checkpointer are built"
    )


def test_initialize_model_skips_fsdp_for_a_seed_checkpoint(monkeypatch):
    shard_calls = []
    monkeypatch.setattr(
        "titaninfra.rl.services.actor_critic.engine._apply_value_head_fsdp",
        lambda module, *, parallelism_context, precision, parallelism: shard_calls.append(module),
    )
    engine = _MixinEngine(loss_fn=_real_wrapper())
    engine._initialize_model(hf_assets_path="unused", create_seed_checkpoint=True)
    assert isinstance(engine.model_parts[0].value_head, ValueHead)
    assert shard_calls == []


def test_initialize_model_rejects_a_double_attach(monkeypatch):
    monkeypatch.setattr(
        "titaninfra.rl.services.actor_critic.engine._apply_value_head_fsdp",
        lambda module, *, parallelism_context, precision, parallelism: None,
    )
    engine = _MixinEngine(loss_fn=_real_wrapper())
    engine._initialize_model(hf_assets_path="unused")
    with pytest.raises(ValueError, match="already"):
        engine._initialize_model(hf_assets_path="unused")


def test_initialize_model_rejects_a_model_without_lm_head(monkeypatch):
    monkeypatch.setattr(
        "titaninfra.rl.services.actor_critic.engine._apply_value_head_fsdp",
        lambda module, *, parallelism_context, precision, parallelism: None,
    )

    class _NoHead(nn.Module):
        def forward(self, inputs, **kwargs):
            return inputs

    engine = _MixinEngine(model=_NoHead(), loss_fn=_real_wrapper())
    with pytest.raises(ValueError, match="lm_head"):
        engine._initialize_model(hf_assets_path="unused")


def test_initialize_model_rejects_a_non_actor_critic_loss(monkeypatch):
    monkeypatch.setattr(
        "titaninfra.rl.services.actor_critic.engine._apply_value_head_fsdp",
        lambda module, *, parallelism_context, precision, parallelism: None,
    )
    engine = _MixinEngine(loss_fn=ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=1)))
    with pytest.raises(ValueError, match="ActorCriticChunkedLossWrapper"):
        engine._initialize_model(hf_assets_path="unused")


def test_forward_values_reuses_training_preprocessing_under_no_grad():
    wrapper = _real_wrapper()
    engine = _MixinEngine(loss_fn=wrapper)
    # Attach without the FSDP seam (CPU fake).
    head = ValueHead(4)
    with torch.no_grad():
        head.proj.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        head.proj.bias.fill_(0.5)
    engine.model_parts[0].add_module("value_head", head)
    wrapper.set_value_head(head)

    microbatch_groups = [
        [torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])],
        [torch.tensor([[1.0, 1.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])],
    ]
    seen_before = engine.ntokens_seen
    values_groups = engine.forward_values(
        microbatch_groups=microbatch_groups,
        global_routing_token_counts=torch.tensor([4]),
    )
    # Same preprocessing entry point as training, same microbatch objects.
    assert engine.preprocessed_groups == [group for group in microbatch_groups]
    assert len(values_groups) == 2 and all(len(group) == 1 for group in values_groups)
    # hidden = embed(inputs) is identity-free here: _FakeModel applies a zero
    # Linear... compute the expectation through the SAME model forward.
    with torch.no_grad():
        for group, values_group in zip(microbatch_groups, values_groups, strict=True):
            hidden = engine.model_parts[0](group[0])
            torch.testing.assert_close(values_group[0], head(hidden))
    for values_group in values_groups:
        for values in values_group:
            assert not values.requires_grad, "the pre-pass must run under no_grad"
    # The pre-pass never disturbs the training counters (they are restored
    # after preprocessing so ntokens_seen counts training forwards only).
    assert engine.ntokens_seen == seen_before


def test_forward_values_rejects_empty_microbatch_groups():
    engine = _MixinEngine(loss_fn=_real_wrapper())
    with pytest.raises(ValueError, match="must not be empty"):
        engine.forward_values(
            microbatch_groups=[],
            global_routing_token_counts=torch.tensor([0]),
        )


def test_forward_values_moves_routing_counts_to_the_engine_device():
    """Mirror of the training path: forward_backward moves the routing counts
    onto the engine device before preprocessing (the MoE aux-loss and routing
    consumers read device tensors); the value pre-pass must do the same and
    must never touch the aux plugin (it is not a training forward)."""
    source = _engine_source_path().read_text(encoding="utf-8")
    tree = ast.parse(source, filename="engine.py")
    forward_values = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "forward_values"
    )
    moves = [
        node
        for node in ast.walk(forward_values)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "to"
        and any(
            isinstance(arg, ast.Attribute) and arg.attr == "device" for arg in node.args
        )
    ]
    assert moves, "forward_values must move global_routing_token_counts to self.device"

    class _AuxSpy:
        def __init__(self):
            self.calls = []

        def set_step_scale(self, **kwargs):
            self.calls.append(("set_step_scale", kwargs))

        def set_positions(self, positions):
            self.calls.append(("set_positions", positions))

    engine = _MixinEngine(loss_fn=_real_wrapper())
    head = ValueHead(4)
    engine.model_parts[0].add_module("value_head", head)
    engine.loss_fn.set_value_head(head)
    spy = _AuxSpy()
    engine._moe_aux_plugin = spy
    counts = torch.tensor([4])
    engine.forward_values(
        microbatch_groups=[[torch.zeros(2, 4)]],
        global_routing_token_counts=counts,
    )
    (recorded,) = engine.preprocessed_routing_counts
    assert recorded.device == engine.device
    assert torch.equal(recorded, counts)
    assert spy.calls == [], "the no-grad value pre-pass must not drive the MoE aux plugin"


def test_chunked_actor_critic_wrapper_rejects_a_frozen_decoder_with_a_trainable_head():
    """Frozen decoder outputs + trainable value head: the upstream chunked
    path early-returns without the decoder backward, so the value-gradient
    injection would never run and the critic would silently idle. Loud."""
    wrapper = _wrapper(num_chunks=2)
    wrapper.set_lm_head(nn.Linear(_D, _V, bias=False))
    wrapper.set_value_head(ValueHead(_D))  # trainable parameters
    hidden = torch.randn(_T, _D)  # requires_grad=False: frozen decoder output
    inputs = _loss_inputs()
    with pytest.raises(RuntimeError, match="frozen|critic"):
        wrapper(
            hidden,
            inputs["labels"],
            None,
            generator_logprobs=inputs["generator_logprobs"],
            temperature=inputs["temperature"],
            advantages=inputs["advantages"],
            loss_mask=inputs["loss_mask"],
            returns=inputs["returns"],
            old_values=inputs["old_values"],
        )
    # A grad-disabled (eval/no-grad) forward-only call stays legal.
    with torch.no_grad():
        loss, _metrics = wrapper(
            hidden,
            inputs["labels"],
            None,
            generator_logprobs=inputs["generator_logprobs"],
            temperature=inputs["temperature"],
            advantages=inputs["advantages"],
            loss_mask=inputs["loss_mask"],
            returns=inputs["returns"],
            old_values=inputs["old_values"],
        )
    assert not loss.requires_grad


def test_real_engine_class_composes_the_mixin_with_titaninfra_engine():
    from titaninfra.engine.train_step import TitanInfraTrainingEngine
    from titaninfra.rl.services.actor_critic.engine import ActorCriticTrainingEngine

    assert issubclass(ActorCriticTrainingEngine, ActorCriticEngineMixin)
    assert issubclass(ActorCriticTrainingEngine, TitanInfraTrainingEngine)


def test_engine_module_wires_the_real_fsdp_helpers():
    """Static pin for the real (GPU-only) attach path: the value head is
    sharded with the same dense-mesh resolution, mixed-precision dtypes and
    CPU-offload policy as the decoder, an explicit reshard_after_forward=False
    (the head runs twice per step), and FSDP gradient division disabled."""
    tree = ast.parse(_engine_source_path().read_text(encoding="utf-8"), filename="engine.py")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "fully_shard" in names
    assert "resolve_fsdp_mesh" in names
    assert "MixedPrecisionPolicy" in names
    assert "disable_fsdp_gradient_division" in names
    assert "CPUOffloadPolicy" in names
    string_constants = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "reshard_after_forward" in string_constants
    assert "fsdp_enable_cpu_offloading" in names


# ---------------------------------------------------------------------------
# Real single-rank DCP: value-head NEW mapping, resume and old-checkpoint fail
# ---------------------------------------------------------------------------


class _FakeOptimizers:
    def __init__(self):
        self._state = torch.tensor([1.0])

    def state_dict(self):
        return {"fake_param": self._state}

    def load_state_dict(self, state_dict):
        if "fake_param" in state_dict:
            self._state = state_dict["fake_param"]

    def init_cache_state_dict(self):
        pass


class _FakeLRSchedulers:
    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


class _TinyActorCriticModel(nn.Module):
    """A frozen 'base' projection, a trained LM projection and the value head."""

    def __init__(self, *, with_value_head: bool = True):
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.base.requires_grad_(False)
        self.lm = nn.Linear(2, 2)
        if with_value_head:
            self.value_head = ValueHead(2)


@contextlib.contextmanager
def _single_rank_process_group(tmp_path):
    import torch.distributed as dist

    if dist.is_initialized():
        yield
        return
    store = dist.FileStore(str(tmp_path / "dcp-store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _dcp_manager(folder, model, tmp_path, *, with_map: bool, initial_load_path=None):
    config = CheckpointManager.Config(
        folder=folder,
        interval=1,
        keep_latest_k=0,
        last_save_model_only=False,
        initial_load_path=initial_load_path,
        initial_load_model_only=True,
    )
    if with_map:
        config.model_param_checkpoint_type_map = CallableFunction.Config(
            fn=critic_checkpoint_type
        )
    return CheckpointManager(
        config=config,
        model_parts=[model],
        optimizers=_FakeOptimizers(),
        lr_schedulers=_FakeLRSchedulers(),
        ema=None,
        extra_states={},
        sd_adapter=None,
        base_folder=str(tmp_path),
    )


def test_dcp_value_head_roundtrip_and_old_critic_free_checkpoint_fails_loudly(tmp_path):
    with _single_rank_process_group(tmp_path):
        # The pre-Task-3 (critic-free) artifact: a base snapshot and a step
        # checkpoint saved without any value head and without the type map.
        old_base_model = _TinyActorCriticModel(with_value_head=False)
        manager = _dcp_manager("old-base", old_base_model, tmp_path, with_map=False)
        manager.save(curr_step=0, last_step=True)
        manager.close()
        old_base = str(tmp_path / "old-base" / "step-0")

        old_run_model = _TinyActorCriticModel(with_value_head=False)
        manager = _dcp_manager("old-run", old_run_model, tmp_path, with_map=False)
        with torch.no_grad():
            old_run_model.lm.weight.add_(1.0)
        manager.save(curr_step=1)
        manager.close()

        # Fresh gae start from the critic-free BASE: the LM weights load, the
        # value head keeps its zero init (NEW is never read from the base).
        fresh = _TinyActorCriticModel()
        manager = _dcp_manager(
            "gae-run", fresh, tmp_path, with_map=True, initial_load_path=old_base
        )
        assert manager.load()
        assert torch.equal(fresh.base.weight, old_base_model.base.weight)
        assert torch.equal(fresh.lm.weight, old_base_model.lm.weight)
        assert bool((fresh.value_head.proj.weight == 0).all())
        with torch.no_grad():
            fresh.lm.weight.add_(2.0)
            fresh.value_head.proj.weight.add_(0.5)
        manager.save(curr_step=1)
        manager.close()

        # The step checkpoint persists the value head next to the LM keys.
        from torch.distributed.checkpoint import FileSystemReader

        reader = FileSystemReader(str(tmp_path / "gae-run" / "step-1"))
        keys = set(reader.read_metadata().state_dict_metadata)
        assert any(key.endswith("value_head.proj.weight") for key in keys), keys

        # A resume restores the LM weights AND the value head.
        resumed = _TinyActorCriticModel()
        manager = _dcp_manager(
            "gae-run", resumed, tmp_path, with_map=True, initial_load_path=old_base
        )
        assert manager.load()
        assert torch.equal(resumed.lm.weight, fresh.lm.weight)
        assert torch.equal(resumed.value_head.proj.weight, fresh.value_head.proj.weight)
        manager.close()

        # An OLD critic-free step checkpoint carries no value-head keys:
        # resuming it into the gae arm must fail loudly, never silently
        # re-initializing the critic mid-run. (DCP's CheckpointException
        # derives from BaseException, so it is named explicitly.)
        from torch.distributed.checkpoint.api import CheckpointException

        stale = _TinyActorCriticModel()
        manager = _dcp_manager(
            "old-run", stale, tmp_path, with_map=True, initial_load_path=old_base
        )
        with pytest.raises(CheckpointException) as excinfo:
            manager.load()
        assert "value_head" in str(excinfo.value)
        manager.close()


# ---------------------------------------------------------------------------
# Actor-critic x R3 combined engine: the value pre-pass replays the same routes
# ---------------------------------------------------------------------------


class _CombinedFakeModel(nn.Module):
    """Decoder stand-in whose forward consumes the active replay state.

    ``consumed_layers`` scripts how many of the state's expected layers the
    "transformed routers" mark (None = every layer); ``note_native`` scripts
    the per-layer native-vs-replay comparison (identical ids: zero
    mismatches); ``raise_in_forward`` simulates a mid-forward failure.
    """

    def __init__(self, dim: int = 4):
        super().__init__()
        self.lm_head = _FakeLMHead(dim)
        self.embed = nn.Linear(dim, dim)
        self.consumed_layers: int | None = None
        self.note_native = False
        self.raise_in_forward: Exception | None = None

    def forward(self, inputs, **kwargs):
        if self.raise_in_forward is not None:
            raise self.raise_in_forward
        state = current_replay_state()
        if state is not None:
            expected = state.expected_layer_indices
            consumed = len(expected) if self.consumed_layers is None else self.consumed_layers
            for layer_index in expected[:consumed]:
                state.mark_consumed(layer_index)
                if self.note_native:
                    replay_ids = state.routes[:, layer_index, :]
                    state.note_native_route_rows(layer_index, replay_ids.clone(), replay_ids)
        return self.embed(inputs.float())


class _CombinedFakeBase:
    """The upstream surface both mixins delegate to (CPU, no torchtitan).

    Microbatch specs are ``{"inputs": tensor, "routes": tensor | None}``
    dicts; preprocessing injects the routes as the ``routed_experts`` model
    kwarg exactly like the real packed microbatches, and
    ``forward_backward`` drives the non-PP microbatch path per spec (so the
    train phase flows through the expert-replay mixin override).
    """

    def __init__(self, *args, model=None, pp=False, cp=False, tp=False, **kwargs):
        self.model_parts = [model if model is not None else _CombinedFakeModel()]
        self.parallelism_context = _FakeParallelismContext(pp=pp, cp=cp, tp=tp)
        self.model_config = SimpleNamespace(mtp_layers=None)
        self.device = torch.device("cpu")
        self.ntokens_seen = 0
        self._forward_backward_num_flops = 0
        self.train_model_kwargs: list[dict] = []
        super().__init__()

    def _preprocess_microbatch_groups(self, microbatch_groups, *, global_routing_token_counts):
        return [
            self._preprocess_microbatch_group(
                group, global_routing_token_counts=global_routing_token_counts
            )
            for group in microbatch_groups
        ]

    def _preprocess_microbatch_group(self, microbatch_group, *, global_routing_token_counts):
        spec = microbatch_group[0]
        self.ntokens_seen += 1
        self._forward_backward_num_flops += 1
        model_kwargs = {"positions": spec["inputs"]}
        if spec["routes"] is not None:
            model_kwargs["routed_experts"] = RoutedExpertsReplayInput(spec["routes"])
        return (spec["inputs"], spec["inputs"], model_kwargs, {})

    def _non_pp_forward_backward_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs):
        self.train_model_kwargs.append(dict(model_kwargs))
        with self.parallelism_context.activate_spmd():
            hidden = self.model_parts[0](inputs, **model_kwargs)
        return hidden.sum()

    def forward_backward(self, *, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        losses = []
        for group in microbatch_groups:
            for spec in group:
                model_kwargs = {}
                if spec["routes"] is not None:
                    model_kwargs["routed_experts"] = RoutedExpertsReplayInput(spec["routes"])
                losses.append(
                    self._non_pp_forward_backward_microbatch(
                        inputs=spec["inputs"],
                        labels=spec["inputs"],
                        model_kwargs=model_kwargs,
                        loss_kwargs={},
                    )
                )
        return SimpleNamespace(loss=sum(losses), num_flops=0, loss_metrics=[])


class _CombinedEngine(ActorCriticExpertReplayEngineMixin, _CombinedFakeBase):
    """The combined mixin under test composed with the fake parent."""

    def __init__(self, **kwargs):
        expected = kwargs.pop("expert_replay_expected_layers", (1, 2))
        super().__init__(expert_replay_expected_layers=expected, **kwargs)


def _combined_engine(**kwargs) -> _CombinedEngine:
    return _CombinedEngine(**kwargs)


def _replay_spec(num_tokens: int = 4, *, seed: int = 0, num_real: int | None = None) -> dict:
    generator = torch.Generator().manual_seed(seed)
    routes = torch.randint(0, 64, (num_tokens, 3, 2), generator=generator, dtype=torch.int16)
    if num_real is not None:
        routes[num_real:] = -1
    return {"inputs": torch.zeros(num_tokens, 4), "routes": routes}


def _attach_value_head(engine) -> ValueHead:
    head = ValueHead(4)
    engine.model_parts[0].add_module("value_head", head)
    return head


def test_combined_value_prepass_replays_the_same_routes_with_separated_metrics():
    """The pre-pass activates its own ReplayState over the identical packed
    routes; the drain reports the value phase under ``value_`` keys and the
    train phase exactly once — never double-counted, never masked."""
    engine = _combined_engine(expert_replay_expected_layers=(1, 2))
    engine.model_parts[0].note_native = True
    _attach_value_head(engine)
    spec = _replay_spec()
    groups = [[spec]]

    values = engine.forward_values(
        microbatch_groups=groups, global_routing_token_counts=torch.tensor([4])
    )
    assert len(values) == 1 and values[0][0].shape == (4,)
    assert not values[0][0].requires_grad
    assert current_replay_state() is None  # the pre-pass state is closed

    engine.forward_backward(
        microbatch_groups=groups,
        global_loss_token_counts=torch.tensor([4]),
        global_routing_token_counts=torch.tensor([4]),
    )
    drained = engine.drain_expert_replay_metrics()

    # Train phase: exactly one pass over the packed rows.
    assert drained["expert_replay/num_route_rows"] == 4
    assert drained["expert_replay/num_padding_rows"] == 0
    assert drained["expert_replay/num_consumed_layers"] == 2
    assert drained["expert_replay/num_native_route_rows"] == 4 * 2
    assert drained["expert_replay/route_mismatch_rate"] == 0.0
    # Value phase: the SAME packed bytes and layer closure, reported apart.
    assert drained["expert_replay/value_num_route_rows"] == 4
    assert drained["expert_replay/value_num_padding_rows"] == 0
    assert drained["expert_replay/value_num_consumed_layers"] == 2
    assert drained["expert_replay/value_num_native_route_rows"] == 4 * 2
    assert drained["expert_replay/value_route_mismatch_rate"] == 0.0
    assert (
        drained["expert_replay/value_routes_sha256"]
        == drained["expert_replay/routes_sha256"]
    )
    # The container never reaches the model as a kwarg in either phase.
    (train_kwargs,) = engine.train_model_kwargs
    assert "routed_experts" not in train_kwargs


def test_combined_value_prepass_without_routed_experts_fails_loud():
    engine = _combined_engine()
    _attach_value_head(engine)
    spec = {"inputs": torch.zeros(4, 4), "routes": None}
    with pytest.raises(RuntimeError, match="routed_experts"):
        engine.forward_values(
            microbatch_groups=[[spec]], global_routing_token_counts=torch.tensor([4])
        )
    assert current_replay_state() is None


def test_combined_value_prepass_wrong_container_type_fails_loud():
    engine = _combined_engine()
    _attach_value_head(engine)

    def bad_preprocess(microbatch_group, *, global_routing_token_counts):
        return (microbatch_group[0]["inputs"], microbatch_group[0]["inputs"], {"routed_experts": object()}, {})

    engine._preprocess_microbatch_group = bad_preprocess
    with pytest.raises(TypeError, match="RoutedExpertsReplayInput"):
        engine.forward_values(
            microbatch_groups=[[_replay_spec()]],
            global_routing_token_counts=torch.tensor([4]),
        )
    assert current_replay_state() is None


def test_combined_value_prepass_unconsumed_layer_fails_loud_and_resets():
    engine = _combined_engine()
    _attach_value_head(engine)
    engine.model_parts[0].consumed_layers = 1  # of the 2 expected
    with pytest.raises(RuntimeError, match="did not consume"):
        engine.forward_values(
            microbatch_groups=[[_replay_spec()]],
            global_routing_token_counts=torch.tensor([4]),
        )
    assert current_replay_state() is None


def test_combined_value_prepass_exception_propagates_and_resets_state():
    boom = RuntimeError("value forward boom")
    engine = _combined_engine()
    _attach_value_head(engine)
    engine.model_parts[0].raise_in_forward = boom
    with pytest.raises(RuntimeError) as excinfo:
        engine.forward_values(
            microbatch_groups=[[_replay_spec()]],
            global_routing_token_counts=torch.tensor([4]),
        )
    assert excinfo.value is boom
    assert current_replay_state() is None


def test_combined_train_closure_is_independent_of_the_value_prepass():
    """The pre-pass consuming every layer can never mask a training forward
    that does not: the two phases close over separate ReplayState instances."""
    engine = _combined_engine()
    _attach_value_head(engine)
    spec = _replay_spec()
    engine.forward_values(
        microbatch_groups=[[spec]], global_routing_token_counts=torch.tensor([4])
    )
    engine.model_parts[0].consumed_layers = 1  # training forward falls short
    with pytest.raises(RuntimeError, match="did not consume"):
        engine.forward_backward(
            microbatch_groups=[[spec]],
            global_loss_token_counts=torch.tensor([4]),
            global_routing_token_counts=torch.tensor([4]),
        )
    assert current_replay_state() is None


def test_combined_failed_prepass_counters_do_not_leak_into_the_next_step():
    engine = _combined_engine()
    _attach_value_head(engine)
    spec = _replay_spec()
    engine.model_parts[0].raise_in_forward = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        engine.forward_values(
            microbatch_groups=[[spec]], global_routing_token_counts=torch.tensor([4])
        )
    engine.model_parts[0].raise_in_forward = None
    # The next step's pre-pass resets the value accumulator before noting.
    engine.forward_values(
        microbatch_groups=[[spec]], global_routing_token_counts=torch.tensor([4])
    )
    engine.forward_backward(
        microbatch_groups=[[spec]],
        global_loss_token_counts=torch.tensor([4]),
        global_routing_token_counts=torch.tensor([4]),
    )
    drained = engine.drain_expert_replay_metrics()
    assert drained["expert_replay/value_num_route_rows"] == 4  # not 8
    assert drained["expert_replay/num_route_rows"] == 4


def test_combined_drain_is_bounded_and_value_keys_vanish_without_a_prepass():
    engine = _combined_engine()
    _attach_value_head(engine)
    spec = _replay_spec()
    engine.forward_values(
        microbatch_groups=[[spec]], global_routing_token_counts=torch.tensor([4])
    )
    engine.forward_backward(
        microbatch_groups=[[spec]],
        global_loss_token_counts=torch.tensor([4]),
        global_routing_token_counts=torch.tensor([4]),
    )
    drained = engine.drain_expert_replay_metrics()
    assert any(key.startswith("expert_replay/value_") for key in drained)
    # One snapshot, then the accumulator is empty.
    assert engine.drain_expert_replay_metrics() == {}
    # A later train-only step reports no stale value keys.
    engine.forward_backward(
        microbatch_groups=[[spec]],
        global_loss_token_counts=torch.tensor([4]),
        global_routing_token_counts=torch.tensor([4]),
    )
    train_only = engine.drain_expert_replay_metrics()
    assert train_only["expert_replay/num_route_rows"] == 4
    assert not any(key.startswith("expert_replay/value_") for key in train_only)


def test_combined_mixin_rejects_pipeline_and_context_parallelism():
    with pytest.raises(ValueError, match="pp=1|pipeline"):
        _combined_engine(pp=True)
    with pytest.raises(ValueError, match="cp=1|context"):
        _combined_engine(cp=True)


def test_real_combined_engine_class_composes_both_mixins():
    from titaninfra.engine.train_step import TitanInfraTrainingEngine
    from titaninfra.rl.expert_replay.engine import ExpertReplayEngineMixin
    from titaninfra.rl.services.actor_critic.engine import (
        ActorCriticEngineMixin,
        ActorCriticExpertReplayEngineMixin,
        ActorCriticExpertReplayTrainingEngine,
    )

    assert issubclass(ActorCriticExpertReplayEngineMixin, ActorCriticEngineMixin)
    assert issubclass(ActorCriticExpertReplayEngineMixin, ExpertReplayEngineMixin)
    assert issubclass(
        ActorCriticExpertReplayTrainingEngine, ActorCriticExpertReplayEngineMixin
    )
    assert issubclass(ActorCriticExpertReplayTrainingEngine, TitanInfraTrainingEngine)


def test_three_turn_artifact_chain_flows_from_bridge_to_packing_to_engine():
    """Offline end-to-end (Task 5): a three-turn EXTEND rollout with per-turn
    captures bridges to ONE stitched combined sample, packs through the REAL
    combined batcher, and the combined engine replays the identical packed
    bytes in BOTH the value pre-pass and the training forward — proven by the
    matching SHA-256 digests and the separated per-phase counters."""
    import base64
    import hashlib
    import io

    import numpy as np

    from titaninfra.config import ExpertReplayConfig
    from titaninfra.rl.expert_replay import decode_routed_experts
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticExpertReplayBatcher,
    )
    from titaninfra.rl.training import rollout_to_actor_critic_training_sample
    from titaninfra.rl.types import (
        Completion,
        Rollout,
        RolloutStatus,
        RubricOutput,
        Turn,
    )

    layers, top_k, num_experts = 3, 2, 8
    replay_spec = ExpertReplayConfig(
        enabled=True, num_hidden_layers=layers, top_k=top_k, num_experts=num_experts
    )

    def artifact(rows: int, value: int):
        payload = np.full((rows, layers, top_k), value, dtype=np.uint8)
        buffer = io.BytesIO()
        np.save(buffer, payload)
        return decode_routed_experts(
            base64.b64encode(buffer.getvalue()).decode("ascii"),
            rows=rows,
            spec=replay_spec,
        )

    def completion(token_ids, logprobs, request_id, rows, value):
        return Completion(
            token_ids=token_ids,
            behavior_logprobs=logprobs,
            finish_reason="stop",
            policy_version=0,
            request_id=request_id,
            message={"role": "assistant", "content": "ok"},
            routed_experts=artifact(rows, value),
        )

    turns = (
        Turn(
            completion=completion((12, 13), (-0.2, -0.3), "r1", 3, 1),
            prompt_token_ids=(10, 11),
        ),
        Turn(
            completion=completion((16, 17), (-0.4, -0.5), "r2", 7, 2),
            prompt_token_ids=(10, 11, 12, 13, 14, 15),
            prompt_prefix_len=4,
            bridge_action="extend",
        ),
        Turn(
            completion=completion((20, 21), (-0.6, -0.7), "r3", 11, 3),
            prompt_token_ids=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
            prompt_prefix_len=8,
            bridge_action="extend",
        ),
    )
    rollout = Rollout(
        sample_id="s1",
        policy_version=0,
        status=RolloutStatus.COMPLETED,
        turns=turns,
        reward=RubricOutput(reward=1.0),
    )
    sample = rollout_to_actor_critic_training_sample(rollout)
    # 12 continuous tokens -> 11 stitched rows: 3 from turn 0, 4 from turn 1
    # (delta 2 + completion 2), 4 from turn 2.
    assert sample.routed_experts.shape == (11, layers, top_k)
    expected = np.concatenate(
        [
            np.full((3, layers, top_k), 1, dtype=np.uint8),
            np.full((4, layers, top_k), 2, dtype=np.uint8),
            np.full((4, layers, top_k), 3, dtype=np.uint8),
        ]
    )
    np.testing.assert_array_equal(sample.routed_experts, expected)

    batcher = ActorCriticExpertReplayBatcher.Config(
        rdma_min_tensor_bytes=None,
        expert_replay=replay_spec,
    ).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )
    microbatch = batcher._pack_training_samples([sample])
    container = microbatch.model_kwargs["routed_experts"]
    assert container.tensor.shape == (16, layers, top_k)
    np.testing.assert_array_equal(
        container.tensor[:11].numpy(), expected.astype(np.int16)
    )
    assert (container.tensor[11:] == -1).all()

    engine = _combined_engine(expert_replay_expected_layers=(1, 2))
    _attach_value_head(engine)
    spec = {"inputs": torch.zeros(16, 4), "routes": container.tensor}
    groups = [[spec]]
    engine.forward_values(
        microbatch_groups=groups, global_routing_token_counts=torch.tensor([16])
    )
    engine.forward_backward(
        microbatch_groups=groups,
        global_loss_token_counts=torch.tensor([16]),
        global_routing_token_counts=torch.tensor([16]),
    )
    drained = engine.drain_expert_replay_metrics()

    packed_digest = hashlib.sha256(
        container.tensor.contiguous().numpy().tobytes()
    ).hexdigest()
    # Both phases replayed the identical real packed bytes, each exactly once.
    assert drained["expert_replay/routes_sha256"] == packed_digest
    assert drained["expert_replay/value_routes_sha256"] == packed_digest
    assert drained["expert_replay/num_route_rows"] == 16
    assert drained["expert_replay/value_num_route_rows"] == 16
    assert drained["expert_replay/num_padding_rows"] == 5
    assert drained["expert_replay/value_num_padding_rows"] == 5
    assert drained["expert_replay/num_consumed_layers"] == 2
    assert drained["expert_replay/value_num_consumed_layers"] == 2
