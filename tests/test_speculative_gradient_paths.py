"""A detached decoder and a joint prediction head require different gradient paths."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests import test_mtp_training_stages as stages
from tests.conftest import make_test_model_config
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.rl.test_mtp_draft_replicas import _policy, _row
from tests.test_mtp_matrix import _decoder
from tests.test_mtp_native_optimizer_step import _runtime
from titaninfra.config import DSparkConfig, MTPConfig
from titaninfra.engine.inkling2_mtp import SupervisedDraft
from titaninfra.engine.pretrain import _with_prediction_layers
from titaninfra.planning.ownership import resolve_parameter_ownership
from titaninfra.rl.services.inkling2_mtp import OnlineDraft
from titaninfra.speculative.draft import train_draft_step
from titaninfra.speculative.dspark import Inkling2DSparkDecoder

mini_backbone = stages.mini_backbone


def _grads(model):
    return {name: None if p.grad is None else p.grad.detach().clone() for name, p in model.named_parameters()}


def _nonzero(grad):
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_frozen_target_projection_keeps_the_exact_draft_input_derivative():
    """Check the private Markov correction at the input of the shared projection."""
    policy = _policy()
    ownership = resolve_parameter_ownership([policy], freeze_params=[r"^lm_head\.weight$"])
    ownership.apply([policy])
    projection = policy.lm_head.weight
    assert not projection.requires_grad
    before = projection.detach().clone()
    head = _decoder().markov_head
    hidden = torch.randn(2, 3, 64, generator=torch.Generator().manual_seed(613), requires_grad=True)
    anchors = torch.tensor([3, 8])
    actions = torch.tensor([[4, 5, 6], [9, 10, 11]])
    features = policy.embed_norm(policy.tok_embeddings(anchors))
    taps = torch.stack([features * factor for factor in (0.5, 1.0, 1.5, 2.0)], dim=1)
    assert taps.requires_grad
    corrections = []

    def observe(_module, _args, correction):
        correction.retain_grad()
        corrections.append(correction)

    with head.hidden_out.register_forward_hook(observe):
        logits = head(hidden, taps, anchors, actions, projection)
    (correction,) = corrections
    F.cross_entropy(logits.flatten(0, 1), actions.flatten(), reduction="sum").backward()
    # Independently differentiate the capped logits and the shared linear map.
    scores = logits.detach()
    slope = scores.softmax(-1) - F.one_hot(actions, num_classes=scores.size(-1))
    slope *= 1 - (scores / head.final_logit_softcapping).square()
    expected = slope @ before
    _nonzero(expected)
    torch.testing.assert_close(correction.grad, expected)
    _nonzero(hidden.grad)
    _nonzero(head.hidden_out.weight.grad)
    assert all(p.grad is None for p in policy.parameters())
    assert torch.equal(before, projection)
    ownership.verify([policy])


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("accumulated", [False, True])
def test_private_backward_preserves_live_target_and_existing_gradients(tied, accumulated):
    """Pass *live* tensors into the real private step to exercise its own boundary.

    Tying the two tiny projections stresses storage aliasing independently
    of the published Mini checkpoint, which uses distinct projections.
    """
    policy = _policy()
    if tied:
        policy.lm_head.weight = policy.tok_embeddings.weight
    draft = _runtime()
    row = _row(list(range(1, 9)), seed=7)
    hidden = policy.embed_norm(policy.tok_embeddings(row.labels))
    taps = torch.stack([hidden * scale for scale in (0.5, 1.0, 1.5, 2.0)], dim=1)
    taps.retain_grad()
    target_loss = F.cross_entropy(policy.lm_head(taps[:, -1]), row.labels.roll(-1))
    if accumulated:
        target_loss.backward(retain_graph=True)
    previous = _grads(policy)
    prior_taps = taps.detach().clone()
    prior_grad = None if taps.grad is None else taps.grad.clone()
    saved = deepcopy(policy.state_dict())
    versions = [p._version for p in policy.parameters()]
    private = dict(draft.decoder.named_parameters())
    owned = [p for group in draft.optimizer.param_groups for p in group["params"]]
    assert len(owned) == len(private) and set(owned) == set(private.values())
    assert set(owned).isdisjoint(policy.parameters())
    observed = []

    def check_reads(_decoder, args, shared):
        assert not args[0].context_taps.requires_grad
        assert all(not weight.requires_grad for weight in shared.values())
        assert (shared["embed_weight"].data_ptr() == shared["lm_head_weight"].data_ptr()) is tied
        observed.append(args[0].anchor_ids.numel())

    def check_private(_optimizer, _args, _kwargs):
        for name in ("layers.0.self_attn.v_proj_ctx.weight", "markov_head.hidden_out.weight", "norm.weight"):
            _nonzero(private[name].grad)

    before = private["norm.weight"].detach().clone()
    with (
        draft.decoder.register_forward_pre_hook(check_reads, with_kwargs=True),
        draft.optimizer.register_step_pre_hook(check_private),
    ):
        metrics = train_draft_step(
            draft.decoder,
            draft.optimizer,
            [replace(row, taps=taps)],
            config=draft.config,
            embed_weight=policy.tok_embeddings.weight,
            embed_norm_weight=policy.embed_norm.weight,
            lm_head_weight=policy.lm_head.weight,
        )
    assert observed == [4] and metrics["mtp/updated"] == 1 and metrics["mtp/grad_norm"] > 0
    assert not torch.equal(before, private["norm.weight"])
    assert versions == [p._version for p in policy.parameters()]
    _assert_equal_state(policy.state_dict(), saved)
    _assert_equal_state(_grads(policy), previous)
    _assert_equal_state(taps.detach(), prior_taps)
    _assert_equal_state(taps.grad, prior_grad)
    # The original target graph must still accept backward after the private step.
    policy.zero_grad(set_to_none=True)
    taps.grad = None
    target_loss.backward()
    _nonzero(taps.grad)
    for param in policy.parameters():
        _nonzero(param.grad)


def _thin_decoder(*_args, **_kwargs):
    """Keep Mini's 2304-wide taps and every draft layer. Shrink the projections for CPU."""
    return Inkling2DSparkDecoder(
        dict(
            hidden_size=2304,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            intermediate_size=8,
            rms_norm_eps=1e-6,
            rope_theta=1e6,
            local_layer_ids=[0, 2],
            sliding_window_size=2,
            block_size=4,
            max_position_embeddings=16,
            markov_rank=4,
        ),
        dict(vocab_size=2, unpadded_vocab_size=2, rms_norm_eps=1e-6, final_logit_softcapping=30.0),
    )


def _mini_update(engine, stage, enabled):
    model = engine.model_parts[0]
    before = deepcopy(model.state_dict())
    batch = stages._batch(stage, mtp=enabled)
    if stage == "grpo":
        logits = stages._policy(model, batch)
        batch.generator_logprobs = logits.float().log_softmax(-1).gather(1, batch.labels[:, None]).flatten()
    rows = deepcopy((batch.input, batch.positions, batch.labels, batch.padding_mask, batch.loss_token_counts))
    if enabled:
        request = DSparkConfig(raw_model_path="/fixture", anchor_chunk_size=4)
        draft = OnlineDraft(request) if stage == "grpo" else SupervisedDraft(request, grain=True)
        with patch.object(Inkling2DSparkDecoder, "from_raw", side_effect=_thin_decoder):
            draft.initialize(torch.device("cpu"))
        owner = draft if stage == "grpo" else draft.draft
        private = owner.decoder.norm.weight
        initial = private.detach().clone()
        if stage == "grpo":
            group = SimpleNamespace(candidate_indices=(0, 1), rollouts=[SimpleNamespace(turns=(1,)) for _ in range(2)])
            with draft.capture(model, [group], 0) as captures:
                result = stages._backward(engine, batch)
            metrics = draft.update(model, [[batch]], captures, 0)
        else:
            engine.mini_draft = draft
            result = stages._backward(engine, batch)
            metrics = engine.mini_draft_metrics
        assert metrics["mtp/updated"] == 1 and metrics["mtp/grad_norm"] > 0
        assert not torch.equal(private, initial)
        with pytest.raises(RuntimeError, match="committed"):
            draft.receipt(0)
    else:
        result = stages._backward(engine, batch)
    _assert_equal_state(model.state_dict(), before)
    gradients = _grads(model)
    probes = ("tok_embeddings.weight", "embed_norm.weight", "layers.6.weight", "lm_head.weight")
    for name in probes:
        _nonzero(gradients[name])
    engine.optim_step()
    assert engine.num_completed_steps == 1
    if enabled:
        if stage == "grpo":
            draft.commit(engine.num_completed_steps)
        assert draft.receipt(1)["draft_version"] == 1
    deltas = {name: tensor.float() - before[name].float() for name, tensor in model.state_dict().items()}
    _nonzero(deltas["lm_head.weight"])
    _nonzero(deltas["tok_embeddings.weight"])
    return rows, result.loss, gradients, deltas, engine.optim.optimizers.state_dict(), torch.get_rng_state()


@pytest.mark.parametrize("stage", stages._STAGES)
def test_concurrent_decoder_preserves_exact_target_step_and_rng(stage, mini_backbone, mtp_mesh):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(186)
        control = stages._mini_engine(mini_backbone, stage, mtp_mesh)
        enabled = stages._mini_engine(mini_backbone, stage, mtp_mesh)
        # The stage fixture starts with a zero classifier, which hides upstream leaks.
        # Equal row sums cancel the large constant added by the fixture's loop blocks.
        with torch.no_grad():
            output = control.model_parts[0].lm_head.weight
            output[0].normal_(std=0.005)
            output[1].copy_(output[0].roll(1))
        enabled.model_parts[0].load_state_dict(control.model_parts[0].state_dict(), strict=True)
        rng = torch.get_rng_state()
        expected = _mini_update(control, stage, False)
        torch.set_rng_state(rng)
        actual = _mini_update(enabled, stage, True)
        _assert_equal_state(actual, expected)


def test_native_future_loss_reaches_trunk_and_tied_weight_once(mtp_mesh, cpu_flex_reference):
    """Differentiate each objective separately, then verify the actual joint engine gradient."""
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(31)
        name = "qwen3_5/debugmodel"
        base = replace(stages._spec(name), hf_tie_word_embeddings=True)
        spec = _with_prediction_layers(base, make_test_model_config(name=name), MTPConfig(mtp_scale=stages._SCALE))
        engine = stages._builtin(spec, "sft", mtp_mesh)
        model = engine.model_parts[0]
        shared = model.tok_embeddings.weight
        assert shared is model.lm_head.weight
        trunk = model.layers["0"].attention_norm.weight
        head = model.mtp_layers[0].mtp_norm.weight
        batch = stages._batch("sft")
        tokens, _, kwargs, _ = model.preprocess_inputs(
            deepcopy(batch.as_input_dict()),
            parallelism_context=engine.parallelism_context,
            parallelism=engine.config.parallelism,
            global_routing_token_counts=torch.tensor([7, 5]),
        )
        logits, future = model(tokens, **kwargs)
        # Two packed documents. Each contributes one eligible depth-one prediction.
        main = F.cross_entropy(logits.float(), batch.labels)
        auxiliary = stages._SCALE * F.cross_entropy(future[[1, 5]].float(), batch.labels[[2, 6]])
        primary = torch.autograd.grad(main, (trunk, shared), retain_graph=True)
        extra = torch.autograd.grad(auxiliary, (trunk, shared, head))
        for grad in (*primary, *extra):
            _nonzero(grad)
        stages._backward(engine, batch)
        for param, main_grad, future_grad in zip((trunk, shared), primary, extra[:2], strict=True):
            torch.testing.assert_close(param.grad, main_grad + future_grad)
            assert not torch.equal(param.grad, main_grad)
        torch.testing.assert_close(head.grad, extra[2])
        (leaf,) = engine.optim.optimizers.optimizers
        assert sum(p is shared for group in leaf.param_groups for p in group["params"]) == 1
        initial = shared.detach().clone()
        engine.optim_step()
        assert int(leaf.state[shared]["step"]) == 1 and not torch.equal(shared, initial)
