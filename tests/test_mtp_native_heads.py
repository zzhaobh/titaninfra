"""Native built-in MTP gradients across two unequal accumulation groups.

The stage integration suite exercises one-depth DCP resume and checks logits.
Here an independent copy of the real decoder differentiates an explicit sum
over the original rows. No engine target, count or loss helper enters that sum.
"""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.loss import IGNORE_INDEX

from tests import test_mtp_training_stages as stages
from tests.conftest import make_test_model_config
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from titaninfra.config import MTPConfig
from titaninfra.engine._pretrain_helpers import bind_builtin_mtp
from titaninfra.engine.pretrain import _with_prediction_layers
from titaninfra.rl.algorithms.mtp import bind_grpo_mtp

_V3 = "deepseek_v3/debugmodel"
_V4 = "deepseek_v4/debugmodel"
_DENSE = "qwen3_5/debugmodel"
_MOE = "qwen3_5/debugmodel_moe"

# Two packed documents per group, followed by padding. The second group
# excludes the first label of each document, so it has no depth-two targets.
_MAIN = ([0, 1, 2, 4, 5, 6], [1, 2, 5, 6])
_FUTURE = (([0, 1, 4, 5], [0, 4]), ([1, 5], []))
_COUNTS = (10, 6, 2)


@pytest.mark.parametrize("stage", stages._STAGES)
@pytest.mark.parametrize("name", [_V4, _V3, _DENSE, _MOE])
def test_inactive_model_rejected_before_binding(name, stage, mtp_mesh):
    """Legacy V4 state slots are not executable prediction layers."""
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        base = stages._spec(name)
        assert not base.mtp_layers
        model = base.build()
        model.init_states(buffer_device=torch.device("cpu"))
        engine = stages._engine(model, stage, mtp_mesh)
        if name == _V4:
            assert any(key.startswith("mtp.") for key in model.state_dict())
        original = engine.loss_fn
        validator = SimpleNamespace(loss_fn=original)
        with pytest.raises(ValueError, match="MTP"):
            if stage == "grpo":
                bind_grpo_mtp(engine, mtp_scale=stages._SCALE, collect_metrics=True)
            else:
                trainer = SimpleNamespace(engine=engine, validator=validator)
                bind_builtin_mtp(trainer, mtp_scale=stages._SCALE)
        assert engine.builtin_mtp is None
        assert engine.loss_fn is validator.loss_fn is original
        assert engine.num_completed_steps == 0
        assert all(p.grad is None for p in model.parameters())


def _groups(stage, reference):
    """Use the stage fixtures as packed, changing only token supervision."""
    groups = []
    for index, rows in enumerate(_MAIN):
        weights = torch.tensor([0.25, 0.75, 1.5, 0.0, 1.75, 0.5, 0.375, 0.0])
        if stage == "grpo":
            batch = stages._batch("grpo")
            # The two extra actions carry zero advantage. They still count
            # for policy normalization and may anchor a prediction.
            batch.loss_mask[rows] = True
            batch.loss_token_counts.fill_(len(rows))
            batch.loss_weight = weights * batch.loss_mask
            policy = stages._policy(reference, batch)
            batch.generator_logprobs = policy.float().log_softmax(-1).gather(1, batch.labels[:, None]).flatten()
            active = batch.loss_mask
        else:
            batch = stages._batch("pretrain" if index == 0 else "sft")
            active = batch.labels.ne(IGNORE_INDEX)
            if stage == "sft":
                batch.model_kwargs["loss_kwargs"]["loss_weights"] = weights * active
        assert active.nonzero().flatten().tolist() == rows
        assert batch.loss_token_counts.item() == len(rows)
        assert batch.routing_token_counts.item() == 7
        groups.append(batch)
    return groups


def _reference_backward(model, engine, stage, groups):
    """Use native model inputs, but index targets directly in each unrolled document."""
    depths = len(model.mtp_layers)
    routing = torch.tensor([14, 10, 6][: depths + 1])
    main_sum = joint_sum = 0.0
    for index, batch in enumerate(groups):
        data = deepcopy(batch.as_input_dict())
        tokens, _, kwargs, _ = model.preprocess_inputs(
            data,
            parallelism_context=engine.parallelism_context,
            parallelism=engine.config.parallelism,
            global_routing_token_counts=routing,
        )
        logits, *future = model(tokens, **kwargs)
        assert len(future) == depths
        rows = _MAIN[index]
        labels = batch.labels
        if stage == "grpo":
            weights = batch.loss_weight
            logp = logits.float().log_softmax(-1)[rows, labels[rows]]
            ratio = (logp - batch.generator_logprobs[rows]).exp()
            advantage = batch.advantages[rows] * weights[rows]
            main = -torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2)).sum()
        else:
            weights = batch.model_kwargs["loss_kwargs"].get("loss_weights", torch.ones_like(labels).float())
            ce = F.cross_entropy(logits[rows].float(), labels[rows], reduction="none")
            main = (ce * weights[rows]).sum()
        joint = main / _COUNTS[0]
        main_sum += float(joint.detach())
        for depth, prediction in enumerate(future, 1):
            anchors = _FUTURE[index][depth - 1]
            if anchors:
                targets = [i + depth for i in anchors]
                ce = F.cross_entropy(prediction[anchors].float(), labels[targets], reduction="none")
                term = (ce * weights[targets]).sum() / _COUNTS[depth]
                joint = joint + term * (stages._SCALE / depths)
        joint_sum += float(joint.detach())
        joint.backward()
    return main_sum, joint_sum


def _check_update(engine, reference, name):
    model = engine.model_parts[0]
    native = dict(model.named_parameters())
    expected = dict(reference.named_parameters())
    assert native.keys() == expected.keys()
    for key, param in native.items():
        grad = expected[key].grad
        assert (param.grad is None) == (grad is None), key
        if grad is not None:
            torch.testing.assert_close(param.grad, grad, msg=lambda msg, key=key: f"{key}: {msg}")

    # A nonzero moment is required in the real optimizer, including for
    # both V4 depths, the shared embedding and the MoE predictor experts.
    probes = {model.tok_embeddings.weight, model.lm_head.weight}
    probes.update(block.mtp_norm.weight for block in model.mtp_layers)
    if name == _MOE:
        probes.add(model.mtp_layers[0].feed_forward.routed_experts.w13.weight)
    before = {p: p.detach().clone() for p in probes}
    optimizer = engine.optim.optimizers.optimizers[0]
    engine.optim_step()
    assert engine.num_completed_steps == 1
    for key, param in native.items():
        if param not in probes:
            continue
        grad = expected[key].grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0, key
        assert not torch.equal(before[param], param), key
        (group,) = [group for group in optimizer.param_groups for p in group["params"] if p is param]
        state = optimizer.state[param]
        assert int(state["step"]) == 1
        beta1, beta2 = group["betas"]
        torch.testing.assert_close(state["exp_avg"], grad * (1 - beta1))
        torch.testing.assert_close(state["exp_avg_sq"], grad.square() * (1 - beta2))


@pytest.mark.parametrize("stage", stages._STAGES)
@pytest.mark.parametrize("name,tied", [(_V3, False), (_V4, False), (_DENSE, False), (_DENSE, True), (_MOE, False)])
def test_accumulated_joint_gradient_and_adam_state(name, tied, stage, mtp_mesh, cpu_flex_reference):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(31)
        base = stages._spec(name)
        if name == _V4:
            base = replace(base, num_nextn_predict_layers=2)
        if name == _DENSE:
            base = replace(base, hf_tie_word_embeddings=tied)
        spec = _with_prediction_layers(base, make_test_model_config(name=name), MTPConfig(mtp_scale=stages._SCALE))
        engine = stages._builtin(spec, stage, mtp_mesh)
        model = engine.model_parts[0]
        assert len(model.mtp_layers) == (2 if name == _V4 else 1)
        if name == _DENSE:
            assert (model.tok_embeddings.weight is model.lm_head.weight) is tied
        reference = spec.build()
        reference.init_states(buffer_device=torch.device("cpu"))
        reference.load_state_dict(model.state_dict(), strict=True)

        groups = _groups(stage, reference)
        snapshots = deepcopy([(b.as_input_dict(), b.loss_token_counts, b.routing_token_counts) for b in groups])
        main, joint = _reference_backward(reference, engine, stage, groups)
        result = engine.forward_backward(
            microbatch_groups=[[b] for b in groups],
            global_loss_token_counts=sum(b.loss_token_counts for b in groups),
            global_routing_token_counts=sum(b.routing_token_counts for b in groups),
        )
        _assert_equal_state(
            [(b.as_input_dict(), b.loss_token_counts, b.routing_token_counts) for b in groups], snapshots
        )
        assert result.loss.item() == pytest.approx(main, abs=1e-6)
        assert engine.loss.item() == pytest.approx(joint, abs=1e-6)
        if stage == "grpo":
            for depth in range(1, len(model.mtp_layers) + 1):
                assert engine.builtin_mtp_metrics[f"mtp/depth-{depth}/count"] == _COUNTS[depth]
        _check_update(engine, reference, name)
