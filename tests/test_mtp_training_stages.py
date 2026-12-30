"""Single-rank engine integration for supervised and fixed-action GRPO updates.

Use the installed TorchTitan backward, optimizer, scheduler and DCP. The CPU
fixture supplies the runtime context, without launching a trainer process,
a generator, or a weight receiver. Mini uses the existing loop/tiny draft
fixtures. The built-in predictors and their decoder blocks are real.
"""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torchtitan.components.loss import IGNORE_INDEX, CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig

from tests import test_inkling2_supervised_mtp as mini
from tests.conftest import make_test_model_config
from tests.models.deepseek_v4.test_mtp_training import _tiny as tiny_v4
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from titaninfra.config import MTPConfig
from titaninfra.data.packer import PackedSample
from titaninfra.data.token_collators import _FlatTokenCollator, attach_mtp_target_mask, packed_sample_to_item
from titaninfra.engine._pretrain_helpers import bind_builtin_mtp
from titaninfra.engine.pretrain import _apply_attn_backend, _apply_moe_config, _with_prediction_layers
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.models import deepseek_v3, qwen3_5
from titaninfra.rl.algorithms.mtp import bind_grpo_mtp
from titaninfra.rl.services.inkling2_mtp import OnlineDraft
from titaninfra.rl.services.supervision import MessageGRPOLoss, MessageMicrobatch

mini_factory = mini.factory
mini_backbone = mini.mini_backbone
_LR = 0.0005
_SCALE = 0.3
_STAGES = ("pretrain", "sft", "grpo")


def _engine(model, stage, mesh, *, optim_config=None):
    """Only replace process-group startup, device selection and instrumentation."""
    engine = object.__new__(TrainingEngine)
    engine.device = torch.device("cpu")
    engine.num_completed_steps = engine.ntokens_seen = 0
    engine.model_parts = [model]
    engine.model_cls = type(model)
    engine.pp_has_last_stage = True
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=False,
        cp_enabled=False,
        tp_enabled=False,
        dp_enabled=False,
        ep_enabled=False,
        dp_replicate_enabled=False,
        cp=1,
        tp=1,
        ep=1,
        activate_spmd=lambda **kwargs: nullcontext(),
        spmd_dense_mesh=lambda: mesh,
        get_optional_mesh=lambda _: None,
    )
    engine.config = SimpleNamespace(
        training=SimpleNamespace(
            steps=3,
            num_tokens_per_microbatch_per_dp_rank=8,
            disable_accelerator_graphs=True,
            preprocess_microbatch_groups_lazily=False,
        ),
        parallelism=ParallelismConfig(fsdp_defer_gradient_reduction=False),
        optim=optim_config
        or Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=".*", lr=_LR, weight_decay=0.0, foreach=False, fused=False)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=0.2),
            max_norm=1e6,
        ),
        profiler=SimpleNamespace(maybe_cuda_graph_annotation_config=lambda: None),
        debug=SimpleNamespace(spmd_typechecking=False),
        dist_moe_runtime=None,
        sdc_replayer=None,
    )
    engine.garbage_collector = SimpleNamespace(run=lambda _: None)
    engine.max_num_documents = None
    engine.preprocess_inputs_kwargs = {}
    engine.flops_estimator = lambda _: 0
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._initialize_optim()
    engine._initialize_forward_backward()
    if stage == "grpo":
        engine.loss_fn = MessageGRPOLoss.Config(global_vocab_size=model.lm_head.weight.shape[0]).build()
    else:
        engine.loss_fn = CrossEntropyLoss.Config().build()
    return engine


def _spec(name):
    family, flavor = name.split("/")
    if family == "deepseek_v4":
        return tiny_v4(depth=1)
    if family == "deepseek_v3":
        spec = deepseek_v3.model_registry(flavor)
        layer = spec.layers[0]  # Dense MLA avoids a grouped GEMM in this CPU test.
    else:
        spec = _apply_moe_config(_apply_attn_backend(qwen3_5.model_registry(flavor), "flex"), None, None)
        layer = spec.layers[-1]  # The full-attention text block, with the real vision dependency.
    return replace(
        spec,
        layers=[layer],
        vocab_size=128,
        tok_embeddings=replace(spec.tok_embeddings, num_embeddings=128),
        lm_head=replace(spec.lm_head, out_features=128),
    )


def _builtin(spec, stage, mesh, *, optim_config=None):
    model = spec.build()
    model.init_states(buffer_device=torch.device("cpu"))
    engine = _engine(model, stage, mesh, optim_config=optim_config)
    if stage == "grpo":
        bind_grpo_mtp(engine, mtp_scale=_SCALE, collect_metrics=True)
    else:
        bind_builtin_mtp(SimpleNamespace(engine=engine), mtp_scale=_SCALE)
    return engine


def _batch(stage, *, mtp=True):
    # Two documents. The last input of the first document predicts the
    # masked boundary. The final row is padding. SFT also masks both prompts.
    tokens = [0, 1, 0, 0, 0, 1, 0, 0]
    labels = tokens.copy()
    labels[0] = labels[4] = IGNORE_INDEX
    if stage != "pretrain":
        labels[1] = labels[5] = IGNORE_INDEX
    sample = PackedSample(input_ids=tokens, labels=labels, positions=[0, 1, 2, 3, 0, 1, 2, 3])
    collate = _FlatTokenCollator(num_tokens_per_microbatch=8, max_context_length=8, pad_id=0)
    item = packed_sample_to_item(sample)
    assert item is not None
    batch = collate([item])
    if stage != "grpo":
        if mtp:
            attach_mtp_target_mask(batch, [(6, 3)])
        return batch
    # Completed actions [0, 0] and [1, 1] have opposite group advantages.
    return MessageMicrobatch(
        input=torch.tensor([0, 1, 0, 0, 0, 1, 1, 0]),
        labels=torch.tensor([1, 0, 0, 0, 1, 1, 1, 0]),
        positions=batch.positions,
        padding_mask=batch.padding_mask,
        loss_token_counts=torch.tensor(4),
        routing_token_counts=batch.routing_token_counts,
        generator_logprobs=torch.zeros(8),
        temperature=torch.ones(8),
        advantages=torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0]),
        loss_mask=batch.labels.ne(IGNORE_INDEX),
        loss_weight=None,
    )


@torch.no_grad()
def _policy(model, batch):
    metadata = model._get_attention_metadata(batch.positions, padding_mask=batch.padding_mask)
    return model(batch.input, positions=batch.positions, padding_mask=batch.padding_mask, attention_metadata=metadata)


def _disabled_policy(base, model, batch):
    # V4's dormant checkpoint slots must be left out of the weight handoff.
    disabled = base.build()
    disabled.init_states(buffer_device=torch.device("cpu"))
    trunk = {key: tensor for key, tensor in model.state_dict().items() if not key.startswith(("mtp.", "mtp_layers."))}
    missing, unexpected = disabled.load_state_dict(trunk, strict=False)
    assert not unexpected and all(key.startswith("mtp.") for key in missing)
    return _policy(disabled, batch)


def _backward(engine, batch):
    return engine.forward_backward(
        microbatch_groups=[[batch]],
        global_loss_token_counts=batch.loss_token_counts,
        global_routing_token_counts=batch.routing_token_counts,
    )


def _state(engine, draft=None):
    result = dict(
        model=engine.model_parts[0],
        optimizers=engine.optim.optimizers,
        lr_schedulers=engine.optim.lr_schedulers,
        engine=engine,
    )
    if draft is not None:
        result["inkling2_mtp"] = draft
    return result


def _compare_update(original, resumed):
    for name in original:
        _assert_equal_state(resumed[name].state_dict(), original[name].state_dict())


def _reference(stage, batch, predictions):
    # Derive all rows independently of the training eligibility and shift code.
    main, future = (tensor.detach().float().requires_grad_() for tensor in predictions)
    if stage == "grpo":
        active = [1, 2, 5, 6]
        logp = main.log_softmax(-1)[active, batch.labels[active]]
        ratio = (logp - batch.generator_logprobs[active]).exp()
        advantage = batch.advantages[active]
        objective = -torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2)).mean()
    else:
        objective = F.cross_entropy(main, batch.labels, ignore_index=IGNORE_INDEX)
    anchors = [0, 1, 4, 5] if stage == "pretrain" else [1, 5]
    targets = batch.labels[[i + 1 for i in anchors]]
    auxiliary = _SCALE * F.cross_entropy(future[anchors], targets)
    (objective + auxiliary).backward()
    return objective.detach(), auxiliary.detach(), main.grad, future.grad


@pytest.mark.parametrize("stage", _STAGES)
@pytest.mark.parametrize(
    "name",
    [
        "deepseek_v3/debugmodel",
        "deepseek_v4/debugmodel",
        "qwen3_5/debugmodel",
        "qwen3_5/debugmodel_moe",
    ],
)
def test_builtin_prediction_update_and_fixed_input_resume(name, stage, tmp_path, mtp_mesh, cpu_flex_reference):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(31)
        base = _spec(name)
        config = make_test_model_config(name=name)
        assert _with_prediction_layers(base, config, None) is base and not base.mtp_layers
        spec = _with_prediction_layers(base, config, MTPConfig(mtp_scale=_SCALE))
        engine = _builtin(spec, stage, mtp_mesh)
        model = engine.model_parts[0]
        batch = _batch(stage)
        control = _disabled_policy(base, model, batch)
        if stage == "grpo":
            batch.generator_logprobs = control.float().log_softmax(-1).gather(1, batch.labels[:, None]).flatten()
        original = deepcopy(batch.as_input_dict())
        outputs = []

        def observe(_model, _args, predictions):
            for tensor in predictions:
                tensor.retain_grad()
                outputs.append(tensor)

        handle = model.register_forward_hook(observe)
        try:
            result = _backward(engine, batch)
        finally:
            handle.remove()
        main, aux, main_grad, aux_grad = _reference(stage, batch, outputs)
        _assert_equal_state(batch.as_input_dict(), original)
        torch.testing.assert_close(outputs[0], control)
        torch.testing.assert_close(result.loss, main)
        torch.testing.assert_close(engine.loss, main + aux)
        torch.testing.assert_close(outputs[0].grad, main_grad)
        torch.testing.assert_close(outputs[1].grad, aux_grad)
        if stage == "grpo":
            assert engine.builtin_mtp_metrics["mtp/depth-1/count"] == 2
            assert engine.builtin_mtp_metrics["mtp/loss"] == pytest.approx(float(aux))
        head = model.mtp_layers[0].mtp_norm.weight
        before = head.detach().clone()
        grad = head.grad.detach().clone()
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert model.lm_head.weight.grad.abs().sum() > 0
        lr = float(engine.optim.optimizers.optimizers[0].param_groups[0]["lr"])
        engine.optim_step()
        assert not torch.equal(head, before)
        torch.testing.assert_close(head, before - lr * grad / (grad.abs() + 1e-8))
        live = _state(engine)
        dcp.save(live, checkpoint_id=tmp_path / "commit", no_dist=True)
        resumed = _builtin(spec, stage, mtp_mesh)
        recovered = _state(resumed)
        dcp.load(recovered, checkpoint_id=tmp_path / "commit", no_dist=True)
        _compare_update(live, recovered)
        expected = _backward(engine, batch)
        engine.optim_step()
        actual = _backward(resumed, batch)
        resumed.optim_step()
        torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
        assert resumed.num_completed_steps == 2
        _compare_update(live, recovered)


def _mini_engine(backbone, stage, mesh):
    # Keep Mini's native 24-layer loop, tap placement and recomputation. The
    # fixture uses scalar per-layer test operations and has no attention kernel.
    model = deepcopy(backbone)
    model._get_attention_metadata = lambda *args, **kwargs: {}
    model.tok_embeddings = torch.nn.Embedding(2, 2304, dtype=torch.bfloat16)
    model.embed_norm = torch.nn.LayerNorm(2304, dtype=torch.bfloat16)
    model.lm_head = torch.nn.Linear(2304, 2, bias=False, dtype=torch.bfloat16)
    torch.nn.init.zeros_(model.lm_head.weight)
    model._skip_lm_head = False
    return _engine(model, stage, mesh)


def _step_mini(engine, stage, draft, batch, *, control=None):
    model = engine.model_parts[0]
    version = engine.num_completed_steps
    online = stage == "grpo"
    target_before = model.lm_head.weight.detach().clone()
    owner = draft if online else draft.draft
    decoder = owner.decoder
    draft_before = decoder.score.detach().clone()
    # OnlineDraft clears gradients before returning. Observe the actual
    # accumulated gradient at the AdamW step in both training paths.
    draft_gradients = []

    def observe_gradient(_optimizer, _args, _kwargs):
        draft_gradients.append(decoder.score.grad.detach().clone())

    with owner.optimizer.register_step_pre_hook(observe_gradient):
        if online:
            admitted = SimpleNamespace(
                candidate_indices=(0, 1), rollouts=[SimpleNamespace(turns=(1,)) for _ in range(2)]
            )
            with draft.capture(model, [admitted], version) as taps:
                result = _backward(engine, batch)
            metrics = draft.update(model, [[batch]], taps, version)
        else:
            engine.mini_draft = draft
            result = _backward(engine, batch)
            metrics = engine.mini_draft_metrics
    assert metrics["mtp/updated"] == 1 and metrics["mtp/grad_norm"] > 0
    counts = [metrics[f"mtp/depth-{i}/count"] for i in range(1, 4)]
    assert counts == ([4, 2, 0] if stage == "pretrain" else [2, 0, 0])
    # The fixture emits [score, 0]. All future labels are zero for ordinary
    # training. The two fixed-action documents each contribute one RL label.
    score = draft_before.requires_grad_()
    nll_zero, nll_one = -torch.cat((score, score * 0)).log_softmax(0)
    expected = {"pretrain": 2 * nll_zero, "sft": nll_zero, "grpo": (nll_zero + nll_one) / 2}[stage]
    expected = expected * (_SCALE / 3)
    expected.backward()
    assert metrics["mtp/loss"] == pytest.approx(expected.item())
    assert len(draft_gradients) == 1
    torch.testing.assert_close(draft_gradients[0], score.grad)
    assert not torch.equal(draft_before, decoder.score)
    if control is not None:
        gradients = {k: v.grad for k, v in model.named_parameters() if v.grad is not None}
        _assert_equal_state(gradients, control)
    with pytest.raises(RuntimeError, match="committed"):
        draft.state_dict()
    engine.optim_step()
    if online:
        draft.commit(engine.num_completed_steps)
    assert draft.receipt(version + 1)["draft_version"] == version + 1
    assert not torch.equal(model.lm_head.weight, target_before)
    return result.loss, metrics["mtp/loss"]


@pytest.mark.parametrize("stage", _STAGES)
def test_detached_mini_engine_restarts_target_and_draft_together(
    stage, mini_backbone, mini_factory, tmp_path, mtp_mesh
):
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(32)
        engine = _mini_engine(mini_backbone, stage, mtp_mesh)
        batch = _batch(stage)
        if stage == "grpo":
            batch.generator_logprobs.fill_(-0.6931471805599453)
        _backward(engine, _batch(stage, mtp=False) if stage != "grpo" else batch)
        control = {k: p.grad.clone() for k, p in engine.model_parts[0].named_parameters() if p.grad is not None}
        assert control and control["lm_head.weight"].abs().sum() > 0

        def new_draft():
            supervised = mini_factory()
            if stage != "grpo":
                return supervised
            online = OnlineDraft(supervised.draft.config)
            online.initialize(mini.CPU)
            return online

        draft = new_draft()
        _step_mini(engine, stage, draft, batch, control=control)
        live = _state(engine, draft)
        dcp.save(live, checkpoint_id=tmp_path / "commit", no_dist=True)
        resumed = _mini_engine(mini_backbone, stage, mtp_mesh)
        restored = new_draft()
        recovered = _state(resumed, restored)
        dcp.load(recovered, checkpoint_id=tmp_path / "commit", no_dist=True)
        _compare_update(live, recovered)
        expected = _step_mini(engine, stage, draft, batch)
        actual = _step_mini(resumed, stage, restored, batch)
        _assert_equal_state(actual, expected)
        _compare_update(live, recovered)
