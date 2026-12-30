"""End-to-end loss, count and reporting contracts for built-in MTP heads."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.training_engine import ForwardBackwardResult
from torchtitan.training_engine import TrainingEngine as TorchTitanTrainingEngine

from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.data.token_collators import attach_mtp_target_mask
from titaninfra.engine._pretrain_helpers import bind_builtin_mtp, bind_mini_mtp_metrics
from titaninfra.engine.mtp_objective import supervised_mtp_metrics
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.monitoring.mtp_builtin import BuiltinMTPMetrics, bind_builtin_mtp_metrics
from titaninfra.monitoring.mtp_loss import draft_loss_scalar
from titaninfra.speculative.targets import build_draft_targets, depth_targets


def _batch(labels: list[int], weights: list[float] | None = None) -> TokenizedTrainingMicrobatch:
    target = torch.tensor(labels)
    return TokenizedTrainingMicrobatch(
        input=torch.zeros_like(target),
        labels=target,
        positions=torch.arange(len(labels)),
        padding_mask=torch.zeros_like(target, dtype=torch.bool),
        loss_token_counts=target.ne(-100).sum(),
        routing_token_counts=torch.tensor([len(labels)]),
        model_kwargs={} if weights is None else {"loss_kwargs": {"loss_weights": torch.tensor(weights)}},
    )


def _trainer(loss, *, depths=2):
    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(depths))
    engine = object.__new__(TrainingEngine)
    engine.device = torch.device("cpu")
    engine.num_completed_steps = 0
    engine.loss_fn = loss
    engine.model_parts = [model]
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=False,
        cp_enabled=False,
        tp_enabled=False,
        dp_enabled=False,
        get_optional_mesh=lambda _: None,
    )
    return SimpleNamespace(
        engine=engine, metrics_processor=SimpleNamespace(loggers=[]), validator=SimpleNamespace(loss_fn=None)
    )


def _ce():
    return CrossEntropyLoss(CrossEntropyLoss.Config())


@pytest.mark.parametrize("monitor", [False, True])
def test_grain_objective_binds_the_verified_heads_and_validator(monitor):
    from titaninfra.config import MTPConfig
    from titaninfra.engine.pretrain import _bind_offline_mtp, _wire_grain_loss

    trainer = _trainer(_ce())
    decoder = trainer.engine.model_parts[0]
    decoder.mtp_layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))
    train = SimpleNamespace(
        mtp=MTPConfig(mtp_scale=0.25), optimizer=SimpleNamespace(layer_lr_overrides=None), freeze_params=()
    )
    _wire_grain_loss(trainer, train_weighted=True, eval_weighted=True)
    main = trainer.engine.loss_fn
    decoder.mtp_layers[1].requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable MTP parameters"):
        _bind_offline_mtp(trainer, train, monitor=monitor)
    assert trainer.engine.loss_fn is main
    decoder.mtp_layers[1].requires_grad_(True)
    assert _bind_offline_mtp(trainer, train, monitor=monitor) is monitor
    objective = trainer.engine.builtin_mtp
    assert trainer.validator.loss_fn is trainer.engine.loss_fn is objective
    assert objective.main_loss is main and objective.depths == 2 and objective.mtp_scale == 0.25
    assert objective.monitor_builtin_mtp is monitor
    assert sum(isinstance(x, BuiltinMTPMetrics) for x in trainer.metrics_processor.loggers) == int(monitor)


def test_shift_respects_every_boundary_and_positive_weight_in_the_prefix():
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, -100, 8, 9, 10, 11])
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    padding = torch.zeros_like(labels, dtype=torch.bool)
    padding[9] = True
    weights = torch.arange(1, len(labels) + 1).float()
    weights[4] = 0
    result = depth_targets(labels, positions, padding, depths=13, eligible=torch.ones_like(padding), weights=weights)
    assert result.weights[:, 0].tolist() == [2, 3, 0, 0, 0, 7, 0, 0, 0, 0, 12, 0]
    assert result.weights[:, 1].nonzero().flatten().tolist() == [0]
    assert result.weights[0, 1] == 3
    assert not result.weights[:, 2:].any()
    assert result.routing[3, 2] and result.routing[6, 1]
    assert not result.routing[1, 2] and not result.routing[8, 1]
    assert not result.routing[:, -1].any()


@pytest.mark.parametrize("first_tail", [0, 4])
def test_builtin_and_detached_targets_match_independently_shifted_rows(first_tail):
    # The final label in the first row either starts a new document or
    # belongs to the original one. Its input positions are identical.
    labels = [0, 1, 2, 0, 1, -100, 2, 0, 2, 1, 0, -100, -100]
    weights = [0.5, 2.0, 0.25, 1.0, 1.0, 1.0, 0.25, 3.0, 4.0, 0.0, 0.5, 0.0, 0.0]
    rows = [(0, 4, first_tail), (4, 8, 0), (8, 11, 3)]
    wave = _batch(labels, weights)
    wave.positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 0, 0])
    wave.padding_mask[11:] = True
    attach_mtp_target_mask(wave, [(stop - 1, tail) for _, stop, tail in rows])
    data = wave.as_input_dict()
    mask = data["loss_kwargs"]["mtp_target_mask"]
    depths = 4
    docs = torch.full_like(wave.labels, -1)
    expected_mask = torch.zeros_like(mask)
    expected_weight = torch.zeros(len(labels), depths)
    routing = torch.zeros_like(expected_weight, dtype=torch.bool)
    tokens = torch.zeros_like(expected_weight, dtype=torch.long)
    for doc, (start, stop, tail) in enumerate(rows):
        docs[start:stop] = doc
        expected_mask[start : stop - 1] = True
        expected_mask[stop - 1] = tail == stop - start
        for i in range(start, stop):
            for j in range(i + 1, min(stop, i + depths + 1)):
                col = j - i - 1
                routing[i, col] = True
                # A masked middle label, zero weight or cross-document
                # row tail breaks the entire chain, including later labels.
                if all(expected_mask[k] and labels[k] >= 0 and weights[k] > 0 for k in range(i, j + 1)):
                    expected_weight[i, col] = weights[j]
                    tokens[i, col] = labels[j]

    trainer = _trainer(_ce(), depths=depths)
    bind_builtin_mtp(trainer, mtp_scale=0.4)
    builtin = trainer.engine.builtin_mtp.targets(wave.labels, data, data["loss_kwargs"])
    active = mask & wave.labels.ge(0) & data["loss_kwargs"]["loss_weights"].gt(0)
    detached = build_draft_targets(wave.labels, active, docs, docs, block_size=depths + 1)
    assert torch.equal(mask, expected_mask)
    assert torch.equal(builtin.weights, expected_weight)
    assert torch.equal(builtin.routing, routing)
    assert torch.equal(detached.token_ids, tokens)
    assert torch.equal(detached.valid_mask, expected_weight.gt(0))
    assert torch.equal(detached.counts, expected_weight.gt(0).sum(0))
    assert torch.equal(builtin.counts(), torch.stack((detached.counts, routing.sum(0))))
    assert wave.labels.tolist() == labels
    assert torch.equal(data["loss_kwargs"]["loss_weights"], torch.tensor(weights))


def test_shift_after_packing_excludes_next_document_but_keeps_final_action():
    from titaninfra.rl.algorithms.mtp import bind_grpo_mtp

    batch = _batch([0, 1, 2, 0, 1, 2])
    batch.positions = torch.tensor([0, 1, 2, 0, 1, 2])
    original = batch.labels.clone()
    trainer = _trainer(_ce())
    bind_builtin_mtp(trainer, mtp_scale=0.4)
    targets = trainer.engine.builtin_mtp.targets(batch.labels, batch.as_input_dict(), {})
    assert targets.weights[:, 0].tolist() == [1, 0, 0, 1, 1, 0]

    # TitanRL packs already-shifted trajectories. The target immediately
    # preceding the reset is the completed action of the previous trajectory.
    engine = _trainer(_ce()).engine
    bind_grpo_mtp(engine, mtp_scale=0.4, collect_metrics=False)
    actions = {"loss_mask": torch.ones(6, dtype=torch.bool), "generator_logprobs": torch.zeros(6)}
    targets = engine.builtin_mtp.targets(batch.labels, batch.as_input_dict(), actions)
    assert targets.weights[:, 0].tolist() == [1, 1, 0, 1, 1, 0]
    assert torch.equal(batch.labels, original)


@pytest.mark.parametrize("empty_rank", [False, True])
def test_global_counts_use_all_waves_and_dp_once(monkeypatch, empty_rank):
    trainer = _trainer(_ce())
    bind_builtin_mtp(trainer, mtp_scale=0.4)
    engine = trainer.engine
    waves = [_batch([0, 1, 2, -100], [1.0, 0.5, 2.0, 0.0]), _batch([1, 2, 0, 1], [1.0, 0.0, 1.0, 4.0])]
    active = torch.tensor([[3, 1], [6, 4]])
    empty = torch.zeros_like(active)
    if empty_rank:
        for wave in waves:
            wave.padding_mask.fill_(True)
            wave.labels.fill_(-100)
    calls = []
    context = engine.parallelism_context
    context.dp_enabled = True
    context.get_mesh = lambda name: name

    def reduce_counts(counts, mesh):
        calls.append(mesh)
        assert torch.equal(counts, empty if empty_rank else active)
        return counts + (active if empty_rank else empty)

    monkeypatch.setattr(dist_utils, "dist_sum_tensor", reduce_counts)
    counts, routing = engine.builtin_mtp.global_counts(
        [[wave] for wave in waves],
        main_loss_count=7,
        main_routing_count=torch.tensor([8]),
        context=context,
        device=engine.device,
    )
    assert calls == ["dp"]
    assert counts.tolist() == [7, 3, 1]
    assert routing.tolist() == [8, 6, 4]


def test_globally_empty_update_stops_before_backward(monkeypatch):
    trainer = _trainer(_ce())
    bind_builtin_mtp(trainer, mtp_scale=0.4)
    monkeypatch.setattr(TorchTitanTrainingEngine, "forward_backward", lambda *a, **kw: pytest.fail("unexpected update"))
    with pytest.raises(ValueError, match="global main targets"):
        trainer.engine.forward_backward(
            microbatch_groups=[[_batch([-100, -100])]],
            global_loss_token_counts=0,
            global_routing_token_counts=torch.tensor([2]),
        )


@pytest.mark.parametrize("chunked", [False, True])
def test_weighted_loss_gradient_and_step_match_reference_across_chunks(chunked):
    head = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.1, 0.4], [0.7, -0.4], [-0.5, 0.9]]))
    loss = _ce()
    if chunked:
        loss = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2, loss_fn=CrossEntropyLoss.Config()))
        loss.set_lm_head(head)
    trainer = _trainer(loss)
    bind_builtin_mtp(trainer, mtp_scale=0.4)
    assert bind_builtin_mtp_metrics(trainer)
    engine = trainer.engine
    objective = engine.builtin_mtp
    wave = _batch([0, 1, 2, -100], [1.0, 2.0, 0.5, 0.0])
    labels = (wave.labels, torch.tensor([1, 2, -100, -100]), torch.tensor([2, -100, -100, -100]))
    data = wave.as_input_dict()
    weights = objective.targets(wave.labels, data, data["loss_kwargs"]).weights
    counts = torch.tensor([3, 2, 1])
    hidden = tuple((torch.eye(2).repeat(2, 1) + d / 5).requires_grad_() for d in range(3))
    logits = tuple(head(value) for value in hidden)
    expected_main = (
        F.cross_entropy(logits[0][:3], wave.labels[:3], reduction="none") * torch.tensor([1, 2, 0.5])
    ).sum() / 3
    expected_aux = 0.2 * (
        (2 * F.cross_entropy(logits[1][0], wave.labels[1]) + 0.5 * F.cross_entropy(logits[1][1], wave.labels[2])) / 2
        + 0.5 * F.cross_entropy(logits[2][0], wave.labels[2])
    )
    # The depth-1 target at row 1 crosses the two-chunk split.
    expected_grads = torch.autograd.grad(expected_main + expected_aux, (*hidden, head.weight))
    actual, row = engine.loss_fn(
        hidden if chunked else tuple(head(value) for value in hidden),
        labels,
        counts,
        mtp_weights=weights,
        **data["loss_kwargs"],
    )
    actual.backward()
    torch.testing.assert_close(actual, expected_main + expected_aux)
    for parameter, gradient in zip((*hidden, head.weight), expected_grads, strict=True):
        torch.testing.assert_close(parameter.grad, gradient)
    old = head.weight.detach().clone()
    torch.optim.SGD(head.parameters(), lr=0.02).step()
    torch.testing.assert_close(head.weight, old - 0.02 * expected_grads[-1])
    result = objective.finish(engine, ForwardBackwardResult(actual.detach(), [[row]], 0), counts)
    torch.testing.assert_close(result.loss, expected_main)
    metrics = {key: float(value) for key, value in supervised_mtp_metrics(engine, result).items()}
    trainer.metrics_processor.loggers[0].log(metrics, 1)
    assert metrics == {"mtp/loss": pytest.approx(float(expected_aux.detach()))}
    saved_grads = [parameter.grad.clone() for parameter in (*hidden, head.weight)]
    with torch.no_grad():
        # Validation has a fresh forward. The chunker uses each input's
        # requires_grad flag, which no_grad does not change on existing leaves.
        eval_hidden = tuple(value.detach() for value in hidden)
        validation, _ = trainer.validator.loss_fn(
            eval_hidden if chunked else tuple(head(value) for value in eval_hidden), labels, **data["loss_kwargs"]
        )
        target = F.cross_entropy(head(eval_hidden[0]), wave.labels, reduction="none")
        torch.testing.assert_close(validation, (target * data["loss_kwargs"]["loss_weights"]).sum())
        assert not validation.requires_grad
    for parameter, saved in zip((*hidden, head.weight), saved_grads, strict=True):
        assert torch.equal(parameter.grad, saved)


@pytest.mark.parametrize("lazy", [False, True])
def test_pinned_engine_accumulates_masked_terms_and_preserves_main_loss(lazy, mtp_mesh):
    from tests.conftest import make_test_model_config
    from titaninfra.models.deepseek_v3.mtp import preprocess_mtp_inputs

    class Heads(torch.nn.Module):
        preprocess_inputs = preprocess_mtp_inputs

        def __init__(self):
            super().__init__()
            self.mtp_layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.logits = torch.nn.Parameter(torch.zeros(3, 3))

        def _get_attention_metadata(self, **kwargs):
            return {}

        def forward(self, inputs, *, mtp_input_valid_masks, aux_loss_denominators, **kwargs):
            assert len(inputs) == 3
            assert [int(mask.sum()) for mask in mtp_input_valid_masks] == [3, 2]
            assert aux_loss_denominators.tolist() == [8, 6, 4]
            return tuple(row.expand(4, 3) for row in self.logits)

    trainer = _trainer(_ce())
    engine = trainer.engine
    model = Heads()
    engine.model_parts = [model]
    engine.config = SimpleNamespace(
        training=SimpleNamespace(
            num_tokens_per_microbatch_per_dp_rank=4,
            disable_accelerator_graphs=True,
            preprocess_microbatch_groups_lazily=lazy,
        ),
        parallelism=make_test_model_config(
            name="qwen3/0.6B", fsdp_defer_gradient_reduction=False
        ).to_torchtitan_parallelism_config(),
        debug=SimpleNamespace(spmd_typechecking=False),
        dist_moe_runtime=None,
        sdc_replayer=None,
    )
    context = engine.parallelism_context
    context.dp_replicate_enabled = False
    context.cp = 1
    context.activate_spmd = lambda **kwargs: set_current_spmd_mesh(mtp_mesh)
    context.spmd_dense_mesh = lambda: mtp_mesh
    engine.garbage_collector = SimpleNamespace(run=lambda _: None)
    engine.max_num_documents = None
    engine.preprocess_inputs_kwargs = {}
    engine.flops_estimator = lambda _: 0
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine.ntokens_seen = 0
    engine.optim = model
    engine._initialize_forward_backward()
    bind_builtin_mtp(trainer, mtp_scale=0.4)
    waves = [_batch([0, 1, 2, -100], [1.0, 0.5, 2.0, 0.0]), _batch([1, 2, 0, 1], [1.0, 0.0, 1.0, 4.0])]
    result = engine.forward_backward(
        microbatch_groups=[[wave] for wave in waves],
        global_loss_token_counts=7,
        global_routing_token_counts=torch.tensor([8]),
    )
    reference = model.logits.detach().clone().requires_grad_()
    nll = -reference.log_softmax(-1)
    main = (2 * nll[0, 0] + 5.5 * nll[0, 1] + 2 * nll[0, 2]) / 7
    first = (4.5 * nll[1, 1] + 2 * nll[1, 2]) / 3
    total = main + 0.2 * (first + 2 * nll[2, 2])
    total.backward()
    torch.testing.assert_close(model.logits.grad, reference.grad)
    torch.testing.assert_close(result.loss, main)
    torch.testing.assert_close(engine.loss, total)
    assert result.loss_metrics == [[{}], [{}]]


@pytest.mark.parametrize("valid", [True, False])
def test_empty_depth_and_true_zero_have_different_reporting(valid):
    trainer = _trainer(_ce())
    bind_builtin_mtp(trainer, mtp_scale=0.3)
    assert bind_builtin_mtp_metrics(trainer)
    objective = trainer.engine.builtin_mtp
    pred = tuple(torch.tensor([[0.0, -1000.0]], requires_grad=True) for _ in range(3))
    labels = (torch.tensor([0]),) * 3
    counts = torch.tensor([1, int(valid), 0])
    loss, row = objective(pred, labels, counts, mtp_weights=torch.tensor([[float(valid), 0.0]]))
    loss.backward()
    assert all(x.grad is not None and not x.grad.any() for x in pred)
    result = objective.finish(trainer.engine, ForwardBackwardResult(loss, [[row]], 0), counts)
    exported = {k: v.item() for k, v in result.loss_metrics[0][0].items()}
    BuiltinMTPMetrics().log(exported, 1)
    assert exported == ({"mtp/loss": 0.0} if valid else {})


def test_grpo_uses_native_main_once_and_rejects_ineligible_future_actions():
    from titaninfra.rl.algorithms.mtp import bind_grpo_mtp
    from titaninfra.rl.services.supervision import MessageGRPOLoss

    policy = MessageGRPOLoss(MessageGRPOLoss.Config(global_vocab_size=3))
    calls = []

    def observed(pred, labels, global_loss_token_counts=None, **kwargs):
        calls.append((pred, labels, global_loss_token_counts, kwargs))
        return policy(pred, labels, global_loss_token_counts, **kwargs)

    trainer = _trainer(observed)
    engine = trainer.engine
    bind_grpo_mtp(engine, mtp_scale=0.4, collect_metrics=True)
    wave = _batch([0, 1, 2, 2, 0, 1, 2, 0])
    data = wave.as_input_dict()
    actions = {
        "loss_mask": torch.tensor([False, True, True, False, True, True, True, True]),
        "generator_logprobs": torch.tensor([0, -0.8, -0.6, 0, -0.8, -torch.inf, -0.8, -0.7]),
        "advantages": torch.tensor([0, 0.2, 0.0, 0, -0.5, 1, 0.8, -0.3]),
        "temperature": torch.full((8,), 0.8),
        "loss_weight": torch.tensor([0.0, 1, 0.5, 0, 1, 1, 0, 1]),
    }
    snapshot = {k: v.clone() for k, v in actions.items()}
    targets = engine.builtin_mtp.targets(wave.labels, data, actions)
    assert targets.weights.nonzero().tolist() == [[1, 0]]
    assert targets.weights[1, 0] == 0.5
    counts = torch.tensor([5, 1, 0])
    logits = tuple(torch.linspace(-1, 1, 24).view(8, 3).requires_grad_() for _ in range(3))
    labels = (wave.labels, wave.labels.roll(-1), wave.labels.roll(-2))
    main, diagnostics = policy(logits[0], labels[0], counts[0], **actions)
    (grad,) = torch.autograd.grad(main, (logits[0],))
    loss, row = engine.loss_fn(logits, labels, counts, mtp_weights=targets.weights, **actions)
    loss.backward()
    expected_aux = 0.2 * 0.5 * F.cross_entropy(logits[1][1], labels[0][2])
    torch.testing.assert_close(loss, main + expected_aux)
    torch.testing.assert_close(logits[0].grad, grad)
    assert logits[1].grad[1].abs().sum() > 0 and not logits[2].grad.any()
    assert len(calls) == 1
    pred, label, denominator, kwargs = calls[0]
    assert pred is logits[0] and label is labels[0] and denominator.ndim == 0 and denominator == 5
    assert all(kwargs[k] is v and torch.equal(snapshot[k], v) for k, v in actions.items())
    result = engine.builtin_mtp.finish(engine, ForwardBackwardResult(loss.detach(), [[row]], 0), counts)
    torch.testing.assert_close(result.loss, main)
    torch.testing.assert_close(result.loss_metrics[0][0], diagnostics)
    assert draft_loss_scalar(engine.builtin_mtp_metrics) == pytest.approx(float(expected_aux.detach()))


def test_mini_records_each_wave_and_commits_after_the_main_optimizer(monkeypatch):
    trainer = _trainer(_ce(), depths=0)
    engine = trainer.engine
    events = []
    model = engine.model_parts[0]
    batch = _batch([0, 1], [1.0, 0.5])
    data = batch.as_input_dict()

    def update(part, version):
        assert part is model and version == 0
        events.append("update")
        return {"mtp/updated": 1, "mtp/loss": 0.375}

    def record(**kwargs):
        assert kwargs["labels"] is batch.labels and kwargs["positions"] is batch.positions
        assert kwargs["loss_weights"] is data["loss_kwargs"]["loss_weights"]
        assert kwargs["padding_mask"] is batch.padding_mask
        events.append("record")

    engine.mini_draft = SimpleNamespace(
        capture=lambda *_: nullcontext(),
        record=record,
        update=update,
        commit=lambda policy_version: events.append(("commit", policy_version)),
    )
    assert bind_mini_mtp_metrics(trainer)
    monkeypatch.setattr(TorchTitanTrainingEngine, "_non_pp_forward_backward_microbatch", lambda *a, **kw: None)

    def forward(self, *, microbatch_groups, **kwargs):
        for (wave,) in microbatch_groups:
            self._non_pp_forward_backward_microbatch(
                inputs=wave.input, labels=wave.labels, model_kwargs=data, loss_kwargs=data["loss_kwargs"]
            )
        return ForwardBackwardResult(torch.tensor(1.0), [[{}], [{}]], 0)

    def optimize(self):
        self.num_completed_steps += 1
        events.append("optim")
        return torch.tensor(1.0)

    monkeypatch.setattr(TorchTitanTrainingEngine, "forward_backward", forward)
    monkeypatch.setattr(TorchTitanTrainingEngine, "optim_step", optimize)
    result = engine.forward_backward(
        microbatch_groups=[[batch], [batch]], global_loss_token_counts=4, global_routing_token_counts=torch.tensor([4])
    )
    engine.optim_step()
    assert events == ["record", "record", "update", "optim", ("commit", 1)]
    metrics = {k: v.item() for k, v in supervised_mtp_metrics(engine, result).items()}
    trainer.metrics_processor.loggers[0].log(metrics, 1)
    assert metrics == {"mtp/loss": 0.375}
