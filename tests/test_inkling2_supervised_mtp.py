"""Detached Mini training through the ordinary engine and the shared draft core."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torchtitan.training_engine import TrainingEngine as TorchTitanTrainingEngine

from tests.rl import test_inkling2_draft_taps
from titaninfra.checkpointing.grain import _check_draft_header
from titaninfra.config import AdamWConfig, DistMuonConfig, MTPConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.engine.inkling2_mtp import SupervisedDraft
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
from titaninfra.speculative.checkpoint import save_sft_draft
from titaninfra.speculative.draft import DetachedDraft, supervised_draft_rows, train_draft_step
from titaninfra.speculative.dspark import Inkling2DSparkDecoder

CPU = torch.device("cpu")
mini_backbone = test_inkling2_draft_taps.backbone


class _Decoder(nn.Module):
    hidden = 2304
    block_size = 4

    def __init__(self):
        super().__init__()
        self.score = nn.Parameter(torch.tensor([0.25]))

    def forward(self, batch, **shared):
        assert not batch.context_taps.requires_grad
        assert all(not weight.requires_grad for weight in shared.values())
        logits = torch.cat((self.score, self.score * 0))
        return logits.expand(*batch.targets.token_ids.shape, 2)


class _ProjectionDraft(nn.Module):
    """One complete 4096-element projection and a separate auxiliary bias."""

    hidden = 2304
    block_size = 4

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, batch, **shared):
        assert all(not weight.requires_grad for weight in shared.values())
        logits = self.proj(torch.ones(64))[:2]
        return logits.expand(*batch.targets.token_ids.shape, 2)


def _target_optimizer(muon, lr):
    common = dict(
        lr=lr, state_dtype="fp32", beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
        layer_lr_overrides={"proj": 0.01},
    )
    if not muon:
        return AdamWConfig(**common)
    return DistMuonConfig(
        **common, muon_lr=2 * lr, muon_momentum=0.95, muon_nesterov=True, muon_ns_steps=5,
        muon_weight_decay=0.03, muon_min_ndim_size=4096, muon_scale_factor=0.2,
        muon_ns_dtype="bf16", muon_gather_mode=True, muon_include_router=False,
    )


def _batch(*, weighted=True):
    # Row 3 predicts the next document's first token, and the last row
    # before padding predicts an actual valid label. Row 5 has zero weight.
    labels = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0, -100])
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, -1])
    weights = torch.tensor([2., 0.25, 0.5, 1., 1., 0., 2., 3., 0.]) if weighted else None
    return dict(labels=labels, positions=positions, padding_mask=positions < 0, loss_weights=weights)


def _rows(batch):
    features = torch.zeros(len(batch["labels"]), 4, 2304, dtype=torch.bfloat16)
    taps = DraftTaps(features, batch["positions"], batch["padding_mask"])
    return supervised_draft_rows(**batch, taps=taps)


def _step(rows):
    model = _Decoder()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    metrics = train_draft_step(
        model, optimizer, rows, config=MTPConfig(raw_model_path="/factory", anchors_per_microbatch=16),
        embed_weight=torch.ones(2), embed_norm_weight=torch.ones(1), lm_head_weight=torch.ones(2),
    )
    return model.score.detach(), metrics


def _reference():
    score = torch.tensor(0.25, requires_grad=True)
    zero, one = -torch.stack((score, score * 0)).log_softmax(0)
    # Anchor 0 predicts rows 1,2. Anchor 1 predicts row 2. Anchor 6 predicts row 7.
    loss = 0.3 / 3 * ((0.25 * one + 0.5 * zero + 3 * zero) / 3 + 0.5 * zero)
    loss.backward()
    return score.detach() - score.grad, loss.item()


def test_weighted_targets_respect_shift_gaps_and_document_resets():
    batch = _batch()
    weights = batch["loss_weights"].clone()
    rows = _rows(batch)
    assert rows.action_mask.tolist() == [True, True, True, False, True, False, True, True, False]
    assert torch.equal(weights, batch["loss_weights"])
    actual, metrics = _step([rows])
    expected, loss = _reference()
    torch.testing.assert_close(actual[0], expected)
    assert metrics["mtp/loss"] == pytest.approx(loss)
    assert [metrics[f"mtp/depth-{i}/count"] for i in (1, 2, 3)] == [3, 1, 0]
    _, unweighted = _step([_rows(_batch(weighted=False))])
    assert [unweighted[f"mtp/depth-{i}/count"] for i in (1, 2, 3)] == [5, 3, 1]


@pytest.mark.parametrize("weight", [None, 1.0, 0.5])
def test_loader_shift_and_padding_leave_one_supervised_pair(weight):
    from titaninfra.data.grain_packing import Stream
    from titaninfra.data.packer import PackedSample
    from titaninfra.data.token_collators import _FlatTokenCollator

    sample = PackedSample(
        input_ids=[1, 0, 1, 0, 1],
        labels=[-100, 0, 1, -100, 1],
        positions=[0, 1, 2, 0, 1],
        loss_weights=None if weight is None else [0, 1, weight, 0, 1],
    )
    stream = SimpleNamespace(packed=lambda *args, **kwargs: sample)
    ref = SimpleNamespace(row=SimpleNamespace(input_tokens=4))
    collate = _FlatTokenCollator(num_tokens_per_microbatch=6, max_context_length=6, pad_id=0)
    item = collate([Stream.materialize(stream, ref, 6, pad_id=0)])
    weights = item.model_kwargs.get("loss_kwargs", {}).get("loss_weights")
    if weight is None:
        assert weights is None
    else:
        assert weights.tolist() == [1, weight, 0, 1, 0, 0]
    rows = _rows(dict(labels=item.labels, positions=item.positions, padding_mask=item.padding_mask, loss_weights=weights))
    assert rows.labels.tolist() == [0, 1, -100, 1, -100, -100]
    assert rows.document_ids.tolist() == [1, 1, 1, 2, -1, -1]
    _, metrics = _step([rows])
    assert [metrics[f"mtp/depth-{i}/count"] for i in (1, 2, 3)] == [1, 0, 0]
    expected = torch.nn.functional.softplus(torch.tensor(0.25)).item() * (1.0 if weight is None else weight)
    assert metrics["mtp/loss"] == pytest.approx(expected * 0.3 / 3)


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_bad_weights_fail_even_outside_the_selected_anchors(value):
    batch = _batch()
    batch["loss_weights"][3] = value
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _rows(batch)


def _uneven_rank(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        batch = _batch()
        if rank == 0:
            batch["loss_weights"].zero_()
        actual, metrics = _step([_rows(batch)])
        expected, loss = _reference()
        torch.testing.assert_close(actual[0], expected)
        assert metrics["mtp/loss"] == pytest.approx(loss)
        assert metrics["mtp/depth-1/count"] == 3
        batch["loss_weights"].zero_()
        score, empty = _step([_rows(batch)])
        assert score.item() == 0.25 and empty["mtp/updated"] == empty["mtp/loss"] == 0
    finally:
        dist.destroy_process_group()


def test_empty_rank_participates_in_weighted_global_mean(tmp_path):
    torch.multiprocessing.spawn(_uneven_rank, args=((tmp_path / "store").as_uri(),), nprocs=2)


@pytest.fixture
def factory(monkeypatch, tmp_path):
    def initialize(*args, **kwargs):
        torch.rand(1)
        return _Decoder()

    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(initialize))

    def make(*, grain=False, lr=0.01):
        draft = SupervisedDraft(MTPConfig(raw_model_path=str(tmp_path), lr=lr, anchors_per_microbatch=16), grain=grain)
        before = torch.get_rng_state()
        draft.initialize(CPU)
        assert torch.equal(before, torch.get_rng_state())
        return draft

    return make


@pytest.fixture
def engine(mini_backbone, monkeypatch):
    # Keep the real Mini outer loop, rematerialization, tap capture and
    # TitanInfra engine methods. Replace only upstream dispatch and the driver.
    model = mini_backbone
    model.tok_embeddings = nn.Embedding(2, 1)
    model.embed_norm = nn.LayerNorm(1)
    model.lm_head = nn.Linear(1, 2)
    engine = object.__new__(TrainingEngine)
    engine.model_parts = [model]
    engine.num_completed_steps = engine.ntokens_seen = 0

    def forward(self, *, microbatch_groups, **kwargs):
        for group in microbatch_groups:
            for batch in group:
                loss_kwargs = {"loss_weights": batch["loss_weights"]}
                if "mtp_target_mask" in batch:
                    loss_kwargs["mtp_target_mask"] = batch["mtp_target_mask"]
                self._non_pp_forward_backward_microbatch(
                    inputs=torch.ones(len(batch["labels"]), 2304, dtype=torch.bfloat16, requires_grad=True),
                    labels=batch["labels"],
                    model_kwargs=dict(positions=batch["positions"], padding_mask=batch["padding_mask"]),
                    loss_kwargs=loss_kwargs,
                )

    def backward(self, *, inputs, model_kwargs, loss_kwargs, **kwargs):
        assert "mtp_target_mask" not in loss_kwargs
        model.forward_embeddings(inputs, attention_metadata={}, **model_kwargs).float().mean().backward()

    def optimize(self):
        self.num_completed_steps += 1
        return torch.tensor(1.)

    monkeypatch.setattr(TorchTitanTrainingEngine, "forward_backward", forward)
    monkeypatch.setattr(TorchTitanTrainingEngine, "_non_pp_forward_backward_microbatch", backward)
    monkeypatch.setattr(TorchTitanTrainingEngine, "optim_step", optimize)
    return engine


def _backward(engine, *batches):
    model = engine.model_parts[0]
    model.zero_grad(set_to_none=True)
    engine.forward_backward(
        microbatch_groups=[[batch] for batch in batches],
        global_loss_token_counts=sum(int((item["labels"] >= 0).sum()) for item in batches),
        global_routing_token_counts=torch.tensor([sum(int((~item["padding_mask"]).sum()) for item in batches)]),
    )
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("same_document", [False, True])
def test_engine_distinguishes_one_token_tail_from_valid_last_label(engine, factory, same_document):
    # Before shifting, positions are [0,1,0] or [0,1,2]. Both inputs have
    # the same positions afterwards. Only the second target differs in eligibility.
    engine.mini_draft = factory()
    batch = dict(labels=torch.tensor([0, 1]), positions=torch.tensor([0, 1]),
                 padding_mask=torch.tensor([False, False]), loss_weights=torch.tensor([1., 0.5]),
                 mtp_target_mask=torch.tensor([True, same_document]))
    _backward(engine, batch)
    assert engine.mini_draft_metrics["mtp/depth-1/count"] == int(same_document)
    assert engine.mini_draft_metrics["mtp/updated"] == int(same_document)
    engine.optim_step()
    assert engine.mini_draft.receipt(1)["draft_version"] == int(same_document)


def test_loader_mask_preserves_independently_shifted_tail_before_reset():
    batch = _batch(weighted=False)
    batch["mtp_target_mask"] = ~batch["padding_mask"]
    rows = _rows(batch)
    assert rows.action_mask[3] and rows.document_ids[3] != rows.document_ids[4]
    _, metrics = _step([rows])
    assert metrics["mtp/depth-1/count"] == 6
    for bad in (torch.ones(9), torch.ones(8, dtype=torch.bool)):
        with pytest.raises(ValueError, match="mtp_target_mask"):
            _rows({**batch, "mtp_target_mask": bad})


@pytest.mark.parametrize("stage", ["pretrain", "sft", "grpo"])
@pytest.mark.parametrize("muon", [False, True], ids=["adamw", "dist_muon"])
def test_native_private_groups_ignore_target_rates_and_skip_empty_steps(stage, muon, engine, monkeypatch):
    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *a, **kw: _ProjectionDraft()))
    config = MTPConfig(raw_model_path="/factory", lr=0.001, max_grad_norm=0.02, beta2=0.98, weight_decay=0.04)
    main = _target_optimizer(muon, 1e-5)
    private = resolve_mtp_optimizer(config, main)
    changed = resolve_mtp_optimizer(config, _target_optimizer(muon, 0.02))
    assert changed == private and private.layer_lr_overrides is None
    target = engine.model_parts[0]
    before = deepcopy(target.state_dict())
    batch = _batch(weighted=stage == "sft")
    batch["labels"][3] = -100
    if stage == "grpo":
        from titaninfra.rl.services.inkling2_mtp import OnlineDraft

        core = OnlineDraft(config, optimizer=private)
        core.initialize(CPU)
        actions = SimpleNamespace(
            labels=batch["labels"], positions=batch["positions"], padding_mask=batch["padding_mask"],
            loss_mask=batch["labels"] >= 0, generator_logprobs=torch.full((9,), -0.25),
        )
        taps = [DraftTaps(torch.zeros(9, 4, 2304, dtype=torch.bfloat16), actions.positions, actions.padding_mask)]
        metrics = core.update(target, [[actions]], taps, 0)
        assert core.commit(1) == 1
    else:
        control = _backward(engine, batch)
        engine.mini_draft = SupervisedDraft(config, grain=True, optimizer=private)
        engine.mini_draft.initialize(CPU)
        core = engine.mini_draft.draft
        torch.testing.assert_close(_backward(engine, batch), control, rtol=0, atol=0)
        metrics = engine.mini_draft_metrics
        engine.optim_step()

    assert core.identity == DetachedDraft(config, optimizer=changed).identity
    assert (core.identity == DetachedDraft(config).identity) is (not muon)
    assert core.receipt(1)["draft_version"] == 1
    assert metrics["mtp/grad_norm"] > metrics["mtp/max_grad_norm"] == config.max_grad_norm
    torch.testing.assert_close(target.state_dict(), before, rtol=0, atol=0)
    weight, bias = core.decoder.proj.parameters()
    assert weight.count_nonzero() and bias.count_nonzero()
    if muon:
        matrix, adam = leaves = core.optimizer.optimizers
        assert tuple(matrix.param_groups[0]["param_names"]) == ("proj.weight",)
        assert tuple(adam.param_groups[0]["param_names"]) == ("proj.bias",)
        assert matrix.state[weight]["momentum_buffer"].count_nonzero()
        assert metrics["mtp/optimizer/muon/base_lr"] == matrix.param_groups[0]["lr"] == config.lr
        assert metrics["mtp/optimizer/muon/weight_decay"] == main.muon_weight_decay
        assert metrics["mtp/optimizer/muon/scale/64x64"] == pytest.approx(1.6)
        assert metrics["mtp/optimizer/muon/effective_lr/64x64"] == pytest.approx(config.lr * 1.6)
        prefix = "mtp/optimizer/adamw"
    else:
        adam = core.optimizer
        leaves = [adam]
        assert isinstance(adam, torch.optim.AdamW)
        assert adam.state[weight]["step"].item() == 1
        prefix = "mtp/optimizer"
    assert metrics[f"{prefix}/lr"] == adam.param_groups[0]["lr"] == config.lr
    assert metrics[f"{prefix}/weight_decay"] == config.weight_decay
    assert metrics[f"{prefix}/beta2"] == config.beta2
    assert adam.state[bias]["step"].item() == 1

    def private_state():
        return [leaf.state[p] for leaf in leaves for p in leaf.param_groups[0]["params"]]

    slots = deepcopy(private_state())
    parameters = deepcopy(core.decoder.state_dict())
    empty = _batch()
    empty["loss_weights"].zero_()
    skipped = core.update_rows(target, lambda: [_rows(empty)], 1)
    assert skipped["mtp/updated"] == 0 and core.commit(2) == 1
    assert skipped[f"{prefix}/lr"] == config.lr
    torch.testing.assert_close(private_state(), slots, rtol=0, atol=0)
    torch.testing.assert_close(core.decoder.state_dict(), parameters, rtol=0, atol=0)


def test_reject_unresolved_or_external_optimizer_and_missing_draft_matrices(monkeypatch):
    config = MTPConfig(raw_model_path="/factory", lr=0.001)
    with pytest.raises(TypeError, match="resolved private optimizer"):
        DetachedDraft(config, optimizer=object())
    with pytest.raises(ValueError, match="resolved private optimizer"):
        DetachedDraft(config, optimizer=_target_optimizer(False, 0.02))
    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *a, **kw: _Decoder()))
    core = DetachedDraft(config, optimizer=resolve_mtp_optimizer(config, _target_optimizer(True, 1e-5)))
    with pytest.raises(ValueError, match="matrix|Muon"):
        core.initialize(CPU)
    with pytest.raises(RuntimeError, match="committed"):
        core.receipt(0)


def test_private_leaf_must_never_take_a_policy_parameter(engine, monkeypatch):
    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *a, **kw: _ProjectionDraft()))
    config = MTPConfig(raw_model_path="/factory")
    core = DetachedDraft(config, optimizer=resolve_mtp_optimizer(config, _target_optimizer(True, 1e-5)))
    core.initialize(CPU)
    target = engine.model_parts[0]
    before = deepcopy(target.state_dict())
    # Leave the aggregate container intact and corrupt the actual AdamW leaf.
    _, adam = core.optimizer.optimizers
    adam.param_groups[0]["params"] = [target.embed_norm.weight]
    with pytest.raises(ValueError, match="must own exactly"):
        core.update_rows(target, lambda: [_rows(_batch())], 0)
    torch.testing.assert_close(target.state_dict(), before, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="commit"):
        core.commit(1)


def test_private_dist_muon_variable_groups_replay_anchors_and_moments(engine, tmp_path, monkeypatch):
    """Exercise real private updates. The CPU loop fixture simulates the target optimizer."""
    from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state as equal
    from titaninfra.config import DSparkConfig

    monkeypatch.setattr(Inkling2DSparkDecoder, "from_raw", staticmethod(lambda *a, **kw: _ProjectionDraft()))
    config = DSparkConfig(raw_model_path=str(tmp_path), lr=0.001, max_grad_norm=0.02, anchors_per_microbatch=16)
    optimizer = resolve_mtp_optimizer(config, _target_optimizer(True, lr=1e-5))
    masked, dense, empty = _batch(), _batch(weighted=False), _batch()
    empty["loss_weights"].zero_()
    # (shifted anchor position, anchor ID, successive valid targets). The zero
    # weight in the second document breaks the run at position 1.
    short = [(1, 0, [1, 0]), (2, 1, [0]), (3, 1, [0])]
    full = short[:2] + [(1, 1, [0, 1, 0]), (2, 0, [1, 0]), (3, 1, [0])]
    observed = []

    def record(_decoder, inputs):
        (batch,) = inputs
        for pos, token, ids, valid in zip(
            batch.anchor_positions, batch.anchor_ids, batch.targets.token_ids, batch.targets.valid_mask, strict=True
        ):
            observed.append((int(pos), int(token), ids[valid].tolist()))

    def attach():
        engine.mini_draft = draft = SupervisedDraft(config, grain=True, optimizer=optimizer)
        draft.initialize(CPU)
        draft.draft.decoder.register_forward_pre_hook(record)
        return draft

    def update(groups, anchors):
        observed.clear()
        _backward(engine, *groups)
        assert observed == anchors
        metrics = engine.mini_draft_metrics
        for depth in (1, 2, 3):
            expected = sum(len(ids) >= depth for _, _, ids in anchors)
            assert metrics[f"mtp/depth-{depth}/count"] == metrics[f"mtp/depth-{depth}/eligible_count"] == expected
        assert metrics["mtp/optimizer/muon/base_lr"] == metrics["mtp/optimizer/adamw/lr"] == config.lr
        engine.optim_step()
        assert engine.mini_draft.receipt(engine.num_completed_steps)["draft_version"] == engine.num_completed_steps
        return deepcopy((engine.mini_draft.state_dict(), metrics))

    first = attach()
    update((masked, dense), short + full)
    path = tmp_path / "after-two-groups"
    dcp.save({"inkling2_mtp": first}, checkpoint_id=path, no_dist=True)
    remaining = [((dense, empty, masked), full + short), ((masked, masked), short + short)]
    reference = [update(*case) for case in remaining]
    engine.num_completed_steps = 1
    restored = attach()
    dcp.load({"inkling2_mtp": restored}, checkpoint_id=path, no_dist=True)
    for case, expected in zip(remaining, reference, strict=True):
        equal(update(*case), expected)


@pytest.mark.parametrize("with_media", [False, True])
def test_joined_documents_match_separate_accumulation_with_all_anchors(engine, factory, with_media):
    if with_media:
        # A zero-weight image marker splits two spans in the first row.
        # A masked prompt starts the second row. Neither is a candidate.
        labels = [0, engine.model_parts[0].config.image_token_id, 1, 0, 1, 0, 1, 0, 1, -100]
        weights = [1., 0., 1., 0.5, 1., 0., 1., 1., 0.25, 0.]
        counts = [4, 2, 0]
    else:
        labels = [0, 1, 1, 0, 1, 0, 1, -100]
        weights = [1.] * 7 + [0.]
        counts = [5, 3, 1]
    width = len(labels) // 2
    positions = torch.tensor([*range(width), *range(width - 1), -1])
    joined = dict(
        labels=torch.tensor(labels), positions=positions, padding_mask=positions < 0,
        loss_weights=torch.tensor(weights), mtp_target_mask=positions >= 0,
    )
    original = deepcopy(joined)
    separate = [{key: value[start:start + width] for key, value in joined.items()} for start in (0, width)]

    def run(batches):
        draft = factory(grain=True).draft
        metrics = draft.update_rows(engine.model_parts[0], lambda: [_rows(batch) for batch in batches], 0)
        assert draft.commit(1) == 1
        assert [metrics[f"mtp/depth-{d}/count"] for d in (1, 2, 3)] == counts
        assert [metrics[f"mtp/depth-{d}/eligible_count"] for d in (1, 2, 3)] == counts
        saved = draft.state_dict()
        assert saved["adamw"]["state"][0]["step"].item() == 1
        return metrics, saved["decoder"], saved["adamw"]["state"]

    actual, decoder, slots = run([joined])
    expected, reference, moments = run(separate)
    assert actual == pytest.approx(expected, rel=1e-5, abs=1e-8)
    torch.testing.assert_close(decoder, reference)
    torch.testing.assert_close(slots, moments, rtol=1e-5, atol=1e-10)
    torch.testing.assert_close(joined, original, rtol=0, atol=0)


def _assert_equal_state(actual, expected):
    assert actual.keys() == expected.keys()
    assert actual["adamw"]["param_groups"] == expected["adamw"]["param_groups"]
    torch.testing.assert_close(actual["adamw"]["state"], expected["adamw"]["state"], rtol=0, atol=0)
    for key in expected.keys() - {"adamw"}:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.parametrize("grain", [False, True])
def test_detached_update_and_exact_next_step_after_dcp(engine, factory, tmp_path, grain):
    batches = [_batch(), _batch(weighted=False)]
    control = _backward(engine, *batches)
    assert control
    engine.mini_draft = draft = factory(grain=grain)
    core = draft.draft
    assert type(core) is DetachedDraft
    assert isinstance(core.optimizer, torch.optim.AdamW)
    owned = {id(p) for group in core.optimizer.param_groups for p in group["params"]}
    assert owned == {id(p) for p in core.decoder.parameters()}
    assert owned.isdisjoint(id(p) for p in engine.model_parts[0].parameters())
    assert core.state_dict().keys() == {"identity", "versions", "decoder", "adamw"}

    def consume_draft_rng(module, inputs):
        torch.rand(1)

    core.decoder.register_forward_pre_hook(consume_draft_rng)
    before = torch.get_rng_state()
    calls = len(engine.model_parts[0].trace)
    actual = _backward(engine, *batches)
    assert len(engine.model_parts[0].trace) - calls == 48 * len(batches)
    assert torch.equal(before, torch.get_rng_state())
    assert control.keys() == actual.keys()
    assert all(torch.equal(grad, actual[name]) for name, grad in control.items())
    assert engine.mini_draft_metrics["mtp/depth-1/count"] == 8
    assert draft.draft.decoder.score.item() != 0.25
    with pytest.raises(RuntimeError, match="committed"):
        draft.state_dict()
    engine.optim_step()
    updated = deepcopy(core.state_dict())
    assert updated["versions"].tolist() == [1, 1]
    assert updated["adamw"]["state"][0]["step"].item() == 1
    empty = _batch()
    empty["loss_weights"].zero_()
    _backward(engine, empty)
    assert engine.mini_draft_metrics["mtp/updated"] == 0
    engine.optim_step()
    assert draft.receipt(2)["draft_version"] == 1
    updated["versions"] = torch.tensor([2, 1])
    _assert_equal_state(core.state_dict(), updated)
    saved = deepcopy(draft.state_dict())
    assert ("rng" in saved) is not grain
    path = tmp_path / "step-2"
    dcp.save({"inkling2_mtp": draft}, checkpoint_id=path, no_dist=True)
    rng = torch.get_rng_state()
    _backward(engine, *batches)
    engine.optim_step()
    expected = draft.state_dict()
    resumed = factory(grain=grain)
    torch.rand(4)
    dcp.load({"inkling2_mtp": resumed}, checkpoint_id=path, no_dist=True)
    if not grain:
        assert torch.equal(torch.get_rng_state(), rng)
    _assert_equal_state(resumed.state_dict(), saved)
    engine.num_completed_steps = 2
    engine.mini_draft = resumed
    _backward(engine, *batches)
    engine.optim_step()
    assert resumed.receipt(3)["draft_version"] == 2
    _assert_equal_state(resumed.state_dict(), expected)


def test_mini_joint_sft_private_dist_muon_resumes_from_planned_to_direct(engine, tmp_path, monkeypatch):
    """Exercise the real narrow decoder and its optimizer with the fixture's simulated target step."""
    from recipes.inkling2_mini import sft
    from tests import test_mtp_import_boundary as assets
    from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state as equal
    from titaninfra.config import DSparkConfig, preflight
    from titaninfra.speculative import checkpoint, draft
    from titaninfra.speculative.binding import bind_draft_optimizer

    target = engine.model_parts[0]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(32)
        pins = assets._write_assets(tmp_path)
        target.tok_embeddings = nn.Embedding(assets._VOCAB, assets._HIDDEN)
        target.embed_norm = nn.RMSNorm(assets._HIDDEN)
        target.lm_head = nn.Linear(assets._HIDDEN, assets._VOCAB, bias=False)
    for name, value in pins.items():
        monkeypatch.setattr(checkpoint, name, value)
        monkeypatch.setattr(draft, name, value)
    request = DSparkConfig(raw_model_path=str(tmp_path), anchors_per_microbatch=16)
    train = sft.train.model_copy(update={"speculative": request})
    candidate = preflight(model=sft.model, train=train, cluster=sft.cluster).require_valid()
    planned = bind_draft_optimizer(train.mtp, train.optimizer, planned=candidate.draft_optimizer)
    assert isinstance(candidate.draft_optimizer, DistMuonConfig)
    assert not request.draft_only and request.lr != train.optimizer.muon_lr
    assert planned.optimizer.layer_lr_overrides is None
    batch = _batch()
    control = _backward(engine, batch)
    assert control
    batch["mtp_target_mask"] = torch.tensor([True, True, True, False, True, True, True, True, False])

    def attach(binding):
        runtime = SupervisedDraft(train.mtp, optimizer=binding.optimizer, grain=True)
        runtime.initialize(CPU)
        engine.mini_draft = runtime
        owned = [p for opt in runtime.optimizers for group in opt.param_groups for p in group["params"]]
        assert len(owned) == len(set(owned)) and set(owned) == set(runtime.draft.decoder.parameters())
        assert set(owned).isdisjoint(target.parameters())
        return runtime

    def update():
        equal(_backward(engine, batch), control)
        metrics = engine.mini_draft_metrics
        assert metrics["mtp/optimizer/muon/base_lr"] == metrics["mtp/optimizer/adamw/lr"] == request.lr
        assert [metrics[f"mtp/depth-{i}/count"] for i in range(1, 8)] == [3, 1, 0, 0, 0, 0, 0]
        engine.optim_step()
        return metrics["mtp/loss"]

    live = attach(planned)
    assert 0 < update() < float("inf")
    first = deepcopy(live.state_dict())
    for suffix in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
        assert any(v.count_nonzero() for k, v in first["dist_muon"].items() if k.endswith("." + suffix))
    # Keep valid target supervision in each document but remove every future-label pair.
    sparse = deepcopy(batch)
    sparse["labels"][sparse["positions"] != 0] = -100
    sparse["loss_weights"][sparse["labels"] < 0] = 0
    _backward(engine, sparse)
    assert engine.mini_draft_metrics["mtp/updated"] == 0
    engine.optim_step()
    saved = first | {"versions": torch.tensor([2, 1])}
    equal(live.state_dict(), saved)
    _check_draft_header(saved, {"step": 2, "schedule": {"inkling2_mtp": planned.recipe_sha256}})
    path = tmp_path / "joint-2"
    dcp.save({"inkling2_mtp": live}, checkpoint_id=path, no_dist=True)
    expected_loss = update()

    direct = bind_draft_optimizer(train.mtp, train.optimizer, saved=planned.recipe_sha256)
    assert direct == planned
    engine.num_completed_steps = 2
    restored = attach(direct)
    dcp.load({"inkling2_mtp": restored}, checkpoint_id=path, no_dist=True)
    equal(restored.state_dict(), saved)
    assert update() == expected_loss
    assert restored.receipt(3)["draft_version"] == 2
    equal(restored.state_dict(), live.state_dict())


def test_grain_header_binds_saved_recipe_and_target_step(factory):
    saved = factory(grain=True).state_dict()
    info = {"schedule": {"inkling2_mtp": bytes(saved["identity"].tolist()).hex()}, "step": 2}
    saved["versions"] = torch.tensor([2, 1])
    _check_draft_header(saved, info)
    _check_draft_header(None, {"schedule": {}})
    with pytest.raises(ValueError, match="identity"):
        _check_draft_header(None, info)
    with pytest.raises(ValueError, match="version"):
        _check_draft_header(saved, {**info, "step": 1})
    with pytest.raises(ValueError, match="identity"):
        _check_draft_header(saved, {"schedule": {}, "step": 2})
    with pytest.raises(ValueError, match="recipe"):
        factory(grain=True, lr=0.02).load_state_dict(saved)


def test_fixed_rl_actions_keep_the_original_unweighted_update_and_state(engine, factory):
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft

    engine.mini_draft = supervised = factory(grain=True)
    policy = engine.model_parts[0]
    online = OnlineDraft(supervised.draft.config)
    online.initialize(CPU)
    batch = _batch(weighted=False)
    batch["labels"][3] = -100
    actions = SimpleNamespace(
        labels=batch["labels"], positions=batch["positions"], padding_mask=batch["padding_mask"],
        loss_mask=batch["labels"] >= 0, generator_logprobs=torch.full((9,), -0.25),
    )
    for version in range(2):
        _backward(engine, batch)
        engine.optim_step()
        taps = [DraftTaps(torch.zeros(9, 4, 2304, dtype=torch.bfloat16), actions.positions, actions.padding_mask)]
        # The tiny decoder is deliberately independent of feature values.
        metrics = online.update(policy, [[actions]], taps, version)
        assert not taps and metrics["mtp/updated"] == 1
        assert metrics == engine.mini_draft_metrics
        assert online.commit(version + 1) == version + 1
        _assert_equal_state(online.state_dict(), supervised.state_dict())


def test_failed_target_optimizer_cannot_checkpoint_the_pending_draft(engine, factory, monkeypatch, tmp_path):
    engine.mini_draft = draft = factory()
    _backward(engine, _batch())

    def fail(self):
        raise RuntimeError("target optimizer failed")

    monkeypatch.setattr(TorchTitanTrainingEngine, "optim_step", fail)
    with pytest.raises(RuntimeError, match="target optimizer failed"):
        engine.optim_step()
    with pytest.raises(RuntimeError, match="commit"):
        draft.commit(1)
    with pytest.raises(RuntimeError, match="committed"):
        draft.state_dict()
    with pytest.raises(RuntimeError, match="committed"):
        save_sft_draft(tmp_path / "partial", draft.draft, source={"fixture": True}, step=1)
    assert not (tmp_path / "partial").exists()
