"""Pretrain 31 keeps its original BlockMuon and AdamW groups on Grain."""

import pickle
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torchtitan.models.common.linear import GroupedLinear

from tests.conftest import make_test_model_config, make_test_train_config
from tests.test_grain_resume import full
from tests.training_controls import build_ordinary_config
from titaninfra.checkpointing import grain as ck
from titaninfra.config import StreamConfig
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config._grain_inputs import resolve_text_inputs
from titaninfra.config._grain_schedule import schedule_recipe
from titaninfra.engine.grain import _check_router, bind_schedule
from titaninfra.engine.train_step import TrainingEngine
from titaninfra.monitoring.moe_aux_loss import verify_grain_aux
from titaninfra.optimizers import muon
from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer
from titaninfra.planning.recovery import _check_schedule, _source_dp


def _model(**overrides):
    options = dict(
        name="deepseek_v3/moonlight_16b_a3b", ep=8, dp_shard=-1, dp_replicate=1, ep_backend="standard",
        attn_mask_type="block_causal", ac_mode="selective", moe_load_balance_coeff=1e-4,
    )
    return make_test_model_config(**(options | overrides))


def _train(**optimizer):
    return make_test_train_config(
        data_loading="streaming", grain_end_policy="infinite", steps=20, seq_len=2048, global_batch_size=8,
        shuffle=True, shuffle_seed=42, tokenizer_path="/fixture/qwen3",
        optimizer={"name": "MuonAdamW", "lr": 1e-5, **optimizer}, scheduler={"warmup_steps": 5},
    )


def test_moonlight_native_groups_and_checkpoint_ownership():
    model, train = _model(), _train()
    assert validate_grain_decoder(model, train, world_size=8) == "sequence_aux"
    assert validate_grain_decoder(_model(ep_backend="deepep"), train, world_size=8) == "sequence_aux"
    stream = StreamConfig(tokenizer_name="qwen3", local="/fixture/rows.jsonl")
    inputs = resolve_text_inputs(model, train, [stream], path=train.tokenizer_path, source=ck.Selection())
    assert inputs.family == "qwen3"
    cfg = build_ordinary_config(model, train)
    verify_grain_aux(model, train, cfg.model, check_router=_check_router)
    with torch.device("meta"):
        target = cfg.model.build()
    native = cfg.optim.optimizer.build(model_parts=[target])
    assert isinstance(native, MixedOptimizersContainer)
    block, adam = native.optimizers
    assert type(block) is muon.Muon and not block._gather_mode
    assert type(adam) is torch.optim.AdamW
    assert [opt.param_groups[0]["lr"] for opt in native.optimizers] == [0.02, 1e-5]
    layout, groups = ck.contract(target, native.optimizers, 0, {"recipe": schedule_recipe(train)})
    assert set(groups) == {name for name, _ in target.named_parameters()}
    assert groups["tok_embeddings.weight"][0] == groups["lm_head.weight"][0] == "AdamW"
    assert groups["layers.0.feed_forward.w2.weight"][0] == "Muon"
    for index in range(1, 27):
        prefix = f"layers.{index}.feed_forward."
        assert groups[prefix + "router.gate.weight"][0] == "AdamW"
        for projection, shape in (("w13", (64, 2, 1408, 2048)), ("w2", (64, 2048, 1408))):
            name = prefix + f"routed_experts.{projection}.weight"
            assert groups[name][0] == "Muon" and layout[name][1] == shape
    bias = ck._bias_schedule(target, train, train.steps)
    assert len(bias) == 26 and set(bias) == layout.keys() - groups.keys()


@pytest.mark.parametrize(
    ("model", "optimizer"),
    [
        ({"ep": 1, "moe_aux_loss_coeff": 1e-4}, {}),
        ({"tp": 2}, {}),
        ({}, {"muon_include_router": True}),
        ({}, {"muon_gather_mode": True}),
    ],
)
def test_moonlight_block_muon_does_not_admit_other_layouts(model, optimizer):
    with pytest.raises(ValueError, match="BlockMuon|AdamW"):
        validate_grain_decoder(_model(**model), _train(**optimizer), world_size=8)


def test_resume_keeps_block_boundaries_ep_and_muon_recipe():
    model, train = _model(), _train()
    schedule = {"recipe": schedule_recipe(train), "expert_parallel_degree": 8}
    info = {"dp": 8, "source_mesh": {"dp_replicate": 1, "dp_shard": 8, "ep": 8}, "schedule": schedule}
    assert _source_dp(info, model, train, 8, []) == 8
    with pytest.raises(ValueError, match="unchanged DP"):
        _source_dp(info, model, train, 16, [])
    with pytest.raises(ValueError, match="unchanged dp_shard"):
        _source_dp(info, _model(dp_replicate=2), train, 8, [])
    with pytest.raises(ValueError, match="expert_parallel_degree"):
        _source_dp(info, _model(ep=4), train, 8, [])
    with pytest.raises(ValueError, match="schedule.recipe"):
        _check_schedule(schedule, _train(muon_ns_steps=4), 20, 0, [])


def _tiny(cfg):
    target = nn.Module()
    target.projection = nn.Linear(64, 64, bias=False)
    target.router = nn.Module()
    target.router.gate = nn.Linear(64, 2, bias=False)
    experts = target.routed_experts = nn.Module()
    experts.w13 = GroupedLinear.Config(group_size=2, num_linears=2, in_features=64, out_features=32).build()
    experts.w2 = GroupedLinear.Config(group_size=2, in_features=32, out_features=64).build()
    with torch.no_grad():
        generator = torch.Generator().manual_seed(31)
        for param in target.parameters():
            param.normal_(std=0.1, generator=generator)
    # TorchTitan 0.5.0 clips ordinary CPU gradients without a PP or loss mesh.
    context = SimpleNamespace(pp_enabled=False, get_optional_mesh=lambda _: None)
    engine = TrainingEngine.__new__(TrainingEngine)
    engine.model_parts = [target]
    engine.num_completed_steps = 0
    engine.optim = cfg.optim.build(
        model_parts=[target], parallelism_context=context, training_steps=cfg.training.steps, pp_has_last_stage=True,
    )
    return SimpleNamespace(engine=engine, dataloader=SimpleNamespace(mm=False))


def _update(trainer):
    engine = trainer.engine
    (target,) = engine.model_parts
    before = {name: p.detach().clone() for name, p in target.named_parameters()}
    engine.optim.zero_grad()
    # Exercise dense and both packed expert kernels without a GPU grouped GEMM.
    x = target.projection(torch.eye(64)[:4])
    gate, up = torch.einsum("bi,epji->bepj", x, target.routed_experts.w13.weight).unbind(2)
    experts = torch.einsum("bej,eij->bei", nn.functional.silu(gate) * up, target.routed_experts.w2.weight)
    engine.loss = torch.einsum("be,bei->bi", target.router.gate(x).softmax(-1), experts).square().sum()
    engine.loss.backward()
    assert all(p.grad is not None for p in target.parameters())
    norm = nn.utils.get_total_norm([p.grad for p in target.parameters()], error_if_nonfinite=True)
    assert norm > 0
    torch.testing.assert_close(engine.optim_step(), norm)
    for name, param in target.named_parameters():
        assert param.isfinite().all() and not torch.equal(param, before[name])


def _state(engine):
    (target,) = engine.model_parts
    return {
        **target.state_dict(), "optimizer": engine.optim.optimizers, "lr_scheduler": engine.optim.lr_schedulers,
        "train_state": {"step": engine.num_completed_steps, "ntokens_seen": 1792 * engine.num_completed_steps},
    }


def test_mixed_grain_header_and_first_resumed_update(tmp_path, monkeypatch):
    # Run the original quintic kernels eagerly on CPU, including the 4D expert path.
    monkeypatch.setattr(muon, "_newton_schulz_compiled", muon._newton_schulz_impl)
    monkeypatch.setattr(muon, "_batched_newton_schulz_compiled", muon._batched_newton_schulz_impl)
    train = _train(implementation="for-loop")
    cfg = build_ordinary_config(_model(), train)
    bind_schedule(cfg, train, SimpleNamespace(main_steps=20, cfg=SimpleNamespace(calibration=0)))
    trainer = _tiny(cfg)
    _update(trainer)
    engine = trainer.engine
    schedule = {"recipe": schedule_recipe(train)}
    contract = ck.contract(engine.model_parts, engine.optim.optimizers.optimizers, 1, schedule)
    phase = ck.phase(trainer, schedule)
    for name, (kind, _) in contract[1].items():
        peak = 1e-5 if name == "router.gate.weight" else 0.02
        assert kind == ("AdamW" if name == "router.gate.weight" else "Muon")
        assert phase["lr"][name] == pytest.approx(peak * 2 / 5)
        assert phase["next_lr"][name] == pytest.approx(peak * 3 / 5)

    # Reuse the synthetic one-step data history. Only the model, optimizer
    # and schedule states here are from the live CPU engine.
    history = full(tmp_path / "history")
    envelope = {"dataloader": {"data_plan": b""}, "grain": {"snapshot": b""}}
    dcp.load(envelope, checkpoint_id=history, no_dist=True)
    info = pickle.loads(envelope["grain"]["snapshot"])
    info.update(
        model=set(contract[0]), params=set(contract[1]), contract=contract, schedule=schedule,
        lr=phase["lr"], phase=phase,
    )
    envelope["grain"]["snapshot"] = pickle.dumps(info)
    path = tmp_path / "step-1"
    dcp.save(_state(engine) | envelope, checkpoint_id=path, no_dist=True)
    (path / "steps.jsonl").write_bytes((history / "steps.jsonl").read_bytes())
    _, header = ck.header(path)
    assert header["contract"] == contract and header["phase"] == phase

    restored = _tiny(cfg)
    state = _state(restored.engine)
    dcp.load(state, checkpoint_id=path, no_dist=True)
    restored.engine.num_completed_steps = state["train_state"]["step"]
    assert ck.phase(restored, schedule) == phase
    restored_opts = restored.engine.optim.optimizers.optimizers
    assert ck.contract(restored.engine.model_parts, restored_opts, 1, schedule) == contract
    _update(trainer)
    _update(restored)
    assert engine.num_completed_steps == restored.engine.num_completed_steps == 2
    assert ck.phase(trainer, schedule) == ck.phase(restored, schedule)
    torch.testing.assert_close(
        engine.model_parts[0].state_dict(), restored.engine.model_parts[0].state_dict(), atol=0, rtol=0,
    )
    actual = restored.engine.optim.optimizers.state_dict()
    expected = engine.optim.optimizers.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if key.startswith("state."):
            torch.testing.assert_close(actual[key], value, atol=0, rtol=0)
        else:
            assert actual[key] == value

    block, adam = engine.optim.optimizers.optimizers
    target = engine.model_parts[0]
    for state, key in (
        (block.state[target.routed_experts.w13.weight], "momentum_buffer"),
        (adam.state[target.router.gate.weight], "exp_avg_sq"),
    ):
        with monkeypatch.context() as fault:
            fault.delitem(state, key)
            with pytest.raises(ValueError, match="inconsistent Grain FULL"):
                ck.contract(target, [block, adam], 2, schedule)
