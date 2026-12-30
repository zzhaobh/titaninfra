"""Grain FULL retains component-frozen layer parameters and one tied optimizer owner."""

from types import SimpleNamespace

import pytest
import torch

from tests.conftest import make_test_train_config
from tests.test_gemma4_upstream_regression import _small_config
from tests.test_grain_resume import _schedule_disk
from titaninfra.checkpointing import grain as ck
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.vision_optimizer import bind_trainable_clipping
from titaninfra.models.gemma4 import model_registry
from titaninfra.planning.ownership import resolve_parameter_ownership


def test_debugmodel_scalar_owners_and_tied_embedding():
    train = make_test_train_config()
    spec = model_registry("debugmodel")
    with torch.device("meta"):
        model = spec.build()
    plan = resolve_parameter_ownership([model])
    active = plan.apply([model])
    optim = _build_optimizer_config(train, [], model_spec=spec).build(model_parts=[model])
    # TorchTitan Optim snapshots all parameters before building its optimizer container.
    outer = SimpleNamespace(parameters=list(model.parameters()), optimizers=optim)
    bind_trainable_clipping(outer, [model])
    assert {id(p) for p in outer.parameters} == {id(p) for p in active}
    plan.verify([model], optim, clipping=outer.parameters)
    schedule = {"recipe": ck._schedule_recipe(train), **ck._layer_schedule(spec, train)}
    assert schedule["frozen_layer_scalar"] == dict(name="layer_scalar", layers=6, tied=True)
    layout, groups = ck.contract(model, optim.optimizers, 0, schedule)
    assert set(plan.frozen) == {f"layers.{i}.layer_scalar" for i in range(6)}
    for name in plan.frozen:
        assert layout[name] == (name, (1,), torch.float32)
    assert set(layout) == set(model.state_dict())
    assert set(groups) == set(plan.trainable)
    assert layout["lm_head.weight"] == layout["tok_embeddings.weight"]
    assert "tok_embeddings.weight" in groups and "lm_head.weight" not in groups


def test_scalar_requires_component_declaration_and_exact_live_ownership():
    spec = _small_config()
    model = spec.build()
    train = make_test_train_config()
    schedule = {"recipe": ck._schedule_recipe(train), **ck._layer_schedule(spec, train)}
    optimizer = torch.optim.AdamW(resolve_parameter_ownership([model]).apply([model]))

    def check(settings=schedule):
        return ck.contract(model, [optimizer], 0, settings)

    layout, _ = check()
    declaration = schedule["frozen_layer_scalar"]
    frozen = {"layers.0.layer_scalar"}
    for bad in ({"recipe": schedule["recipe"]}, {**schedule, "dense_freeze": ["layer_scalar"]}):
        with pytest.raises(ValueError):
            check(bad)
    for changes in ({"layers": 2}, {"layers": True}, {"tied": False}, {"name": "other"}):
        with pytest.raises(ValueError):
            check({**schedule, "frozen_layer_scalar": {**declaration, **changes}})
    for owner, shape, dtype in (
        ("layers.0.layer_scalar", (2,), torch.float32),
        ("layers.0.layer_scalar", (1,), torch.long),
        ("tok_embeddings.weight", (1,), torch.float32),
    ):
        malformed = {**layout, "layers.0.layer_scalar": (owner, shape, dtype)}
        with pytest.raises(ValueError):
            ck._check_layer_scalars(malformed, frozen, declaration)
    scalar = model.layers["0"].layer_scalar
    scalar.grad = torch.ones_like(scalar)
    with pytest.raises(ValueError):
        check()
    scalar.grad = None
    optimizer.state[scalar] = {}
    with pytest.raises(ValueError):
        check()
    del optimizer.state[scalar]
    optimizer.param_groups[0]["params"].append(scalar)
    with pytest.raises(ValueError):
        check()
    scalar.requires_grad_(True)
    with pytest.raises(ValueError):
        check()
    scalar.requires_grad_(False)
    optimizer.param_groups[0]["params"].pop()
    extra = optimizer.param_groups[0]["params"].pop()
    with pytest.raises(ValueError):
        check()
    extra.requires_grad_(False)
    with pytest.raises(ValueError):
        check()


def test_full_preserves_scalar_and_tied_state_through_next_update(tmp_path, monkeypatch):
    from titaninfra.engine.grain import update

    def exercise(stack, start, restore, files):
        def build(attempt):
            trainer, choice, train = start(stack, None, attempt)
            trainer.config.model = spec = _small_config()
            # The disk harness captures the ModuleDict in its DCP callbacks.
            model = trainer.engine.model_parts[0]
            model.clear()
            model.update(dict(spec.build().named_children()))
            with torch.no_grad():
                for i, p in enumerate(model.parameters(), 1):
                    p.fill_(i / 128 if attempt == 1 else -1)
            opt = trainer.engine.checkpointer.states["optimizer"]
            opt.param_groups[0]["params"] = list(resolve_parameter_ownership([model]).apply([model]))
            return trainer, choice, train

        def advance(trainer):
            def step(t, it, u, metrics):
                for _ in range(u.gas):
                    next(it)
                states = t.engine.checkpointer.states
                opt, model = states["optimizer"], states["model"]
                opt.zero_grad(set_to_none=True)
                scalar = model.layers["0"].layer_scalar
                loss = sum(p.square().mean() for p in model.parameters() if p.requires_grad)
                (loss * scalar).sum().backward()
                assert scalar.grad is None and model.tok_embeddings.weight.grad is not None
                opt.step()
                assert scalar not in opt.state
                states["lr_scheduler"].step()
                t.engine.num_completed_steps += 1

            update(trainer, step, iter(trainer.dataloader))

        owner, choice, train = build(1)
        owner.transaction = tx = ck.Transaction(owner, choice, train)
        tx.validate(False)
        advance(owner)
        model = owner.engine.model_parts[0]
        optimizer = owner.engine.checkpointer.states["optimizer"]
        embedding = model.tok_embeddings.weight
        state = optimizer.state.pop(embedding)
        with pytest.raises(ValueError):
            ck.contract(model, [optimizer], 1, tx.schedule)
        optimizer.state[embedding] = state
        assert tx.save(1)
        advance(owner)

        resumed, saved, train = build(2)
        assert saved.info["frozen"] == {"layers.0.layer_scalar"}
        keys = ck.extents(saved.path)
        assert {"tok_embeddings.weight", "lm_head.weight", "layers.0.layer_scalar"} <= keys.keys()
        assert "optimizer.state.tok_embeddings.weight.step" in keys
        assert not any(
            k.startswith(("optimizer.state.lm_head.weight.", "optimizer.state.layers.0.layer_scalar.")) for k in keys
        )
        for extra in ("lm_head.weight", "layers.0.layer_scalar"):
            corrupted = {
                **keys,
                f"optimizer.param_groups.{extra}.lr": keys["optimizer.param_groups.tok_embeddings.weight.lr"],
            }
            with monkeypatch.context() as patch:
                patch.setattr(ck, "extents", lambda path, entries=corrupted: entries)
                with pytest.raises(ValueError, match="inconsistent Grain"):
                    ck.header(saved.path)
        restore(resumed, saved, train)
        restored = resumed.engine.model_parts[0]
        assert restored.tok_embeddings.weight is restored.lm_head.weight
        assert torch.equal(restored.layers["0"].layer_scalar, model.layers["0"].layer_scalar)
        assert ck.peek(resumed) == saved.info["next"]
        advance(resumed)
        for key in ("model", "optimizer"):
            left = owner.engine.checkpointer.states[key].state_dict()
            right = resumed.engine.checkpointer.states[key].state_dict()
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        assert resumed.dataloader.state_dict() == owner.dataloader.state_dict()

    _schedule_disk(tmp_path, None, None, exercise=exercise)
