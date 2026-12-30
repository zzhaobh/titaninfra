"""AdamW Grain FULL seals the ordered hash routing buffer independently of optimizer state."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from tests.test_grain_resume import _schedule_disk
from titaninfra.checkpointing import grain as ck
from titaninfra.models.deepseek_v4.config_registry import model_registry


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel-p3", "debugmodel-p3-32k", "debugmodel-p3-gather"])
def test_real_dense_prefix_shifts_only_the_persistent_table_owner(flavor):
    with torch.device("meta"):
        model = model_registry(flavor).build()
    schedule = ck._adamw_hash_routes([model])
    assert schedule == {"hash_routes": dict(layers=(1,), vocab=151936, experts=8, top_k=3)}
    key = "layers.1.feed_forward.router.tid2eid"
    assert ck._v4_hash_buffers([model], schedule) == {key: (None, (151936, 3), torch.long)}
    assert {k for k in model.state_dict() if k.endswith(".tid2eid")} == {key}
    with pytest.raises(ValueError):
        ck._hash_routes_digest([model], schedule)  # A shape-only model cannot attest the table's contents.


def _add_router(model, *, index=2, vocab=17):
    # Use the real router and its initializer, with a different dense prefix and vocabulary.
    spec = replace(model_registry("debugmodel").layers[1].feed_forward.router, vocab_size=vocab)
    block = nn.Module()
    block.feed_forward = nn.Module()
    router = block.feed_forward.router = spec.build()
    router.init_states(buffer_device=torch.device("cpu"))
    model.layers.add_module(str(index), block)
    ff = NS(router=spec, num_experts=spec.num_experts)
    model.config = NS(layers=[NS(feed_forward=None) for _ in range(index)] + [NS(feed_forward=ff)])
    return router


def _fixture():
    model = nn.Module()
    model.layers = nn.ModuleDict()
    router = _add_router(model)
    return model, router, ck._adamw_hash_routes([model])


def test_undeclared_missing_aliased_nonpersistent_or_invalid_tables_are_rejected():
    model, router, schedule = _fixture()
    assert ck._adamw_hash_routes([nn.Linear(2, 2)]) == {}
    assert schedule["hash_routes"]["layers"] == (2,)
    expected = ck._hash_routes_digest(model, schedule)
    table = router.tid2eid
    router.tid2eid = table.flip(1)
    assert ck._hash_routes_digest(model, schedule) != expected
    for invalid in (
        table.float(),
        table[:-1],
        torch.zeros_like(table),
        table + router.num_experts,
        table - router.num_experts,
    ):
        router.tid2eid = invalid
        with pytest.raises(ValueError):
            ck._hash_routes_digest(model, schedule)
    router.tid2eid = table
    model.other = router
    with pytest.raises(ValueError):
        ck._v4_hash_buffers(model, schedule)
    del model.other
    del router.tid2eid
    with pytest.raises(ValueError):
        ck._v4_hash_buffers(model, schedule)
    router.register_buffer("tid2eid", table, persistent=False)
    with pytest.raises(ValueError):
        ck._v4_hash_buffers(model, schedule)


def test_adamw_requires_exact_layer_and_optimizer_ownership():
    model, router, schedule = _fixture()
    routes = schedule["hash_routes"]
    for conflict in ("matrix_dist_muon", "mini_dist_muon", "kimi_vl_dist_muon", "lora", "model_parallel"):
        with pytest.raises(ValueError):
            ck._v4_hash_contract(schedule | {conflict: {}})
    for change in (dict(layers=(0,)), dict(layers=(2, 2)), dict(layers=(True,)), dict(experts=9), dict(top_k=20)):
        with pytest.raises(ValueError):
            ck._v4_hash_buffers(model, {"hash_routes": routes | change})
    with pytest.raises(ValueError):
        ck.contract(model, [torch.optim.Adam(model.parameters())], 0, schedule)
    router.layer_id += 1
    with pytest.raises(ValueError):
        ck._v4_hash_buffers(model, schedule)


def test_checkpoint_preserves_ordered_routes_and_next_update(tmp_path):
    from titaninfra.engine.grain import update

    def exercise(stack, start, restore, files):
        def build(attempt):
            trainer, choice, train = start(stack, None, attempt)
            model = trainer.engine.model_parts[0]
            router = _add_router(model)
            optimizer = trainer.engine.checkpointer.states["optimizer"]
            optimizer.param_groups[0]["params"].extend(router.parameters())
            return trainer, choice, train, router

        def advance(trainer, router):
            def step(t, it, u, metrics):
                for _ in range(u.gas):
                    next(it)
                manager = t.engine.checkpointer
                opt = manager.states["optimizer"]
                opt.zero_grad()
                ids = torch.arange(router.vocab_size)
                scores = torch.zeros(ids.numel(), router.num_experts)
                order = router._select_experts(scores, input_ids_T=ids)
                loss = sum(p.sum() for p in manager.states["model"].parameters()) * (1 + order[0, 0])
                loss.backward()
                opt.step()
                manager.states["lr_scheduler"].step()
                t.engine.num_completed_steps += 1

            update(trainer, step, iter(trainer.dataloader))

        owner, source, train, router = build(1)
        owner.transaction = tx = ck.Transaction(owner, source, train)
        sha = tx.validate(False)
        key = "layers.2.feed_forward.router.tid2eid"
        assert tx.contract[0][key] == (None, (17, 3), torch.long)
        assert key not in tx.contract[1]
        advance(owner, router)
        original = router.tid2eid.clone()
        router.tid2eid.copy_(original.flip(1))
        with pytest.raises(ValueError):
            tx.prepare(1)
        router.tid2eid.copy_(original)
        assert tx.save(1)
        advance(owner, router)

        resumed, saved, train, other = build(2)
        assert saved.info["hash_routes_sha256"] == sha and len(sha) == 64
        assert saved.info["schedule"]["hash_routes"] == dict(layers=(2,), vocab=17, experts=8, top_k=3)
        other.tid2eid.copy_(original.flip(1))
        restored = restore(resumed, saved, train)
        assert torch.equal(other.tid2eid, original)
        other.tid2eid.copy_(original.flip(1))
        with pytest.raises(ValueError, match="inconsistent Grain"):
            restored.validate(True)
        other.tid2eid.copy_(original)
        assert ck.peek(resumed) == saved.info["next"]
        advance(resumed, other)
        for key in ("model", "optimizer"):
            left = owner.engine.checkpointer.states[key].state_dict()
            right = resumed.engine.checkpointer.states[key].state_dict()
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        assert resumed.dataloader.state_dict() == owner.dataloader.state_dict()

    _schedule_disk(tmp_path, None, None, exercise=exercise)
