"""Native Grain FULL seals for multi-stage models and tensor-sharded weights."""

import json
from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.grain_train_support import recipe
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from tests.test_grain_resume import setup
from titaninfra.checkpointing import grain as ck

_NAMES = ("tok_embeddings", "layers", "norm", "lm_head")


class _Engine(NS):
    def state_dict(self):
        return {"step": self.num_completed_steps, "ntokens_seen": 0}

    def load_state_dict(self, state):
        self.num_completed_steps = state["step"]


class _RenamedMatrixLeaf(NS):
    """No dependency on a particular optimizer subclass or a GPU mesh."""


@pytest.mark.parametrize(
    ("layout", "foreach", "key", "wire"),
    [
        ("loop", False, "mini_dist_muon", "Inkling2DistMuon"),
        ("loop", True, "mini_dist_muon", "Inkling2DistMuon"),
        ("kimi_vl", False, "kimi_vl_dist_muon", "KimiVLDistMuon"),
    ],
)
def test_dist_muon_grain_binds_layout_and_preserves_v1_momentum(layout, foreach, key, wire):
    model = torch.nn.ModuleDict({"dense": torch.nn.Linear(4, 2, bias=False)})
    if layout == "kimi_vl":
        model.vision_encoder = torch.nn.Linear(2, 2).requires_grad_(False)
    param = model.dense.weight
    leaf = _RenamedMatrixLeaf(
        dist_muon_layout=layout,
        dist_muon_foreach=foreach,
        ns_backend="titaninfra",
        ns_dtype=torch.bfloat16,
        compile_ns=False,
        param_groups=[dict(params=[param], param_names=["dense.weight"], lr=0.2)],
        state={param: {"momentum_buffer": torch.ones_like(param)}},
    )
    schedule = {
        "recipe": ck._schedule_recipe(recipe(steps=2)),
        key: {"compile_ns": False, "muon": {"muon_ns_dtype": "bf16"}},
    }
    initial = ck.contract(model, [leaf], 0, schedule)
    assert initial[1] == {"dense.weight": (wire, {})}
    assert ck.contract(model, [leaf], 1, schedule) == initial
    for edit in (
        dict(ns_backend="torchtitan"),
        dict(ns_dtype=torch.float32),
        dict(compile_ns=True),
        dict(compile_ns=0),
        dict(dist_muon_layout="mla_kda"),
        dict(dist_muon_layout="unknown"),
        dict(dist_muon_layout=None),
    ):
        with pytest.raises(ValueError):
            ck.contract(model, [_RenamedMatrixLeaf(**(vars(leaf) | edit))], 0, schedule)
    leaf.param_groups[0]["param_names"] = ["another.weight"]
    with pytest.raises(ValueError):
        ck.contract(model, [leaf], 0, schedule)


def test_dist_muon_grain_recovers_the_same_full_names_across_recompute_wrappers():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    dense = torch.nn.Linear(4, 2, bias=False)
    dense.register_buffer("expert_bias_E", torch.ones(2))
    dense.load_balance_coeff = 0.0
    dense.freeze_expert_bias = True
    model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([dense])})
    name = "layers.0.weight"
    leaf = _RenamedMatrixLeaf(
        dist_muon_layout="loop",
        ns_backend="titaninfra",
        compile_ns=False,
        param_groups=[dict(params=[dense.weight], param_names=[name], lr=0.2)],
    )
    schedule = {"mini_dist_muon": {"compile_ns": False}}
    unwrapped = ck.contract(model, [leaf], 0, schedule)
    model.layers[0] = checkpoint_wrapper(dense)
    raw = "layers.0._checkpoint_wrapped_module.weight"
    assert ck._named_parameters(model)[0][0] == raw
    assert ck.contract(model, [leaf], 0, schedule) == unwrapped
    assert ck._bias_schedule(model, NS(moe_bias_schedule=None), 2, checkpoint_schedule=schedule) == {
        "layers.0.expert_bias_E": ()
    }
    scheduler = NS(optimizer=leaf, last_epoch=0, base_lrs=[0.2], lr_lambdas=[lambda _: 1.0], host_lrs=[0.2])
    optim = NS(lr_schedulers=NS(schedulers=[scheduler], get_metrics=lambda: {"lr/Inkling2DistMuon": 0.2}))
    trainer = NS(engine=NS(model_parts=[model], num_completed_steps=0, optim=optim))
    phase = ck.phase(trainer, schedule)
    assert phase["lr"] == phase["next_lr"] == {name: 0.2}
    leaf.param_groups[0]["param_names"] = [raw]
    with pytest.raises(ValueError):
        ck.contract(model, [leaf], 0, schedule)


def test_dist_muon_grain_rejects_duplicate_canonical_parameters():
    dense = torch.nn.Linear(4, 2, bias=False)
    dense._checkpoint_wrapped_module = torch.nn.Linear(4, 2, bias=False)
    model = torch.nn.ModuleDict({"dense": dense})
    assert len(ck._named_parameters(model)) == 2
    with pytest.raises(ValueError, match="Duplicate Grain checkpoint parameter name"):
        ck._named_parameters(model, schedule={"mini_dist_muon": {}})


def test_stage_ownership_requires_matching_copies_and_disjoint_parameter_names():
    group = NS(size=4, collect=lambda fn: [(0, fn()[1]), (1, "b"), (0, "a"), (1, "b")])
    assert ck._pipeline_values(group, 2, 0, lambda: "a") == ["a", "b"]
    with pytest.raises(ValueError):
        ck._pipeline_values(group, 2, 0, lambda: "wrong")
    with pytest.raises(ValueError):
        ck._pipeline_values(group, 2, 1, lambda: "b")
    with pytest.raises(ValueError):
        ck._disjoint_maps([{"x": 1}, {"x": 1}])
    one, two = [torch.nn.Linear(2, 2) for _ in range(2)]
    with pytest.raises(ValueError):
        ck.contract([one, two], [torch.optim.AdamW([*one.parameters(), *two.parameters()])], 0)
    with pytest.raises(ValueError):
        ck.contract([torch.nn.ModuleDict({"one": one}), torch.nn.ModuleDict({"two": one})], [], 0)


def test_pipeline_merge_checks_clocks_and_per_parameter_lrs():
    def record(k, lr):
        phase = dict(metrics={"clock": 1}, lr={k: lr}, next_lr={k: lr / 2})
        return dict(step=1, params={"x", "y"}, model={k}, phase=phase)

    a, b = record("x", 0.1), record("y", 0.2)
    header = ck._merge_prepared([a, b])
    assert header["model"] == {"x", "y"}
    assert header["phase"]["lr"] == {"x": 0.1, "y": 0.2}
    assert header["phase"]["next_lr"] == {"x": 0.05, "y": 0.1}
    with pytest.raises(ValueError):
        ck._merge_prepared([a, {**b, "step": 2}])
    with pytest.raises(ValueError):
        ck._merge_prepared([a, a])
    b["phase"]["metrics"]["clock"] = 2
    with pytest.raises(ValueError):
        ck._merge_prepared([a, b])


def test_model_parallel_header_rejects_moved_aliases_and_forged_dimensions():
    identity = dict(
        tp=2,
        cp=2,
        pp=2,
        pipeline_parallel_schedule="GPipe",
        num_pp_microbatches=2,
        enable_sequence_parallel=True,
        stages=((("alias", "x"),), (("y",),)),
    )
    layout = {key: (owner, (2, 2), torch.float32) for key, owner in (("alias", "x"), ("x", "x"), ("y", "y"))}
    ck._check_model_parallel(identity, dp=2, world_size=16, layout=layout)
    for changed in (
        dict(stages=((("x",),), (("alias", "y"),))),
        dict(stages=((("alias", "x"),), (("x", "y"),))),
        dict(stages=((("alias", "x"),), (("y",), ("z",)))),
        dict(tp=1),
        dict(num_pp_microbatches=True),
        dict(enable_sequence_parallel=1),
    ):
        with pytest.raises(ValueError):
            ck._check_model_parallel({**identity, **changed}, dp=2, world_size=16, layout=layout)


def _local_parts(rank, pp, mesh):
    from torch.distributed.tensor import Shard, distribute_tensor

    # With LoopedBFS each pipeline rank owns two nonadjacent stages. The
    # optimizer sees their native FQNs, just as in flattened model storage.
    layers = torch.nn.ModuleDict()
    for index, name in enumerate(_NAMES):
        if index % pp != rank % pp:
            continue
        layer = torch.nn.Linear(2, 4, bias=False)
        weight = torch.arange(8, dtype=torch.float32).reshape(4, 2) + 10 * index
        if mesh is not None:
            weight = distribute_tensor(weight, mesh, [Shard(0)])
        layer.weight = torch.nn.Parameter(weight)
        layers[name] = layer
    parts = [torch.nn.ModuleDict({k: v}) for k, v in layers.items()] if pp > 1 else [layers]
    return layers, parts


def _roundtrip(root, source, rank, ctx, mesh, attempt, *, reverse=False):
    from torch.distributed.tensor import DTensor
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.grain import update
    from titaninfra.optimizers.resume import LRSchedulersContainer as LR

    parallelism = ParallelismConfig(
        data_parallel_shard_degree=1,
        tensor_parallel_degree=ctx.tp,
        pipeline_parallel_degree=ctx.pp,
        pipeline_parallel_schedule="LoopedBFS" if ctx.pp > 1 else "1F1B",
        num_pp_microbatches=ctx.pp,
        enable_sequence_parallel=False,
    )
    train = recipe(steps=2, optimizer={"implementation": "for-loop"})
    choice = ck.select(train, setup(root))
    model, parts = _local_parts(rank, ctx.pp, mesh)
    if reverse:
        parts.reverse()
    opt = _build_optimizer_config(train, []).build(model_parts=parts)
    schedule = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
    lr = LR(schedule, optimizers=opt.optimizers, training_steps=2)
    loader = config(source, global_batch_size=2, steps=2, tp=ctx.tp, pp=ctx.pp, num_pp_microbatches=ctx.pp)
    dl = loader.build(
        dp_world_size=1,
        dp_rank=0,
        parallelism_context=ctx,
        tokenizer=None,
        vision_processor=None,
        max_context_length=896,
        num_tokens_per_microbatch=896,
    )

    def advance(trainer, it, plan, metrics):
        for _ in range(plan.gas):
            next(it)
        opt.zero_grad()
        for param in model.parameters():
            param.grad = param.detach() + (plan.step + 1)
        opt.step()
        lr.step()
        engine.num_completed_steps += 1

    def snapshot():
        def copy(x):
            if isinstance(x, DTensor):
                x = x.to_local()
            return x.detach().clone() if torch.is_tensor(x) else x

        states = {p: state for optimizer in opt.optimizers for p, state in optimizer.state.items()}
        assert set(states) == set(model.parameters())
        return dict(
            model={name: copy(p) for name, p in model.named_parameters()},
            optimizer={
                name: {key: copy(value) for key, value in states[p].items()} for name, p in model.named_parameters()
            },
            phase=ck.phase(trainer),
            next=ck.peek(trainer),
        )

    engine = _Engine(
        model_parts=parts,
        optim=NS(lr_schedulers=lr),
        num_completed_steps=0,
        parallelism_context=ctx,
    )
    with ExitStack() as stack:
        stack.callback(dl.close)
        engine.checkpointer = TitanInfraCheckpointManager.Config(
            folder=str(root / "checkpoints"),
            keep_latest_k=0,
            interval=1,
            last_save_model_only=False,
            last_save_in_hf=False,
        ).build(
            model_parts=parts,
            optimizers=opt,
            lr_schedulers=lr,
            ema=None,
            sd_adapter=None,
            extra_states={"train_state": engine, "dataloader": dl},
        )
        stack.callback(engine.checkpointer.close)
        events = stack.enter_context((root / f"events-{rank}-{attempt}").open("w"))
        trainer = NS(
            engine=engine,
            dataloader=dl,
            grain_key=json.loads(dl.state_dict()["data_plan"])["planner"]["key"],
            config=NS(training=NS(steps=2), optim=NS(lr_scheduler=schedule), parallelism=parallelism),
            output=NS(identity=NS(run_id="run", attempt=attempt)),
            events=events,
        )
        if reverse:
            with pytest.raises(ValueError, match="lineage"):
                ck.Transaction(trainer, choice, train)
            return None
        trainer.transaction = tx = ck.Transaction(trainer, choice, train)
        tx.validate(tx.load(engine.checkpointer.load))
        all_keys = {k + ".weight" for k in _NAMES}
        assert set(tx.contract[0]) == set(tx.contract[1]) == all_keys
        if attempt == 1:
            assert choice.info is None
            update(trainer, advance, iter(dl))
            assert tx.save(1)
        else:
            assert choice.info["model"] == choice.info["params"] == all_keys
            assert choice.info["source_mesh"] == dict(dp_replicate=1, dp_shard=1, ep=1)
            assert choice.info["world_size"] == 2 and choice.info["dp"] == 1
            assert ck.peek(trainer) == choice.info["next"]
        a = snapshot()
        if attempt == 3:
            return a
        update(trainer, advance, iter(dl))
        b = snapshot()
        if attempt == 2:
            assert tx.save(2, last_step=True)
        return a, b


def _worker(rank, root, source):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401
    from torchtitan.distributed.parallelism_context import ParallelismContext

    def compare(actual, expected):
        assert actual["next"] == expected["next"]
        assert actual["phase"] == expected["phase"]
        for key in ("model", "optimizer"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        for tp, pp in ((1, 2), (2, 1)):
            ctx = ParallelismContext(
                dp_replicate=1, dp_shard=1, cp=1, tp=tp, pp=pp, ep=1, world_size=2, enable_sequence_parallel=False
            )
            with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
                ctx.build_mesh()
            mesh = dist.init_device_mesh("cpu", (2,), mesh_dim_names=("tp_test",)) if tp > 1 else None
            args = (root / f"tp{tp}-pp{pp}", source, rank, ctx, mesh)
            control = _roundtrip(*args, 1)
            if pp > 1:
                _roundtrip(*args, 2, reverse=True)
            resumed = _roundtrip(*args, 2)
            for record, expected in zip(resumed, control, strict=True):
                compare(record, expected)
            second = _roundtrip(*args, 3)
            compare(second, control[1])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_local_pipeline_stages_and_tp_shards_save_and_restore_twice(tmp_path):
    for tp, pp in ((1, 2), (2, 1)):
        (tmp_path / f"tp{tp}-pp{pp}/checkpoints").mkdir(parents=True)
    source = stream(tmp_path, [ch * 897 for ch in "abcd"], pack_strategy="no_pack").config
    torch.multiprocessing.spawn(_worker, args=(tmp_path, source), nprocs=2, join=True)
