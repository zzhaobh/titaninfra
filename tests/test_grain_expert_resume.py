"""Reshard a committed Grain FULL checkpoint from two CPU expert ranks to one."""

import json
from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict, set_optimizer_state_dict
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer as LR

from tests.grain_train_support import recipe
from tests.test_grain_loader import config
from tests.test_grain_plan import stream
from tests.test_grain_resume import setup
from titaninfra.checkpointing import grain as ck
from titaninfra.engine.grain import update


def _run(root, source, rank=None):
    sharded = rank is not None
    torch.manual_seed(82)
    model = torch.nn.ModuleDict(
        {key: torch.nn.Linear(2, 2, bias=False) for key in ("lm_head", "tok_embeddings", "norm")}
    )
    model["layers"] = torch.nn.ModuleList([torch.nn.Module()])
    moe = model["layers"][0].feed_forward = torch.nn.Module()
    moe.experts = torch.nn.Module()
    moe.load_balance_coeff = 0.001
    moe.freeze_expert_bias = False
    moe.register_buffer("expert_bias_E", torch.arange(4, dtype=torch.float32))
    values = torch.arange(32, dtype=torch.float32).reshape(4, 2, 4) / 32
    if sharded:
        mesh = dist.init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
        values = distribute_tensor(values, mesh, [Shard(0)])
        assert values.to_local().shape == (2, 2, 4)
        assert values.to_local()[0, 0, 0].item() == rank / 2
    moe.experts.w1 = torch.nn.Parameter(values)
    train = recipe(steps=2)
    choice = ck.select(train, setup(root))
    opt = torch.optim.AdamW(model.parameters(), lr=train.optimizer.lr, foreach=False)
    sched = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
    lr = LR(sched, optimizers=[opt], training_steps=2)
    options = StateDictOptions(flatten_optimizer_state_dict=True)
    cfg = config(source, global_batch_size=2, steps=2)
    dl = cfg.build(
        dp_world_size=2 if sharded else 1,
        dp_rank=rank or 0,
        tokenizer=None,
        vision_processor=None,
        max_context_length=896,
        num_tokens_per_microbatch=896,
    )

    def states():
        return dict(
            **model.state_dict(),
            optimizer=get_optimizer_state_dict(model, opt, options=options),
            lr_scheduler=lr.state_dict(),
            train_state=dict(step=engine.num_completed_steps, ntokens_seen=0),
            grain=trainer.transaction.state_dict(),
            dataloader=dl.state_dict(),
        )

    def load(target, checkpoint_id, **kwargs):
        data = states()
        dcp.load(data, checkpoint_id=checkpoint_id, no_dist=True)
        model.load_state_dict({k: data[k] for k in model.state_dict()})
        set_optimizer_state_dict(model, opt, data["optimizer"], options=options)
        lr.load_state_dict(data["lr_scheduler"])
        engine.num_completed_steps = data["train_state"]["step"]
        dl.load_state_dict(data["dataloader"])
        target["grain"].load_state_dict(data["grain"])

    manager = NS(
        folder=root / "checkpoints",
        states=dict(model=model, optimizer=opt, lr_scheduler=lr, train_state={}, dataloader=dl),
        _load_checkpoint=load,
        _should_save=lambda *_: True,
        _flattened_model_states_sd=states,
    )
    engine = NS(model_parts=[model], optim=NS(lr_schedulers=lr), num_completed_steps=0, checkpointer=manager)

    def step(trainer, it, u, metrics):
        for _ in range(u.gas):
            next(it)
        opt.zero_grad()
        for param in model.parameters():
            param.grad = param.detach() + (u.step + 1)
        opt.step()
        lr.step()
        moe.expert_bias_E.add_(u.step + 1)
        engine.num_completed_steps += 1

    def compare(index):
        param = moe.experts.w1
        state = opt.state[param]
        assert state["step"].item() == index == dl.index == engine.num_completed_steps
        tensors = {
            "weight": param.detach(),
            "exp_avg": state["exp_avg"],
            "exp_avg_sq": state["exp_avg_sq"],
            "bias": moe.expert_bias_E,
        }
        logical = {k: v.full_tensor() if isinstance(v, DTensor) else v for k, v in tensors.items()}
        path = root / f"reference-{index}.pt"
        if sharded:
            for key in ("weight", "exp_avg", "exp_avg_sq"):
                assert not torch.equal(*logical[key].chunk(2))
            if rank == 0:
                torch.save(logical, path)
        else:
            torch.testing.assert_close(logical, torch.load(path, weights_only=True), atol=0, rtol=0)

    with ExitStack() as stack:
        stack.callback(dl.close)
        events = stack.enter_context((root / f"events-{rank}").open("w"))
        trainer = NS(
            engine=engine,
            dataloader=dl,
            grain_key=json.loads(dl.state_dict()["data_plan"])["planner"]["key"],
            config=NS(training=NS(steps=2), optim=NS(lr_scheduler=sched)),
            output=NS(identity=NS(run_id="run", attempt=1 if sharded else 2)),
            events=events,
        )
        trainer.transaction = tx = ck.Transaction(trainer, choice, train)
        if sharded:
            update(trainer, step, iter(dl))
            assert tx.save(1)
        else:
            assert choice.info["dp"] == 2
            tx.read(manager.states, choice.path, from_hf=False)
            tx.validate(True)
            assert ck.peek(trainer) == choice.info["next"]
        compare(1)
        update(trainer, step, iter(dl))
        compare(2)
        if not sharded:

            def event(name):
                return json.loads((root / name).read_text().splitlines()[-1])

            ref, actual = event("events-0"), event("events-None")
            assert ref["gas"] == 1 and actual["gas"] == 2
            for key in ("plan_digest", "realized_digest", "coordinates", "occurrences", "logical"):
                assert ref[key] == actual[key]


def _worker(rank, root, source):
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        _run(root, source, rank)
    finally:
        dist.destroy_process_group()


def test_expert_resume(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    source = stream(tmp_path, [ch * 897 for ch in "abcd"], pack_strategy="no_pack").config
    torch.multiprocessing.spawn(_worker, args=(tmp_path, source), nprocs=2)
    _run(tmp_path, source)
