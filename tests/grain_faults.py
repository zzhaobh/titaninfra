"""CUDA_VISIBLE_DEVICES= torchrun --standalone --nproc-per-node=2 tests/grain_faults.py"""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

from titaninfra.data.grain_workers import Group
from titaninfra.engine import grain


def validation(group):
    class Loader:
        index = 0
        closed = False
        info = NS(global_input_tokens=2, global_loss_tokens=2)

        def close(self):
            self.closed = True

        def __iter__(self):
            for i in range(2):
                group.agree(lambda i=i: i)
                self.index += 1
                yield NS(to_input_dict=lambda device: torch.ones(1))

    dl = Loader()
    dl.group = group

    class Model(torch.nn.Linear):
        def preprocess_inputs(self, x, **kwargs):
            if group.rank:
                raise RuntimeError("bad eval")
            return x, x, {}, dict(loss_weights=x)

    model = Model(1, 1)
    v = NS(
        dl_config=NS(build=lambda **kw: dl),
        dp_world_size=2,
        dp_rank=group.rank,
        tokenizer=None,
        seq_len=1,
        num_tokens_per_microbatch=1,
        vision_processor=None,
        metrics_processor=NS(reset=lambda: None),
        parallelism_context=NS(activate_spmd=nullcontext),
        loss_fn=lambda *args, **kw: (torch.tensor(1.0), {}),
        parallelism=None,
        config=NS(steps=2),
    )
    with pytest.raises(ValueError, match="bad eval"):
        grain.DenseValidator.validate(v, [model], 7)
    assert model.training and dl.closed and dl.index == 1
    dist.barrier()


def fault(group, logging, staging):
    calls = []

    def wait():
        calls.append("wait")
        if staging and group.rank:
            raise RuntimeError("bad staging")

    def clip(*args, **kw):
        calls.append("clip")
        norm = torch.tensor(1.0)
        dist.all_reduce(norm)
        return norm

    def old_step():
        wait()
        clip()
        step()

    def step():
        calls.append(1)
        if group.rank:
            raise RuntimeError("bad optimizer")
        engine.num_completed_steps += 1
        return torch.tensor(1.0)

    def forward(**kwargs):
        dist.barrier()
        calls.append("forward_backward")
        return NS(loss=torch.tensor(0.5), num_flops=1)

    batch = NS(
        model_kwargs={"loss_kwargs": {"loss_weights": torch.ones(1)}},
        loss_token_counts=torch.tensor(1),
        routing_token_counts=torch.tensor([1]),
    )
    u = NS(
        step=0,
        gas=1,
        global_input_tokens=2,
        global_loss_tokens=2,
        rank_inputs=(1, 1),
        rank_losses=(1, 1),
        physical_slots=2,
    )
    dl = NS(group=group, prepare_step=lambda: u, index=0, batches=[batch], commit=lambda x: pytest.fail("commit"))
    engine = NS(
        num_completed_steps=0,
        device="cpu",
        optim_step=old_step,
        checkpointer=NS(maybe_wait_for_staging=wait),
        loss=torch.tensor(0.5),
        forward_backward=forward,
        optim=NS(
            lr_schedulers=NS(get_metrics=lambda: {}, step=lambda: None),
            optimizers=NS(step=step),
            ema=None,
            gradient_clipper=NS(clip_grad_norm_=clip),
            parameters=[],
            config=NS(max_norm=1.0),
            parallelism_context=NS(get_optional_mesh=lambda name: None),
            _is_first_step_call=False,
        ),
    )
    metrics = NS(
        should_log=lambda s: logging,
        step_last_log=0,
        reset=lambda: None,
        flush=lambda: calls.append("flush"),
        log_async=lambda *args, **kwargs: pytest.fail("queued metrics for a failed optimizer update"),
    )
    trainer = NS(engine=engine, dataloader=dl, metrics_processor=metrics, _local_num_flops_since_last_log=0)
    with pytest.raises(ValueError, match="bad staging" if staging else "bad optimizer"):
        grain.update(trainer, grain.dense_step, iter([batch]))
    with pytest.raises(RuntimeError, match="failed attempt"):
        grain.update(trainer, grain.dense_step, iter([batch]))
    assert calls == ["forward_backward", "flush", "wait"] + ([] if staging else ["clip", 1])
    assert dl.index == 0
    dist.barrier()


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=10))
    try:
        group = Group()
        validation(group)
        for staging in (True, False):
            for logging in (True, False):
                fault(group, logging, staging)
        print("PASS", group.rank)
    finally:
        dist.destroy_process_group()
