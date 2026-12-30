"""Grain validation still checks every loss when scalar logging is disabled."""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from titaninfra.data.grain_workers import Group
from titaninfra.engine.grain import DenseValidator


def _validate(group, *, scalars=False, first=1.0, steps=2):
    class Loader:
        index = 0
        closed = False
        info = NS(global_loss_tokens=1, global_input_tokens=1)

        def __iter__(self):
            for value in (first, 2.0):
                self.index += 1
                yield NS(
                    labels=torch.tensor([1, -100]),
                    to_input_dict=lambda device, x=value: torch.tensor(x, device=device),
                )

        def close(self):
            self.closed = True

    class Model(torch.nn.Module):
        def preprocess_inputs(self, x, **kwargs):
            return x, torch.ones_like(x), {}, {}

        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            return self.weight * x

    dl = Loader()
    dl.group = group
    model = Model()
    model.weight = torch.nn.Parameter(torch.ones(()))
    processor = Mock(scalars_enabled=scalars, ntokens_since_last_log=0)
    loss = Mock(side_effect=lambda x, y: (x * y, {}))
    validator = NS(
        dl_config=NS(build=lambda **kwargs: dl),
        dp_world_size=group.size,
        dp_rank=group.rank,
        tokenizer=None,
        seq_len=1,
        num_tokens_per_microbatch=1,
        vision_processor=None,
        metrics_processor=processor,
        parallelism_context=NS(activate_spmd=nullcontext),
        parallelism=None,
        loss_fn=loss,
        config=NS(steps=steps),
    )
    try:
        DenseValidator.validate(validator, [model], 17)
        return processor
    finally:
        assert dl.closed and model.training
        assert dl.index == loss.call_count == 2
        if not scalars:
            assert not processor.mock_calls and processor.ntokens_since_last_log == 0


def test_validation_tps_counts_local_slots_without_changing_supervision():
    processor = _validate(Group(), scalars=True)
    assert processor.ntokens_since_last_log == 4
    processor.log_validation.assert_called_once_with(
        loss=1.5, step=17, extra_metrics={"validation_metrics/weight_sum": 2.0}
    )


def test_validation_without_scalars_reads_only_one_finite_flag(monkeypatch):
    group = Group()
    group.host_only = True
    group.collect = Mock(side_effect=AssertionError("unexpected validation metrics collective"))
    reads = []
    as_bool = torch.Tensor.__bool__

    def check_flag(value):
        reads.append((value.dtype, value.shape))
        return as_bool(value)

    def reject_read(*args):
        pytest.fail("validation read a scalar loss or weight")

    monkeypatch.setattr(torch.Tensor, "__bool__", check_flag)
    monkeypatch.setattr(torch.Tensor, "__float__", reject_read)
    monkeypatch.setattr(torch.Tensor, "item", reject_read)
    _validate(group)
    assert reads == [(torch.bool, ())]
    group.collect.assert_not_called()


def _worker(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = Group()
        group.control = dist.group.WORLD
        for host_only in (True, False):
            group.host_only = host_only
            for scalars in (False, True):
                # A clean last batch must not hide the earlier failure on the other rank.
                with pytest.raises(ValueError, match="rank 1: RuntimeError: Nonfinite Grain validation loss"):
                    _validate(group, scalars=scalars, first=float("nan") if rank else 1.0)
            with pytest.raises(ValueError, match="rank 1: ValueError: invalid Grain validation horizon"):
                _validate(group, steps=3 if rank else 2)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_validation_failures_reach_all_gloo_ranks(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
