"""Real two-process CPU DTensors, using the unsharded TorchTitan merge as oracle."""

import time
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor

from tests.rl.test_lora_publication import _Adapter, _optimizer, _trainer
from tests.test_lora_checkpoint import LORA
from titaninfra.lora_export import verify_lora_base
from titaninfra.rl.lora_publication import merged_lora_publication
from titaninfra.rl.lora_snapshot import sharded_lora_publication


class _DropBuffer(_Adapter):
    def from_hf(self, state, *, is_quantized_layout):
        result = super().from_hf(state, is_quantized_layout=is_quantized_layout)
        result.pop("offset", None)
        return result


def _reference():
    model, options = _trainer()
    model.register_parameter("embedding_alias", model.embedding.weight)
    model.register_buffer("offset_alias", model.offset)
    model.register_buffer("scratch", torch.ones(4), persistent=False)
    base = options["base"]
    base["embedding_alias"] = base["embedding.weight"].clone()
    base["offset_alias"] = base["offset"].clone()
    options["base_sha256"] = verify_lora_base(
        model.state_dict(),
        base,
        trainable_paths=[k for k, p in model.named_parameters() if p.requires_grad],
        buffers=["offset", "offset_alias"],
    )
    options.update(expected_hf_keys=[f"wire.{k}" for k in base], version=1)
    return model, options


def _distribute(model, mesh):
    converted = {}
    for name, p in list(model.named_parameters(remove_duplicate=False)):
        if id(p) not in converted:
            placement = Shard(1) if name.endswith("lora_b.weight") else Shard(0)
            if name == "head.bias":
                placement = Replicate()
            dt = distribute_tensor(p.detach(), mesh, [placement])
            converted[id(p)] = nn.Parameter(dt, requires_grad=p.requires_grad)
        prefix, _, local = name.rpartition(".")
        setattr(model.get_submodule(prefix), local, converted[id(p)])
    model.offset = model.offset_alias = distribute_tensor(model.offset, mesh, [Shard(0)])
    assert model.embedding_alias is model.embedding.weight
    assert model.projection.lora_a.weight.to_local().shape == (1, 8)
    assert model.projection.lora_b.weight.to_local().shape == (8, 1)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    model, options = _reference()
    oracle = merged_lora_publication(model, LORA, **options)
    cold = dict(oracle.source.iter_full())
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=35))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu", mesh_dim_names=("dp_shard",))
        _distribute(model, mesh)
        options.update(optimizers=_optimizer(model), max_native_bytes=64 * 1024)
        if rank:
            options.update(base=None, adapter=None)
        original = {k: t.to_local().clone() for k, t in model.state_dict().items()}

        def snapshot(**changes):
            return sharded_lora_publication(model, LORA, **(options | changes))

        result = snapshot()
        if rank == 0:
            assert result.identity() == oracle.identity()
            actual = dict(result.source.iter_full())
            assert actual.keys() == cold.keys()
            for key in actual:
                assert torch.equal(actual[key], cold[key]), key
            assert actual["wire.offset"].data_ptr() == actual["wire.offset_alias"].data_ptr()
            assert actual["wire.embedding.weight"].data_ptr() == actual["wire.embedding_alias"].data_ptr()
            assert "wire.scratch" not in actual
        else:
            assert result is None
        for k, t in model.state_dict().items():
            assert torch.equal(original[k], t.to_local())
        assert not options["optimizers"].state

        # No model gather may begin after a unilateral preflight error, even
        # when the other rank could individually publish a valid snapshot.
        with patch.object(DTensor, "full_tensor", side_effect=AssertionError("premature model collective")) as gather:
            with pytest.raises(RuntimeError, match="max_native_bytes"):
                snapshot(max_native_bytes=1 if rank else options["max_native_bytes"])
            with pytest.raises(ValueError, match="ranks disagree"):
                snapshot(version=1 + rank)
            with pytest.raises(RuntimeError, match="optimizer"):
                snapshot(optimizers=None if rank else options["optimizers"])
            with pytest.raises(RuntimeError, match="base entries"):
                snapshot(base=None)

            bias = model.head.bias
            if rank:
                with torch.no_grad():
                    bias.to_local().add_(1)
            with pytest.raises(ValueError, match="ranks disagree"):
                snapshot()
            if rank:
                with torch.no_grad():
                    bias.to_local().copy_(original["head.bias"])
                partial = DTensor.from_local(bias.detach().to_local(), mesh, [Partial()], run_check=False)
                model.head.bias = nn.Parameter(partial)
            with pytest.raises(RuntimeError, match="unsupported DTensor placement"):
                snapshot(optimizers=_optimizer(model))
            if rank:
                model.head.bias = bias

            alias = model.offset_alias
            if rank:
                model.offset_alias = alias.clone()
            with pytest.raises(ValueError, match="ranks disagree"):
                snapshot()
            model.offset_alias = alias
            if rank:
                model.offset.to_local()[0] = torch.nan
            with pytest.raises(RuntimeError, match="nonfinite"):
                snapshot()
            model.offset.to_local().copy_(original["offset"])
            gather.assert_not_called()

        # Frozen-value verification and HF inverse validation run on rank zero.
        # Each rejection must reach the peer before another model collective.
        if rank:
            with torch.no_grad():
                model.embedding.weight.to_local()[0, 0].add_(1)
        with pytest.raises(RuntimeError, match="frozen LoRA base"):
            snapshot()
        if rank:
            with torch.no_grad():
                model.embedding.weight.to_local().copy_(original["embedding.weight"])
        with pytest.raises(RuntimeError, match="original LoRA base digest"):
            snapshot(base_sha256="f" * 64)
        with pytest.raises(RuntimeError, match="round trip omitted"):
            snapshot(adapter=_DropBuffer() if not rank else None)
        again = snapshot()
        if rank == 0:
            again.verify_restored(oracle.identity())
        else:
            assert again is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_two_rank_dtensor_publication_matches_dense_and_rejects_faults_together(tmp_path):
    ctx = torch.multiprocessing.spawn(_worker, args=((tmp_path / "lora-gloo").as_uri(),), nprocs=2, join=False)
    deadline = time.monotonic() + 100
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("Two-rank LoRA snapshot did not finish within 100 seconds")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)
