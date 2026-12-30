"""CPU reference with real TorchTitan adapters and fake NCCL transport only."""

import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from tests.rl.test_nccl_fanout import _engine, _Info
from tests.test_lora_checkpoint import LORA, Fixture, base_state
from titaninfra.lora_export import verify_lora_base
from titaninfra.rl.lora_publication import merged_lora_publication, verify_merged_publication
from titaninfra.rl.services.trainer import WeightPublishReceipt
from titaninfra.rl.types import WeightVerification
from titaninfra.rl.weights.channel_plan import preflight_channels
from titaninfra.rl.weights.inkling_hf import compact_digest, tensor_digest
from titaninfra.rl.weights.nccl_fanout import send_weights_fanout

REPLICAS = ("first", "second")


class _Adapter:
    def to_hf(self, state, *, to_quantized_layout):
        assert not to_quantized_layout
        return {f"wire.{key}": value for key, value in state.items()}

    def from_hf(self, state, *, is_quantized_layout):
        assert not is_quantized_layout
        return {key.removeprefix("wire."): value for key, value in state.items()}


def _optimizer(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01, foreach=False)


def _step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    model(torch.arange(4)).square().mean().backward()
    optimizer.step()
    model.offset.add_(0.125)


def _trainer():
    torch.manual_seed(845)
    model = Fixture()
    with torch.no_grad():
        for p in model.projection.parameters():
            torch.nn.init.normal_(p, std=0.1)
    base = base_state(model)
    pin = verify_lora_base(
        model.state_dict(),
        base,
        trainable_paths=[name for name, p in model.named_parameters() if p.requires_grad],
        buffers=["offset"],
    )
    optimizer = _optimizer(model)
    _step(model, optimizer)
    return model, dict(
        optimizers=optimizer,
        base=base,
        base_sha256=pin,
        adapter=_Adapter(),
        expected_hf_keys=[f"wire.{key}" for key in base],
        transfer_dtype=torch.float32,
    )


def _cold(model, dtype=torch.float32):
    independent = base_state(model)
    layer = model.projection
    delta = layer.lora_b.weight.detach() @ layer.lora_a.weight.detach()
    independent["projection.weight"].add_(delta, alpha=LORA.alpha / LORA.rank)
    return {f"wire.{key}": value.to(dtype) for key, value in independent.items()}


def _fanout(snapshot, monkeypatch, *, stale=False):
    source = snapshot.source
    plans = preflight_channels(
        source, rank=0, replicas=REPLICAS, base_port=23001, workers=1, policy_version=snapshot.version
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer.nccl_engine",
        NS(NCCLWeightTransferUpdateInfo=_Info),
    )
    engines = [_engine(source, packed=False, device="cpu") for _ in plans]
    for i, engine in enumerate(engines):
        engine.client.pending_weight_version = str(snapshot.version)
        engine.client.current_version.return_value = "0" if stale and i else str(snapshot.version)
    with source.publish_transaction():
        send_weights_fanout(engines, source)
    return [
        {
            meta.name: call.args[0]
            for meta, call in zip(
                source.metadata,
                engine.model_update_group.broadcast.call_args_list,
                strict=True,
            )
        }
        for engine in engines
    ]


def _receipt(snapshot, received, cold, *, previous):
    workers = tuple(
        dict(
            host="host",
            device=f"cuda:{i}",
            gpu_uuid=f"GPU-{i}",
            pid=10 + i,
            replica_index=i,
            replica=name,
            dp_index=0,
            rank=0,
            model_world_size=1,
            channel_rank=1,
            world_size=2,
            rank_offset=1,
        )
        for i, name in enumerate(REPLICAS)
    )
    version = snapshot.version
    receipt = WeightPublishReceipt(
        version,
        str(version),
        "nccl",
        len(cold),
        0,
        {},
        num_generators=len(workers),
        channel_workers=workers,
    )
    checksums = {k: tensor_digest(t) for k, t in cold.items()}
    replies = {}
    for i, (name, state) in enumerate(zip(REPLICAS, received, strict=True)):
        inventory = {key: tensor_digest(t) for key, t in state.items()}
        replies[name] = WeightVerification(
            version,
            previous,
            str(version),
            len(state),
            1,
            len(state) - 1,
            ("wire.head.bias",),
            (),
            (),
            generator_index=i,
            total_tensor_count=len(state),
            last_full_verified_version=version,
            inventory_sha256=compact_digest(inventory),
        )
    return dict(receipt=receipt, receivers=replies, cold_identity=snapshot.identity(), cold_checksums=checksums)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_transform_transfer_and_next_update_after_restart(monkeypatch, dtype):
    model, options = _trainer()
    options["transfer_dtype"] = dtype
    optimizer = options["optimizers"]
    saved = deepcopy((model.state_dict(), optimizer.state_dict()))
    expected = _cold(model, dtype)
    snapshot = merged_lora_publication(model, LORA, version=1, **options)
    assert optimizer.state_dict()["param_groups"] == saved[1]["param_groups"]
    for index, moments in saved[1]["state"].items():
        for name, tensor in moments.items():
            assert torch.equal(optimizer.state_dict()["state"][index][name], tensor)
    for key, tensor in saved[0].items():
        assert torch.equal(tensor, model.state_dict()[key])
    _step(model, optimizer)
    # Detachment prevents a later optimizer update from changing an earlier send.
    received = _fanout(snapshot, monkeypatch)
    for copy in received:
        assert copy.keys() == expected.keys()
        for name, weight in copy.items():
            assert torch.equal(weight, expected[name])
        assert not any("lora_" in key for key in copy)
        assert torch.equal(copy["wire.offset"], torch.full((8,), 0.125, dtype=dtype))
    evidence = _receipt(snapshot, received, expected, previous=0)
    verify_merged_publication(snapshot, **evidence)
    second = merged_lora_publication(model, LORA, version=2, **options)
    restored = Fixture()
    restored.load_state_dict(saved[0])
    resumed = _optimizer(restored)
    resumed.load_state_dict(saved[1])
    _step(restored, resumed)
    recovered = merged_lora_publication(restored, LORA, version=2, **(options | {"optimizers": resumed}))
    recovered.verify_restored(second.identity())
    assert recovered.effective_sha256 != snapshot.effective_sha256
    for (name, p), (rname, r) in zip(model.named_parameters(), restored.named_parameters(), strict=True):
        assert name == rname and torch.equal(p, r)
        if p.requires_grad:
            assert torch.equal(p.grad, r.grad)
    restarted = _receipt(recovered, _fanout(recovered, monkeypatch), _cold(model, dtype), previous=0)
    verify_merged_publication(recovered, **restarted, restored_identity=second.identity())
    with pytest.raises(ValueError, match="Restored"):
        verify_merged_publication(recovered, **restarted, restored_identity=snapshot.identity())
    with pytest.raises(ValueError, match="complete"):
        verify_merged_publication(recovered, **restarted)


@pytest.mark.parametrize("fault", ["base", "optimizer", "drop_buffer", "wrong_head", "bad_version", "stale", "retry"])
def test_source_rejects_missing_data_and_poisoned_transactions(monkeypatch, fault):
    model, options = _trainer()
    version = 1
    if fault == "base":
        options["base_sha256"] = "0" * 64
    elif fault == "optimizer":
        options["optimizers"] = torch.optim.SGD(model.parameters(), lr=0.01)
    elif fault == "drop_buffer":

        class Drop(_Adapter):
            def to_hf(self, state, *, to_quantized_layout):
                state.pop("offset", None)
                return super().to_hf(state, to_quantized_layout=to_quantized_layout)

        options["adapter"] = Drop()
        options["expected_hf_keys"].remove("wire.offset")
    elif fault == "wrong_head":

        class Wrong(_Adapter):
            def from_hf(self, state, *, is_quantized_layout):
                result = super().from_hf(state, is_quantized_layout=is_quantized_layout)
                result["head.bias"] = torch.zeros_like(result["head.bias"])
                return result

        options["adapter"] = Wrong()
    elif fault == "bad_version":
        version = True
    elif fault in ("stale", "retry"):
        snapshot = merged_lora_publication(model, LORA, version=1, **options)
        with pytest.raises(RuntimeError, match="stale version"):
            _fanout(snapshot, monkeypatch, stale=True)
        assert not snapshot.source.transferred
        if fault == "retry":
            with pytest.raises(RuntimeError, match="already attempted"):
                _fanout(snapshot, monkeypatch)
        return
    with pytest.raises(ValueError):
        merged_lora_publication(model, LORA, version=version, **options)


def test_reject_partial_mixed_even_with_plausible_parameter_counts(monkeypatch):
    model, options = _trainer()
    snapshot = merged_lora_publication(model, LORA, version=1, **options)
    received = _fanout(snapshot, monkeypatch)
    evidence = _receipt(snapshot, received, _cold(model), previous=0)
    second = evidence["receivers"]["second"]
    for mismatch in (
        dict(policy_version=2),
        dict(weight_version="0"),
        dict(verification_mode="sampled"),
        dict(inventory_sha256="f" * 64),
        dict(removed=("wire.offset",)),
        dict(generator_index=0),
    ):
        evidence["receivers"]["second"] = replace(second, **mismatch)
        with pytest.raises(ValueError, match="complete"):
            verify_merged_publication(snapshot, **evidence)
    del evidence["receivers"]["second"]
    with pytest.raises(ValueError, match="Incomplete"):
        verify_merged_publication(snapshot, **evidence)
