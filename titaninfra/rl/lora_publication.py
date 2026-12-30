"""One full, independently checkable LoRA snapshot for dense RL transfer.

This is an unsharded reference. No live adapter or optimizer tensor backs
the source. Build a new source per committed version. The receiver must
still pass its own weight, cache and first-request checks.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import islice
from typing import TYPE_CHECKING, Any

import torch

from titaninfra.lora_export import merge_lora_state_dict, verify_lora_base
from titaninfra.rl.weights.hf_source import ExportScope, KimiHFWeightSource
from titaninfra.rl.weights.inkling_hf import compact_digest, tensor_digest

if TYPE_CHECKING:
    from titaninfra.config import LoRAConfig
    from titaninfra.rl.services.trainer import WeightPublishReceipt
    from titaninfra.rl.types import WeightVerification


def _inventory(state: Mapping[str, torch.Tensor]) -> dict:
    return {name: (str(value.dtype), tuple(value.shape), tensor_digest(value)) for name, value in state.items()}


class _PinnedSource(KimiHFWeightSource):
    """Reject an adapter or payload that changes between planning and transfer."""

    def __init__(self, *, pins: dict, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pins = pins
        self._attempted = False
        self.transferred = False

    @contextmanager
    def publish_transaction(self) -> Iterator[None]:
        if self._attempted:
            raise RuntimeError("LoRA snapshot already attempted, rebuild at a verified barrier")
        self._attempted = True
        with super().publish_transaction():
            yield
        if not self.observed_transfer_dtypes:
            raise RuntimeError("Incomplete LoRA snapshot traversal")
        self.transferred = True

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in super().iter_full():
            if self._pins.get(name) != (str(tensor.dtype), tuple(tensor.shape), tensor_digest(tensor)):
                raise ValueError(f"Changed LoRA wire payload for {name}")
            yield name, tensor


@dataclass(frozen=True, slots=True)
class MergedLoRAPublication:
    """Keep the native master, exact wire and trainer-only adapter identities separate."""

    version: int
    base_sha256: str
    adapter_sha256: str
    effective_sha256: str
    wire_sha256: str
    source: _PinnedSource = field(repr=False, compare=False)

    def identity(self) -> dict:
        return {
            "version": self.version,
            "base_sha256": self.base_sha256,
            "adapter_sha256": self.adapter_sha256,
            "effective_sha256": self.effective_sha256,
            "wire_sha256": self.wire_sha256,
        }

    def verify_restored(self, saved: Mapping[str, Any]) -> None:
        """Compare a rebuilt publication against the verified checkpoint identity."""
        if type(saved.get("version")) is not int or self.identity() != saved:
            raise ValueError("Restored LoRA identity differs from the committed publication")


@torch.no_grad()
def merged_lora_publication(
    model: torch.nn.Module,
    lora: LoRAConfig,
    *,
    optimizers: Any,
    base: Mapping[str, torch.Tensor],
    base_sha256: str,
    version: int,
    adapter: Any,
    expected_hf_keys: Iterable[str],
    transfer_dtype: torch.dtype,
) -> MergedLoRAPublication:
    """Audit a quiescent trainer and build a complete native NCCL WeightSource.

    Supply the full original *native* base and its independently pinned
    verify_lora_base digest. The expected HF inventory comes from the base
    index, independently of the converted payload. A lossy or one-way
    adapter needs its own inverse and cannot establish this reference.
    """
    audit, expected = _audited_request(model, lora, optimizers, version, expected_hf_keys, transfer_dtype)
    state = model.state_dict()
    buffers = set(dict(model.named_buffers(remove_duplicate=False))) & state.keys()
    return _from_native(
        state,
        lora,
        audit=audit,
        buffers=buffers,
        base=base,
        base_sha256=base_sha256,
        version=version,
        adapter=adapter,
        expected=expected,
        transfer_dtype=transfer_dtype,
        componentwise=False,
    )


def _audited_request(model, lora, optimizers, version, expected_hf_keys, transfer_dtype) -> tuple[dict, tuple]:
    from titaninfra.lora import audit_lora_parameters

    if type(version) is not int or version < 0 or optimizers is None:
        raise ValueError("Expected a committed LoRA version and optimizer ownership")
    if transfer_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Merged LoRA reference requires FP32 or BF16 dense transfer")
    expected = tuple(expected_hf_keys)
    if not expected or len(set(expected)) != len(expected) or not all(isinstance(k, str) and k for k in expected):
        raise ValueError("Expected distinct HF publication keys")
    audit = audit_lora_parameters(model, lora, optimizers=optimizers)
    if audit["unresolved"]:
        raise ValueError(f"Unresolved LoRA ownership: {audit['unresolved']}")
    return audit, expected


def _from_native(
    state: dict[str, torch.Tensor],
    lora: LoRAConfig,
    *,
    audit: dict,
    buffers: set[str],
    base: Mapping[str, torch.Tensor],
    base_sha256: str,
    version: int,
    adapter: Any,
    expected: tuple[str, ...],
    transfer_dtype: torch.dtype,
    componentwise: bool,
) -> MergedLoRAPublication:
    """Consume a private native state, preserving original trainer and base storage."""
    trainable = set(audit["trainable_paths"])
    actual_base = verify_lora_base(state, base, trainable_paths=trainable, buffers=buffers)
    if actual_base != base_sha256:
        raise ValueError("Wrong original LoRA base digest")
    merged = merge_lora_state_dict(state, lora, expected_targets=audit["resolved_paths"], aliases=audit["aliases"])
    if merged.keys() != base.keys() or any(not t.is_floating_point() or not t.numel() for t in merged.values()):
        raise ValueError("Expected dense floating weights and persistent buffers for every base key")
    adapter_sha256 = compact_digest(
        {
            "lora": lora.model_dump(mode="json"),
            "targets": sorted(audit["resolved_paths"]),
            "aliases": audit["aliases"],
            "tensors": _inventory({key: state[key] for key in trainable | buffers}),
        }
    )
    if componentwise:
        # Release gathered factors, full modules and buffers before HF conversion.
        state.clear()
    effective_sha256 = compact_digest(_inventory(merged))

    # Check the actual component-wise HF stream. In particular, a converter
    # silently dropping an updated buffer can still satisfy its own key set.
    # Keep private adapter mutations (e.g. tied HF index pruning) off the trainer.
    options = dict(
        state_dict=merged,
        adapter=deepcopy(adapter),
        transfer_dtype=transfer_dtype,
        scope=ExportScope(("",), (), actual_base),
        expected_hf_keys=expected,
        collect_ulp_metrics=False,
    )
    preview = KimiHFWeightSource(**options)
    # The bounded path requires an invertible component at each actual stream
    # boundary. The existing dense reference can also invert the entire model.
    groups = (
        [(tuple(t[0] for t in inputs), outputs) for _, inputs, outputs in preview.collective_plan]
        if componentwise
        else [(tuple(merged), expected)]
    )
    stream = preview.iter_full()
    inverse = deepcopy(adapter)
    pins = {}
    checked = set()
    for names, outputs in groups:
        wire = dict(islice(stream, len(outputs)))
        if wire.keys() != set(outputs) or not all(torch.isfinite(t).all().item() for t in wire.values()):
            raise ValueError("Incomplete or nonfinite LoRA wire inventory")
        pins.update(_inventory(wire))
        restored = inverse.from_hf(wire, is_quantized_layout=False)
        if restored.keys() != set(names):
            raise ValueError("LoRA HF round trip omitted weights or persistent buffers")
        for key in names:
            if restored[key].dtype != transfer_dtype or not torch.equal(restored[key], merged[key].to(transfer_dtype)):
                raise ValueError(f"LoRA HF round trip changed {key}")
        checked.update(names)
        del restored, wire
    if next(stream, None) is not None or checked != merged.keys() or pins.keys() != set(expected):
        raise ValueError("LoRA HF round trip omitted weights or persistent buffers")
    if compact_digest(_inventory(merged)) != effective_sha256:
        raise ValueError("LoRA conversion mutated native snapshot storage")
    source = _PinnedSource(pins=pins, **options)
    if source.metadata != preview.metadata:
        raise ValueError("LoRA HF conversion plan changed")
    return MergedLoRAPublication(version, actual_base, adapter_sha256, effective_sha256, compact_digest(pins), source)


def verify_merged_publication(
    snapshot: MergedLoRAPublication,
    receipt: WeightPublishReceipt,
    *,
    receivers: Mapping[str, WeightVerification],
    cold_identity: Mapping[str, Any],
    cold_checksums: Mapping[str, str],
    restored_identity: Mapping[str, Any] | None = None,
) -> str:
    """Match every full TP1 readback against the independently cold-loaded merge.

    A born server is version zero. A normal update advances by one, while
    a restart republishes the exact verified checkpoint onto born servers.
    This returns the resident digest, not a claim about a fresh request.
    """
    import re

    from titaninfra.rl.weights.channel_plan import ChannelPlan

    snapshot.verify_restored(cold_identity)
    version = snapshot.version
    previous = version - 1
    if restored_identity is not None:
        snapshot.verify_restored(restored_identity)
        previous = 0
    count = len(cold_checksums)
    if not count or not all(
        isinstance(k, str) and k and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
        for k, v in cold_checksums.items()
    ):
        raise ValueError("Missing cold merged resident checksums")
    resident = compact_digest(dict(cold_checksums))
    if (
        version < 1
        or type(receipt.policy_version) is not int
        or receipt.policy_version != version
        or receipt.weight_version != str(version)
        or receipt.sender_rank != 0
        or receipt.backend != "nccl"
        or receipt.num_parameters != len(snapshot.source.metadata)
        or not snapshot.source.transferred
        or not receivers
        or not receipt.num_generators == len(receivers) == len(receipt.channel_workers)
    ):
        raise ValueError("Incomplete or stale merged LoRA publication")
    seen = set()
    workers = set()
    for i, worker in enumerate(receipt.channel_workers):
        name = worker["replica"]
        if worker["replica_index"] != i or name not in receivers or name in seen:
            raise ValueError("Mixed or missing LoRA receivers")
        ChannelPlan(name, port=0, workers=1, trainers=(0,)).check_workers([worker], initialized=True)
        process = worker["host"], worker["pid"]
        if process in workers:
            raise ValueError("Repeated LoRA receiver process")
        workers.add(process)
        seen.add(name)
        reply = receivers[name]
        if (
            reply.generator_index not in (None, i)
            or type(reply.policy_version) is not int
            or reply.policy_version != version
            or type(reply.previous_policy_version) is not int
            or reply.previous_policy_version != previous
            or reply.weight_version != str(version)
            or reply.verification_mode != "full"
            or reply.last_full_verified_version != version
            or reply.inventory_sha256 != resident
            or not reply.checksum_count == reply.total_tensor_count == count
            or reply.changed + reply.unchanged != count
            or reply.unchanged < 0
            or reply.added
            or reply.removed
            or reply.sampled_digests
            or not reply.changed == len(reply.changed_keys) == len(set(reply.changed_keys))
            or not set(reply.changed_keys) <= cold_checksums.keys()
        ):
            raise ValueError(f"{name} did not verify the complete merged LoRA version")
    return resident
