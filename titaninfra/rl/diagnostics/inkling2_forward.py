"""Rank-local staged receipts for a single Mini policy forward."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, contextmanager

import spmd_types as spmd
import torch
from torch.distributed.tensor import DTensor
from torch.nn.utils.parametrize import is_parametrized

_LAYERS = range(5)
_SAMPLE_ROWS = 128
_MASK_FIELDS = (
    "kv_num_blocks",
    "kv_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "q_num_blocks",
    "q_indices",
    "full_q_num_blocks",
    "full_q_indices",
    "dq_write_order",
    "dq_write_order_full",
    "dq_kv_order",
)
_COUNT_FOR = {
    "kv_indices": "kv_num_blocks",
    "full_kv_indices": "full_kv_num_blocks",
    "q_indices": "q_num_blocks",
    "full_q_indices": "full_q_num_blocks",
    "dq_write_order": "q_num_blocks",
    "dq_write_order_full": "full_q_num_blocks",
}
_INPUTS = ("tokens", "positions", "padding_mask", "pixel_values", "grid_thw", "aux_loss_denominators")
_LAYER_STAGES = ("input", "attention", "ffn", "output")
_ROUTER_ROW_TENSORS = ("attention_full", "ffn_norm_input", "gate_input", "gate_logits", "scores")
_MIX_TENSORS = (
    "mix_input",
    "attention_conv_weight",
    "attention_conv_partial",
    "mix_block0",
    "mlp_query_weight",
    "mix_normalized_partial",
    "mix_scores",
    "mix_softmax",
)
_MIX_OBSERVER = "_titaninfra_first_mix_observer"


@spmd.no_typecheck()
def _local_tensor(value):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected native tensor, got {type(value).__name__}")
    value = value.detach()
    return value.to_local() if isinstance(value, DTensor) else value


class _ForwardProbe:
    def __init__(self, receipts, *, router_probe, mix_probe):
        self.receipts = receipts
        self.events = receipts.setdefault("events", [])
        self.started = False
        self.active = False
        self.finished = False
        self.pending = []
        self.streams = set()
        self.mask_buffers = []
        self.router_probe = router_probe
        self.router_tensors = {}
        self.router_strides = {}
        self.router_records = {}
        self.mix_probe = mix_probe
        self.mix_records = {}
        self.mix_layout = {}

    def error(self, exc):
        self.receipts.setdefault("error", f"{type(exc).__name__}: {exc}")

    def protect(self, callback):
        def hook(*args):
            if "error" not in self.receipts:
                try:
                    callback(*args)
                except Exception as exc:
                    self.error(exc)

        return hook

    @torch.no_grad()
    @spmd.no_typecheck()
    def _stage(self, value, *, sample=False):
        value = _local_tensor(value)
        shape = list(value.shape)
        result = {"dtype": str(value.dtype), "shape": shape, "rows": "all"}
        if sample and value.shape[0] > _SAMPLE_ROWS:
            # Observe the first half of the sample contiguously and spread the
            # other half over the remaining rows, retaining no GPU activations.
            prefix = _SAMPLE_ROWS // 2
            remaining = _SAMPLE_ROWS - prefix
            result["rows"] = list(range(prefix)) + [
                prefix + i * (value.shape[0] - prefix - 1) // (remaining - 1) for i in range(remaining)
            ]
            value = value.index_select(0, torch.tensor(result["rows"], device=value.device))
        if value.is_cuda:
            host = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
            self.streams.add(torch.cuda.current_stream(value.device))
            self.pending.append((result, host))
            host.copy_(value, non_blocking=True)
        else:
            host = value
            self.digest(result, value)
        return result, host

    def tensor(self, value, *, sample=False):
        return self._stage(value, sample=sample)[0]

    @staticmethod
    def digest(result, host):
        digest = hashlib.sha256(f"{result['dtype']}:{result['shape']}\n".encode())
        digest.update(host.contiguous().reshape(-1).view(torch.uint8).numpy())
        result["sha256"] = digest.hexdigest()

    def start(self, _module, args, kwargs):
        if self.started:
            return
        self.started = self.active = True
        inputs = dict(zip(("tokens", "positions", "attention_metadata"), args, strict=False)) | kwargs
        input_digests = {name: self.tensor(inputs[name]) if inputs.get(name) is not None else None for name in _INPUTS}
        masks = {}
        for kind, mask in (inputs.get("attention_metadata") or {}).items():
            name = kind.__name__
            if name in masks:
                raise ValueError(f"duplicate attention metadata kind {name}")
            if not all(isinstance(getattr(mask, key, None), torch.Tensor) for key in ("kv_num_blocks", "kv_indices")):
                raise ValueError(f"Missing required Flex fields for {name}")
            metadata = {
                "block_size": getattr(mask, "BLOCK_SIZE", None),
                "seq_lengths": getattr(mask, "seq_lengths", None),
            }
            fields = {}
            for key in _MASK_FIELDS:
                if isinstance(tensor := getattr(mask, key, None), torch.Tensor):
                    metadata[key], fields[key] = self._stage(tensor)
            masks[name] = metadata
            self.mask_buffers.append((metadata, fields))
        if not {"FlexInnerAttention", "SlidingWindowFlexInnerAttention"} <= masks.keys():
            raise ValueError("Expected both global and local Mini Flex masks")
        self.events.append({"stage": "inputs", "tensors": input_digests, "flex_masks": masks})

    def stop(self, _module, _args, _output):
        if self.active:
            self.active = False
            self.finished = _output is not None

    def observe(self, stage, *values, layer=None):
        if not self.active:
            return
        event = {"stage": stage}
        if layer is not None:
            event["layer"] = layer
        event["tensors"] = {name: self.tensor(tensor, sample=sample) for name, tensor, sample in values}
        self.events.append(event)

    def _router_tensor(self, name, value):
        if name in self.router_tensors:
            raise ValueError(f"Duplicate layer-0 router tensor: {name}")
        value = _local_tensor(value)
        self.router_tensors[name] = self._stage(value)
        self.router_strides[name] = {"stride": list(value.stride()), "storage_offset": value.storage_offset()}

    def observe_router_tensor(self, name, value):
        if self.active:
            self._router_tensor(name, value)

    def observe_mix(self, *tensors):
        if not self.active:
            return
        for name, value in tensors:
            if name in self.mix_records:
                raise ValueError(f"Duplicate layer-0 block mix tensor: {name}")
            local = _local_tensor(value)
            self.mix_records[name] = self.tensor(local)
            self.mix_layout[name] = {
                "stride": list(local.stride()),
                "storage_offset": local.storage_offset(),
                "address_mod_16": local.data_ptr() % 16,
            }

    def _finish_mix(self):
        if tuple(self.mix_records) != _MIX_TENSORS or tuple(self.mix_layout) != _MIX_TENSORS:
            raise ValueError("Incomplete layer-0 block mix evidence")
        x, conv, partial, block, query, normalized, scores, softmax = (self.mix_records[name] for name in _MIX_TENSORS)
        shape = x["shape"]
        if (
            len(shape) != 2
            or not (shape == partial["shape"] == block["shape"])
            or shape != normalized["shape"]
            or partial["dtype"] != block["dtype"]
            or block["dtype"] != "torch.float32"
            or normalized["dtype"] != "torch.float32"
            or scores["shape"] != [shape[0], 1, 2]
            or scores["shape"] != softmax["shape"]
            or len(conv["shape"]) != 3
            or conv["shape"][:2] != [shape[1], 1]
            or query["shape"] != [shape[1]]
        ):
            raise ValueError("Invalid materialized layer-0 block mix tensor shapes or dtypes")
        self.receipts["mix_records"] = {**self.mix_records, "mix_layout": self.mix_layout}

    def observe_gate(self, module, args, out):
        if not self.active:
            return
        if is_parametrized(module, "weight"):
            raise ValueError("Layer-0 gate must expose its weight without a parametrization read")
        self._router_tensor("gate_input", args[0])
        self._router_tensor("gate_weight", module.weight)
        self._router_tensor("gate_logits", out)
        cuda_precision = None
        if out.is_cuda:
            matmul = torch.backends.cuda.matmul
            cuda_precision = (
                matmul.fp32_precision if hasattr(matmul, "fp32_precision") else {"allow_tf32": matmul.allow_tf32}
            )
        self.router_records["router_precision"] = {
            "device_type": out.device.type,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "backend_fp32_precision": getattr(torch.backends, "fp32_precision", None),
            "cuda_matmul_fp32_precision": cuda_precision,
            "outer_autocast_enabled": torch.is_autocast_enabled(out.device.type),
            "dtype": {
                name: self.router_tensors[name][0]["dtype"] for name in ("gate_input", "gate_weight", "gate_logits")
            },
        }

    def observe_router(self, _module, _args, kwargs, out):
        if not self.active:
            return
        if not isinstance(out, tuple) or len(out) != 3:
            raise ValueError("Expected the layer-0 router scores, expert IDs, and routing map")
        scores, expert_ids, routing_map = map(_local_tensor, out)
        if (
            scores.ndim != 2
            or scores.dtype != torch.float32
            or expert_ids.shape != scores.shape
            or expert_ids.dtype != torch.int64
            or routing_map.ndim != 2
            or routing_map.shape[0] != scores.shape[0]
            or routing_map.dtype != torch.bool
            or (
                "gate_logits" in self.router_tensors
                and list(routing_map.shape) != self.router_tensors["gate_logits"][0]["shape"]
            )
        ):
            raise ValueError("Invalid layer-0 router output shapes or dtypes")
        self._router_tensor("padding_mask", kwargs.get("padding_mask_T"))
        self._router_tensor("scores", scores)
        self.events.append(
            {
                "stage": "router",
                "layer": 0,
                "tensors": {"scores": self.router_tensors["scores"][0], "expert_ids": self.tensor(expert_ids)},
            }
        )

    def _finish_router(self):
        required = {*_ROUTER_ROW_TENSORS, "gate_weight", "padding_mask"}
        if set(self.router_tensors) != required or set(self.router_records) != {"router_precision"}:
            raise ValueError("Incomplete layer-0 router evidence")
        pad_receipt, pad = self.router_tensors["padding_mask"]
        model_pad = self.events[0]["tensors"]["padding_mask"]
        if pad.ndim != 1 or pad.dtype != torch.bool or pad_receipt != model_pad:
            raise ValueError("Layer-0 router padding mask must match the rank-local packed model input")
        weight_record, weight = self.router_tensors["gate_weight"]
        _, inputs = self.router_tensors["gate_input"]
        _, logits = self.router_tensors["gate_logits"]
        if inputs.ndim != 2 or logits.ndim != 2 or tuple(weight.shape) != (logits.shape[-1], inputs.shape[-1]):
            raise ValueError("Layer-0 gate weight must be the full materialized projection")
        for name in _ROUTER_ROW_TENSORS:
            record, host = self.router_tensors[name]
            if host.ndim != 2 or host.shape[0] != pad.numel() or "sha256" not in record:
                raise ValueError(f"Layer-0 router token axis does not match the padding mask: {name}")
            if name != "scores":
                self.router_records[name] = record
            for suffix, mask in (("active", ~pad), ("padding", pad)):
                rows = host[mask]
                partition = {"dtype": str(rows.dtype), "shape": list(rows.shape), "rows": pad_receipt["sha256"]}
                self.digest(partition, rows)
                self.router_records[f"{name}_{suffix}"] = partition
        self.router_records["gate_weight"] = weight_record
        self.router_records["router_strides"] = self.router_strides
        self.receipts["router_records"] = self.router_records
        self.router_tensors.clear()

    def _digest_active_masks(self):
        # Compare only the active per-row prefix. The suffix is storage the
        # kernel never reads. Keep the original shape in the receipt.
        for mask, fields in self.mask_buffers:
            for key, count_key in _COUNT_FOR.items():
                if key not in mask:
                    continue
                indices = fields[key]
                counts = fields.get(count_key)
                if (
                    counts is None
                    or indices.ndim < 1
                    or counts.shape != indices.shape[:-1]
                    or counts.dtype not in (torch.int32, torch.int64)
                    or (counts < 0).any()
                    or (counts > indices.size(-1)).any()
                ):
                    raise ValueError(f"Invalid Flex block counts for {key}")
                live = torch.arange(indices.size(-1), device="cpu") < counts.unsqueeze(-1)
                self.digest(mask[key], indices[live])

    def finish(self):
        # Wait once per CUDA stream after the monitored operation, never from
        # inside a model hook. This also keeps in-flight host buffers alive.
        for stream in self.streams:
            stream.synchronize()
        for result, host in self.pending:
            self.digest(result, host)
        self.pending.clear()
        self.receipts["captured"] = self.finished
        self._digest_active_masks()
        self.mask_buffers.clear()
        required = [("inputs", None), ("embedding", None)]
        for layer in _LAYERS:
            required.extend((stage, layer) for stage in _LAYER_STAGES)
        observed = [(row["stage"], row.get("layer")) for row in self.events if row["stage"] != "router"]
        if not self.finished or observed != required:
            raise RuntimeError("incomplete or unordered first Mini forward probe")
        if self.router_probe:
            self._finish_router()
        if self.mix_probe:
            self._finish_mix()


@contextmanager
def first_forward_probe(model, receipts, *, router_probe=False, mix_probe=False):
    """Populate rank-local receipts for the first original forward only.

    No local diagnostic exception is raised into model execution. Callers
    should check captured/error after leaving this context on all ranks.
    The detailed router witness expects materialized, unsharded gate weights
    and a router token axis equal to the rank-local packed input.
    """
    if router_probe:
        receipts["router_probe"] = True
    if mix_probe:
        receipts["mix_probe"] = True
    probe = _ForwardProbe(receipts, router_probe=router_probe, mix_probe=mix_probe)
    with ExitStack() as hooks:

        def pre(module, callback, *, with_kwargs=False):
            hooks.callback(module.register_forward_pre_hook(probe.protect(callback), with_kwargs=with_kwargs).remove)

        def post(module, callback, *, always_call=False):
            hooks.callback(module.register_forward_hook(probe.protect(callback), always_call=always_call).remove)

        try:
            if mix_probe and not router_probe:
                raise ValueError("Layer-0 block mix evidence requires the detailed router probe")
            if mix_probe and "inkling2_block_mix" in model.config.local_compile.regions:
                raise ValueError("Layer-0 block mix evidence requires eager block mixing")
            pre(model, probe.start, with_kwargs=True)
            post(model, probe.stop, always_call=True)
            post(model.embed_norm, lambda _m, _a, out: probe.observe("embedding", ("hidden", out, True)))
            for index in _LAYERS:
                layer = model.layers[str(index)]
                pre(layer, lambda _m, args, i=index: probe.observe("input", ("hidden", args[0], True), layer=i))
                post(
                    layer.attention,
                    lambda _m, _a, out, i=index: probe.observe("attention", ("hidden", out, True), layer=i),
                )
                post(
                    layer.feed_forward,
                    lambda _m, _a, out, i=index: probe.observe("ffn", ("hidden", out, True), layer=i),
                )
                post(layer, lambda _m, _a, out, i=index: probe.observe("output", ("hidden", out[0], True), layer=i))
            router = getattr(model.layers["0"].feed_forward, "router", None)
            receipts["router_hook"] = router is not None
            if router_probe:
                layer = model.layers["0"]
                if mix_probe:
                    # Wrapper reads can delegate to the block, but setattr on a wrapper
                    # would hide the observer from the module executing the mixture.
                    block = getattr(layer, "_checkpoint_wrapped_module", layer)
                    if hasattr(block, _MIX_OBSERVER):
                        raise ValueError("Layer-0 block mix observer is already installed")
                    setattr(block, _MIX_OBSERVER, probe.protect(probe.observe_mix))
                    hooks.callback(delattr, block, _MIX_OBSERVER)
                post(layer.attention, lambda _m, _a, out: probe.observe_router_tensor("attention_full", out))
                pre(layer.ffn_norm, lambda _m, args: probe.observe_router_tensor("ffn_norm_input", args[0]))
                # Read the materialized gate parameter before any post-forward reshard hook.
                hooks.callback(
                    router.gate.register_forward_hook(probe.protect(probe.observe_gate), prepend=True).remove
                )
                hooks.callback(
                    router.register_forward_hook(probe.protect(probe.observe_router), with_kwargs=True).remove
                )
            elif router is not None:
                post(
                    router,
                    lambda _m, _a, out: probe.observe(
                        "router", ("scores", out[0], False), ("expert_ids", out[1], False), layer=0
                    ),
                )
        except Exception as exc:
            probe.error(exc)
        try:
            yield
        finally:
            try:
                probe.finish()
                if receipts.get("router_hook") and sum(row["stage"] == "router" for row in probe.events) != 1:
                    raise RuntimeError("expected exactly one first-layer router receipt")
            except Exception as exc:
                probe.error(exc)


def _event_keys():
    yield "inputs"
    yield "flex_masks"
    yield "embedding"
    for index in _LAYERS:
        yield f"layer-{index}/input"
        yield f"layer-{index}/attention"
        if index == 0:
            yield "layer-0/expert_ids"
            yield "layer-0/scores"
        yield f"layer-{index}/ffn"
        yield f"layer-{index}/output"


EARLY_FORWARD_KEYS = tuple(f"mtp/early/{name}_sha256" for name in _event_keys())


def _router_event_keys():
    for key in _event_keys():
        yield key
        if key == "layer-0/attention":
            for name in ("attention_full", "ffn_norm_input", "gate_input", "gate_weight", "gate_logits"):
                yield f"layer-0/{name}"
                if name in _ROUTER_ROW_TENSORS:
                    yield f"layer-0/{name}_active"
                    yield f"layer-0/{name}_padding"
        if key == "layer-0/scores":
            yield "layer-0/scores_active"
            yield "layer-0/scores_padding"
            yield "layer-0/router_precision"
            yield "layer-0/router_strides"


ROUTER_FORWARD_KEYS = tuple(f"mtp/early/{name}_sha256" for name in _router_event_keys())
_ROUTER_EXTRA_NAMES = {key.removeprefix("layer-0/") for key in _router_event_keys() if key not in set(_event_keys())}


def _mix_event_keys():
    for key in _router_event_keys():
        if key == "layer-0/ffn_norm_input":
            yield from (f"layer-0/{name}" for name in _MIX_TENSORS)
        yield key
    # Allocator-dependent alignment is an auxiliary witness, never ahead of a tensor value.
    yield "layer-0/mix_layout"


MIX_FORWARD_KEYS = tuple(f"mtp/early/{name}_sha256" for name in _mix_event_keys())


def forward_digests(receipt: dict) -> dict[str, str]:
    """Bind samples to their row indices, dtype and shape, in forward order."""
    if receipt.get("captured") is not True or "error" in receipt or not receipt.get("router_hook"):
        raise ValueError(f"Missing first Mini forward evidence: {receipt.get('error', 'incomplete capture')}")
    records = {}
    for event in receipt["events"]:
        stage = event["stage"]
        if stage == "inputs":
            records["inputs"] = event["tensors"]
            records["flex_masks"] = event["flex_masks"]
        elif stage == "embedding":
            records["embedding"] = event["tensors"]["hidden"]
        elif stage == "router":
            records["layer-0/expert_ids"] = event["tensors"]["expert_ids"]
            records["layer-0/scores"] = event["tensors"]["scores"]
        else:
            records[f"layer-{event['layer']}/{stage}"] = event["tensors"]["hidden"]
    if tuple(records) != tuple(_event_keys()):
        raise ValueError("Invalid first Mini forward stage order")
    router_probe = receipt.get("router_probe", False)
    if not isinstance(router_probe, bool) or ("router_records" in receipt) != router_probe:
        raise ValueError("Inconsistent layer-0 router probe receipt")
    if router_probe:
        extra = receipt["router_records"]
        if not isinstance(extra, dict) or set(extra) != _ROUTER_EXTRA_NAMES:
            raise ValueError("Invalid layer-0 router receipt keys")
        for name, value in extra.items():
            if not isinstance(value, dict) or not value:
                raise ValueError(f"Missing layer-0 router evidence: {name}")
            if name not in ("router_precision", "router_strides"):
                if not isinstance(value.get("sha256"), str) or len(value["sha256"]) != 64:
                    raise ValueError(f"Missing layer-0 router tensor digest: {name}")
        records.update((f"layer-0/{name}", value) for name, value in extra.items())
    keys = _router_event_keys() if router_probe else _event_keys()
    mix_probe = receipt.get("mix_probe", False)
    if not isinstance(mix_probe, bool) or ("mix_records" in receipt) != mix_probe or (mix_probe and not router_probe):
        raise ValueError("Inconsistent layer-0 block mix probe receipt")
    if mix_probe:
        extra = receipt["mix_records"]
        if (
            not isinstance(extra, dict)
            or set(extra) != {*_MIX_TENSORS, "mix_layout"}
            or not isinstance(extra["mix_layout"], dict)
            or set(extra["mix_layout"]) != set(_MIX_TENSORS)
        ):
            raise ValueError("Invalid layer-0 block mix receipt keys")
        for name in _MIX_TENSORS:
            record = extra[name]
            layout = extra["mix_layout"][name]
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("sha256"), str)
                or len(record["sha256"]) != 64
                or not isinstance(layout, dict)
                or set(layout) != {"stride", "storage_offset", "address_mod_16"}
                or not isinstance(layout["stride"], list)
                or len(layout["stride"]) != len(record["shape"])
                or any(type(stride) is not int or stride < 0 for stride in layout["stride"])
                or type(layout["storage_offset"]) is not int
                or layout["storage_offset"] < 0
                or type(layout["address_mod_16"]) is not int
                or not 0 <= layout["address_mod_16"] < 16
            ):
                raise ValueError(f"Missing or malformed layer-0 block mix evidence: {name}")
        records.update((f"layer-0/{name}", value) for name, value in extra.items())
        keys = _mix_event_keys()
    return {
        f"mtp/early/{name}_sha256": hashlib.sha256(
            json.dumps(records[name], sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        for name in keys
    }
