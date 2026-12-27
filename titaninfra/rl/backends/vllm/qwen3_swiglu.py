"""Private eager Qwen3 provider for vLLM 0.35.0.

Select the worker by qualified name, independently of the digest extension.
Only the worker resolves GPU dependencies. The read-only RPC rechecks resident
bindings, not policy identity, which remains the native weight verifier's job.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from typing import Any

from titaninfra._vllm_version import is_supported_vllm_build

IMPLEMENTATION = "torchtitan::silu_and_mul"
WORKER_CLS = f"{__name__}.FusedSwiGLUWorker"


def _path(index: int) -> str:
    return f"model.layers.{index}.mlp.act_fn"


def validate_receipt(receipt: dict, *, depth: int, require_calls: bool = False) -> None:
    """Validate one TP1 worker. A new binding or refresh starts with zero calls."""
    if not isinstance(receipt, dict) or type(depth) is not int or depth < 1:
        raise ValueError("Expected a Qwen3 worker receipt and positive decoder depth")
    observed = receipt.get("observed")
    device = receipt.get("device")
    if (
        receipt.get("role") != "generator"
        or type(receipt.get("rank")) is not int
        or receipt["rank"] != 0
        or type(receipt.get("pid")) is not int
        or receipt["pid"] <= 0
        or type(receipt.get("refresh_count")) is not int
        or receipt["refresh_count"] < 0
        or type(receipt.get("warmup_calls", 0)) is not int
        or receipt.get("warmup_calls", 0) < 0
        or not isinstance(device, str)
        or not re.fullmatch(r"cuda:[0-9]+", device)
        or not isinstance(observed, list)
        or len(observed) != depth
    ):
        raise ValueError("Invalid Qwen3 worker identity, refresh count or layer coverage")
    for i, row in enumerate(observed):
        if (
            not isinstance(row, dict)
            or row.get("path") != _path(i)
            or row.get("device") != device
            or row.get("implementation") != IMPLEMENTATION
            or type(row.get("calls")) is not int
            or row["calls"] < int(require_calls)
            or row["calls"] != observed[0]["calls"]
        ):
            raise ValueError(f"Invalid Qwen3 worker binding or calls at {_path(i)}")


def _validate_worker(worker) -> None:
    import torch

    cfg = worker.vllm_config
    model, parallel, compiler = cfg.model_config, cfg.parallel_config, cfg.compilation_config
    if (
        not is_supported_vllm_build(version("vllm"))
        or worker.device.type != "cuda"
        or worker.device.index is None
        or worker.rank != 0
        or any(
            size != 1
            for size in (
                parallel.tensor_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.data_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
            )
        )
        or not model.enforce_eager
        or compiler.mode.name != "NONE"
        or compiler.cudagraph_mode.name != "NONE"
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or cfg.quant_config is not None
        or cfg.lora_config is not None
        or cfg.speculative_config is not None
        or cfg.load_config.load_format not in ("auto", "safetensors")
    ):
        raise ValueError(
            "Fused SwiGLU requires native vLLM 0.35.0 eager single-GPU dense BF16 without LoRA or speculation"
        )


@dataclass(slots=True)
class _Execution:
    scheduled: bool = False
    completed: int = 0


@dataclass(slots=True)
class _Forward:
    """An instance-local vLLM CustomOp dispatch target with no weights or buffers."""

    core: Any
    width: int
    device: Any
    execution: _Execution
    calls: int = 0

    def __call__(self, x):
        import torch

        if (
            x.requires_grad
            or x.ndim != 2
            or x.shape[1] != 2 * self.width
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
            or x.device != self.device
        ):
            raise ValueError("Expected contiguous BF16 inference gate/up rows on the projection device")
        result = self.core(x.view(x.shape[0], 2, self.width))
        if (
            result.shape != (x.shape[0], self.width)
            or not result.is_contiguous()
            or result.dtype != x.dtype
            or result.device != x.device
            or result.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        ):
            raise ValueError("Invalid fused SwiGLU output layout")
        if self.execution.scheduled:
            self.calls += 1
        return result


def _expected_embedding_tie(model, model_config) -> bool:
    """Resolve the requested tie even when the loader checked a duplicate head."""
    tied = model.config.tie_word_embeddings
    # vLLM 0.35 temporarily unties the HF config to load an explicit lm_head.
    # Its post-load comparison can restore the Parameter but leaves the flag off.
    untied = getattr(model_config, "word_embeddings_untied_by_checkpoint", False)
    if type(tied) is not bool or type(untied) is not bool:
        raise ValueError("Invalid Qwen3 embedding flags")
    if untied and (tied or getattr(model, "_word_embeddings_tie_checked", None) is not True):
        raise ValueError("Unverified Qwen3 embedding reconciliation")
    return tied or untied


def _embedding_storage(model, device, *, tied: bool) -> set[int]:
    """Verify the resident tie before a loader can rely on the canonical embedding key."""
    import torch

    config = model.config
    embedding, head = model.model.embed_tokens.weight, model.lm_head.weight
    if (embedding is head) is not tied or config.vocab_size < 1:
        raise ValueError("Qwen3 embedding and output head disagree with tie_word_embeddings")
    pointers = set()
    for weight in (embedding, head):
        if (
            not isinstance(weight, torch.nn.Parameter)
            or weight.device != device
            or weight.dtype != torch.bfloat16
            or weight.shape != (config.vocab_size, config.hidden_size)
            or not weight.is_contiguous()
            or weight.storage_offset() != 0
        ):
            raise ValueError("Expected a contiguous BF16 Qwen3 embedding and output head")
        pointers.add(weight.untyped_storage().data_ptr())
    if 0 in pointers or len(pointers) != (1 if tied else 2):
        raise ValueError("Unexpected Qwen3 embedding and output head storage")
    return pointers


def checked_activations(model, device, *, tied: bool) -> tuple:
    """Check the entire dense layout both before installation and after native reload."""
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models import qwen3

    if type(model) is not qwen3.Qwen3ForCausalLM or type(model.model) is not qwen3.Qwen3Model:
        raise ValueError("Expected vLLM's native dense Qwen3 decoder")
    config, decoder = model.config, model.model
    depth, hidden, width = config.num_hidden_layers, config.hidden_size, config.intermediate_size
    paths = [name for name, mod in model.named_modules(remove_duplicate=False) if isinstance(mod, qwen3.SiluAndMul)]
    if (
        config.model_type != "qwen3"
        or config.hidden_act != "silu"
        or min(depth, hidden, width) <= 0
        or (decoder.start_layer, decoder.end_layer, len(decoder.layers)) != (0, depth, depth)
        or paths != [_path(i) for i in range(depth)]
    ):
        raise ValueError("Expected a complete dense Qwen3 SwiGLU tree")
    activations = []
    storage = _embedding_storage(model, device, tied=tied)
    for i, layer in enumerate(decoder.layers):
        if type(layer) is not qwen3.Qwen3DecoderLayer or type(layer.mlp) is not qwen3.Qwen3MLP:
            raise ValueError(f"Unsupported Qwen3 layer {i}")
        mlp = layer.mlp
        gate, down, act = mlp.gate_up_proj, mlp.down_proj, mlp.act_fn
        if (
            type(gate) is not qwen3.MergedColumnParallelLinear
            or type(down) is not qwen3.RowParallelLinear
            or tuple(gate.output_sizes) != (width, width)
            or type(act) is not qwen3.SiluAndMul
            or act.state_dict()
            or "forward" in vars(act)
            or act in activations
        ):
            raise ValueError(f"Unexpected or shared activation or projection at {_path(i)}")
        for projection, shape in ((gate, (2 * width, hidden)), (down, (hidden, width))):
            weight = projection.weight
            if (
                projection.tp_size != 1
                or projection.bias is not None
                or type(projection.quant_method) is not UnquantizedLinearMethod
                or weight.shape != shape
                or weight.dtype != torch.bfloat16
                or weight.device != device
                or not weight.is_contiguous()
            ):
                raise ValueError(f"Unsupported Qwen3 projection layout at {_path(i)}")
            pointer = weight.untyped_storage().data_ptr()
            if pointer in storage:
                raise ValueError(f"Shared projection storage at {_path(i)}")
            storage.add(pointer)
        activations.append(act)
    return tuple(activations)


class _Bindings:
    def __init__(self, worker):
        from torchtitan_recipes.overrides.fused_swiglu import silu_and_mul_op

        model, device = worker.get_model(), worker.device
        self.tied = _expected_embedding_tie(model, worker.vllm_config.model_config)
        self.activations = checked_activations(model, device, tied=self.tied)
        self.execution = _Execution()
        self.warmup_calls: int | None = None
        self.refresh_count = 0
        self.ready = False
        width = model.config.intermediate_size
        self.methods = tuple(_Forward(silu_and_mul_op, width, device, self.execution) for _ in self.activations)
        original = [act._forward_method for act in self.activations]
        if any(
            fn not in (act.forward_cuda, act.forward_native) for act, fn in zip(self.activations, original, strict=True)
        ):
            raise ValueError("A Qwen3 activation already has a custom dispatch target")
        # Direct reload retains model._ckpt_modules. Keep those exact modules and
        # change only the callable used by CustomOp.forward on these instances.
        try:
            for act, fn in zip(self.activations, self.methods, strict=True):
                act._forward_method = fn
            self.check(worker)
        except BaseException:
            for act, fn in zip(self.activations, original, strict=True):
                act._forward_method = fn
            raise
        self.ready = True

    def check(self, worker):
        from torchtitan_recipes.overrides.fused_swiglu import silu_and_mul_op

        model, device = worker.get_model(), worker.device
        if _expected_embedding_tie(model, worker.vllm_config.model_config) is not self.tied:
            raise ValueError("Changed Qwen3 embedding tie")
        actual = checked_activations(model, device, tied=self.tied)
        if len(actual) != len(self.methods):
            raise ValueError("Qwen3 layer count changed")
        for i, (act, saved, fn) in enumerate(zip(actual, self.activations, self.methods, strict=True)):
            if (
                act is not saved
                or act._forward_method is not fn
                or fn.core is not silu_and_mul_op
                or fn.width != model.config.intermediate_size
                or fn.device != device
                or fn.execution is not self.execution
                or fn.calls != self.execution.completed
            ):
                raise ValueError(f"Changed Qwen3 binding or missing activation at {_path(i)}")

    def refreshed(self, worker):
        _validate_worker(worker)
        self.check(worker)
        self.refresh_count += 1
        self.reset_calls()
        self.ready = True

    def reset_calls(self):
        self.execution.completed = 0
        for fn in self.methods:
            fn.calls = 0


@cache
def __getattr__(name: str):
    """Resolve the actual vLLM subclass only in the GPU worker process."""
    if name != "FusedSwiGLUWorker":
        raise AttributeError(name)
    from vllm.v1.worker.gpu_worker import Worker

    class FusedSwiGLUWorker(Worker):
        __qualname__ = "FusedSwiGLUWorker"

        def load_model(self, *, load_dummy_weights: bool = False) -> None:
            _validate_worker(self)
            if load_dummy_weights or hasattr(self, "_swiglu"):
                raise ValueError("Expected one real Qwen3 model load")
            super().load_model(load_dummy_weights=False)
            self._swiglu = _Bindings(self)

        def compile_or_warm_up_model(self):
            # vLLM sizes the extensible KV cache using scheduled prefill and
            # decode even in eager mode. Check every layer during these calls,
            # then start serving with a separate counter on the same weights.
            bindings = self._active_swiglu()
            if bindings.warmup_calls is not None or bindings.refresh_count or bindings.execution.completed:
                raise RuntimeError("Expected Qwen3 warmup exactly once before serving or refreshing")
            try:
                timings = super().compile_or_warm_up_model()
                bindings.check(self)
            except BaseException:
                bindings.ready = False
                raise
            bindings.warmup_calls = bindings.execution.completed
            bindings.reset_calls()
            return timings

        def reset_weights(self) -> None:
            # The stock checker zeros native weights. Old calls no longer
            # describe a usable policy until a complete reload succeeds.
            self._swiglu.ready = False
            super().reset_weights()

        def finish_weight_update(self) -> None:
            self._swiglu.ready = False
            super().finish_weight_update()
            self._swiglu.refreshed(self)

        def reload_weights(self, weights_iterator=None, weights_path=None, is_checkpoint_format=True) -> None:
            self._swiglu.ready = False
            super().reload_weights(weights_iterator, weights_path, is_checkpoint_format)
            self._swiglu.refreshed(self)

        def _active_swiglu(self) -> _Bindings:
            if not self._swiglu.ready or self.has_incomplete_weight_update():
                raise RuntimeError("Qwen3 weight update or binding verification incomplete")
            return self._swiglu

        def execute_model(self, scheduler_output):
            if not scheduler_output.total_num_scheduled_tokens:
                return super().execute_model(scheduler_output)
            if scheduler_output.scheduled_spec_decode_tokens:
                raise ValueError("Qwen3 fused worker does not support speculative verification")
            bindings = self._active_swiglu()
            state = bindings.execution
            state.scheduled = True
            try:
                result = super().execute_model(scheduler_output)
                state.completed += 1
                if any(fn.calls != state.completed for fn in bindings.methods):
                    raise RuntimeError("Expected one fused activation per Qwen3 layer per scheduled forward")
                return result
            except BaseException:
                bindings.ready = False
                raise
            finally:
                state.scheduled = False

        def titaninfra_qwen3_swiglu(self) -> dict:
            bindings = self._active_swiglu()
            _validate_worker(self)
            model = self.get_model()
            bindings.check(self)
            device = str(self.device)
            return dict(
                role="generator",
                rank=self.rank,
                pid=os.getpid(),
                device=device,
                refresh_count=bindings.refresh_count,
                warmup_calls=bindings.warmup_calls or 0,
                hidden_size=model.config.hidden_size,
                intermediate_size=model.config.intermediate_size,
                tie_word_embeddings=bindings.tied,
                observed=[
                    dict(path=_path(i), implementation=IMPLEMENTATION, device=device, calls=fn.calls)
                    for i, fn in enumerate(bindings.methods)
                ],
            )

    return FusedSwiGLUWorker
