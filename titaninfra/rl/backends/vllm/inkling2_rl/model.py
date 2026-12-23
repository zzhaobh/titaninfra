# SPDX-License-Identifier: Apache-2.0
# Adapted for BF16 full fine-tuning from erictang000/SkyRL@inkling2-support and vLLM #73629 / #73114.
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling2.nvidia import model as inkling2_model
from vllm.models.inkling2.nvidia import moe as inkling2_moe
from vllm.models.inkling2.nvidia.attention import Inkling2Attention
from vllm.models.inkling2.nvidia.loop import Inkling2LoopModel
from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration
from vllm.models.inkling2.nvidia.ops.sconv import shift_rel_proj

from titaninfra.rl.weights.inkling_hf import SOURCE_ENV, InputAudit, adapt_startup

from .ops import (
    combine,
    grouped_gemm,
    linear_k_groups,
    select_experts,
    swiglu,
)
from .quant import (
    dequantize_expert_weight,
)

_LAYER_INDEX_RE = re.compile(r"\.(layers|attn_queries|mlp_queries)\.(\d+)(?:\.|$)")
# One expert of a packed expert weight, as weight sync sends them (Inkling2Bridge.split_for_weight_sync).
_SINGLE_EXPERT_RE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(w13_weight|w2_weight)$")
_PACKED_EXPERT_RE = re.compile(r"(\.mlp\.experts\.w(?:13|2)_weight)(_scale|_amax|_outer_scale_denominator)?$")
# Companions a packed expert weight needs, by its storage dtype.
_QUANT_COMPANIONS = {
    torch.uint8: ("_scale", "_amax", "_outer_scale_denominator"),
    torch.float8_e4m3fn: ("_scale",),
}


class Inkling2BF16Experts(inkling2_moe.Inkling2Experts):
    """Routed experts in BF16, sharded contiguously over the TP group like the quantized ones.

    ``w13_weight [E, 2I, H]`` keeps the checkpoint's interleaved gate / up rows, which
    ``ops.swiglu`` reads. A subclass of the branch's experts for ``isinstance`` checks; none of
    its parameters or kernels.
    """

    def __init__(self, config) -> None:
        nn.Module.__init__(self)
        self.ep_rank = get_tensor_model_parallel_rank()
        self.ep_size = get_tensor_model_parallel_world_size()
        assert config.n_routed_experts % self.ep_size == 0
        self.num_experts = config.n_routed_experts // self.ep_size
        self.topk = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        hidden, inter = config.hidden_size, config.intermediate_size
        self.hidden_size, self.intermediate_size = hidden, inter
        for name, shape in (("w13_weight", (2 * inter, hidden)), ("w2_weight", (hidden, inter))):
            param = nn.Parameter(torch.empty(self.num_experts, *shape, dtype=torch.bfloat16), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": self._load_expert_shard})
            self.register_parameter(name, param)
        start = self.ep_rank * self.num_experts
        # A buffer, so that sleep mode (level 2) saves and restores it with the model's buffers.
        # vLLM's layerwise reload would count it in the layer's size and never see it loaded, but
        # weight sync loads this model in place (Inkling2ForRL.skyrl_load_weights_in_place).
        self.register_buffer(
            "expert_bounds",
            torch.arange(start, start + self.num_experts + 1, dtype=torch.int32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        """Nothing to derive: the branch's experts repack their quantized weights here (Hopper), these are BF16."""

    def skyrl_local_expert_ids(self) -> tuple[range, int]:
        """This rank's routed experts and the layer's total, for the colocated local-shard
        weight sync (``weight_sync_local_shard``): only these experts are sent to this rank."""
        start = self.ep_rank * self.num_experts
        return range(start, start + self.num_experts), self.num_experts * self.ep_size

    def is_local(self, expert: int) -> bool:
        return 0 <= expert - self.ep_rank * self.num_experts < self.num_experts

    def _load_expert_shard(self, param: nn.Parameter, loaded: torch.Tensor, expert: int | None = None) -> None:
        """All experts of the layer, or (``expert`` set) one of this rank's experts."""
        start = self.ep_rank * self.num_experts
        if expert is not None:
            param.data[expert - start].copy_(loaded)
            return
        shard = loaded[start : start + self.num_experts]
        assert shard.shape == param.shape, f"{shard.shape} != {param.shape}"
        param.data.copy_(shard)

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        reduce: bool = True,
        push=None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """Like the branch's experts: without ``reduce``, this rank's unreduced
        ``(down, src2dst)`` with ``src2dst`` -1 for other ranks' rows (the branch's ``combine``
        contract, which its fused all-reduce consumes); with ``push`` (the branch's
        sequence-parallel ``SeqParallel``), the combine of those rows is
        pushed to the token shard owners by the branch's ``combine_push``."""
        num_rows = ids.numel()
        sorted_ids, perm = torch.sort(ids.flatten(), stable=True)
        offsets = torch.searchsorted(sorted_ids, self.expert_bounds, out_int32=True)
        src2dst = torch.empty_like(perm)
        src2dst[perm] = torch.arange(num_rows, device=x.device)
        gate_up = grouped_gemm(x, self.w13_weight, perm, offsets, num_rows, self.topk, gather=True)
        row_bounds = (offsets[:1], offsets[-1:])
        # The routing weight is applied inside the SwiGLU, before the down projection.
        activated = swiglu(gate_up, weights.flatten()[perm], self.gate_cap, self.up_cap, row_bounds)
        down = grouped_gemm(activated, self.w2_weight, perm, offsets, num_rows, self.topk, gather=False)
        if push is not None or not reduce:
            local = (src2dst >= offsets[:1]) & (src2dst < offsets[-1:])
            local_src2dst = torch.where(local, src2dst, -1).to(torch.int32)
            if push is None:
                return down, local_src2dst
            from vllm.models.inkling2.nvidia.ops.moe import combine_push

            combine_push(down, local_src2dst, self.topk, push)
            return None
        if self.ep_size == 1:
            return combine(down, src2dst, offsets, self.topk, x.dtype)
        out = combine(down, src2dst, offsets, self.topk, torch.float32)
        return tensor_model_parallel_all_reduce(out).to(x.dtype)


class _RolloutMoE(inkling2_moe.Inkling2MoE):
    experts_cls: type

    def __init__(self, config, expert_format, visit_ids=(0,)) -> None:
        nn.Module.__init__(self)
        assert config.n_shared_experts == 0
        self.gate = inkling2_moe.Inkling2Gate(config)
        self.experts = self.experts_cls(config)
        # One capture row per pass of the layer (``Inkling2ModelConfig.layer_visit_ids``), as the branch's MoE.
        self.routing_captures = nn.ModuleList(inkling2_moe.Inkling2RoutingCapture(v) for v in visit_ids)
        self.register_buffer(
            "all_experts", torch.tensor([0, config.n_routed_experts], dtype=torch.int32), persistent=False
        )


class _LocalExperts:
    """This rank's experts of a packed expert weight, already sliced and dequantized."""

    def __init__(self, local: torch.Tensor) -> None:
        self.local = local
        self.dtype = local.dtype


class _BF16MoE(_RolloutMoE):
    """The branch's MoE on BF16 experts, routed by ``ops.select_experts``."""

    experts_cls = Inkling2BF16Experts

    def forward(
        self,
        x: torch.Tensor,
        reduce: bool = True,
        push=None,
        pass_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        x = x.contiguous()
        gate = self.gate
        logits = linear_k_groups(x, gate.weight)
        weights, ids = select_experts(logits, gate.bias, gate.topk, gate.route_scale)
        capture_fn = self.routing_captures[pass_idx].capture_fn
        if capture_fn is not None:
            capture_fn(ids)
        return self.experts(x, weights, ids, reduce=reduce, push=push)


@contextmanager
def _rollout_experts():
    original = inkling2_model.Inkling2MoE
    inkling2_model.Inkling2MoE = _BF16MoE
    try:
        yield
    finally:
        inkling2_model.Inkling2MoE = original


def _load_head_rows(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    """This TP rank's rows (heads) of a per-head parameter."""
    rows = param.shape[0]
    param.data.copy_(loaded_weight.narrow(0, get_tensor_model_parallel_rank() * rows, rows))


def _make_reloadable(attention: Inkling2Attention) -> None:
    """Make an attention layer survive vLLM's layerwise reload (weight sync).

    ``q_scale`` / ``r_scale`` are loaded with ``lambda p, w: ...``; the reload rebinds a loader's
    ``param`` argument to the re-materialized tensor, so with a differently named argument the
    copy lands in the discarded one and the new tensor stays uninitialized.
    """
    for param in (attention.q_scale, attention.r_scale):
        param.weight_loader = _load_head_rows


class Inkling2ForRL(Inkling2ForConditionalGeneration):
    """``Inkling2ForConditionalGeneration`` with BF16 experts and a ``load_weights`` that takes any
    subset of the checkpoint (weight sync streams chunks)."""

    inkling_bf16 = True

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        with _rollout_experts():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        source = os.environ.get(SOURCE_ENV)
        self._startup_hf = Path(source).resolve(strict=True) if source else None
        self.titaninfra_hf_startup = None
        if self._startup_hf is not None:
            from titaninfra.rl.backends.vllm.digest_extension import verify_action_tokenizer_assets

            config = vllm_config.model_config
            tokenizer = Path(config.tokenizer).resolve(strict=True)
            hf_config_path = Path(config.hf_config_path).resolve(strict=True)
            if (
                Path(config.model).resolve(strict=True) != self._startup_hf
                or tokenizer != hf_config_path
                or tokenizer == self._startup_hf
                or vllm_config.quant_config is not None
                or self.visual is None
                or get_tensor_model_parallel_world_size() != 1
            ):
                raise ValueError("Action SFT startup requires a complete unquantized TP1 Mini with a tokenizer sidecar")
            verify_action_tokenizer_assets(self._startup_hf, tokenizer)
        for module in self.modules():
            if isinstance(module, Inkling2Attention):
                _make_reloadable(module)

    def _dequantized_experts(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Pass ``weights`` through, replacing each packed (NVFP4 / MXFP8) expert weight and its
        scale tensors by this rank's experts dequantized to BF16, once all of them have arrived.
        """
        pending: dict = {}
        for name, weight in weights:
            m = _PACKED_EXPERT_RE.search(name)
            if m is None or (m.group(2) is None and weight.dtype not in _QUANT_COMPANIONS):
                yield name, weight
                continue
            base = name[: m.end(1)]
            parts = pending.setdefault(base, {})
            parts[name] = weight
            packed = parts.get(base)
            if packed is None or any(base + s not in parts for s in _QUANT_COMPANIONS[packed.dtype]):
                continue
            del pending[base]
            experts = self.text_config.n_routed_experts // get_tensor_model_parallel_world_size()
            sl = slice(get_tensor_model_parallel_rank() * experts, (get_tensor_model_parallel_rank() + 1) * experts)
            device = torch.cuda.current_device()
            local = {k: (v if k.endswith("_outer_scale_denominator") else v[sl]).to(device) for k, v in parts.items()}
            yield base, _LocalExperts(dequantize_expert_weight(base, local))
        if pending:
            raise ValueError(f"Packed expert weights without all their scales: {sorted(pending)}")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        audit = None
        if self._startup_hf is not None and self.titaninfra_hf_startup is None:
            audit = InputAudit(self._startup_hf)
            weights = adapt_startup(weights, audit)
        params = dict(self.named_parameters())
        num_layers = self.text_config.num_hidden_layers
        layer_limits = {"layers": num_layers, "attn_queries": num_layers - 1, "mlp_queries": num_layers}
        loaded: set[str] = set()
        visual_weights = []
        loaded_shards = set()
        for name, weight in self._dequantized_experts(weights):
            if name.startswith("model.visual."):
                if self.visual is not None:
                    visual_weights.append((name.removeprefix("model.visual."), weight))
                continue
            for old, new in self._renames:
                name = name.replace(old, new)
            shard_id = None
            for old, (new, shard) in self._shards.items():
                if old in name:
                    name = name.replace(old, new)
                    shard_id = shard
                    break
            single = _SINGLE_EXPERT_RE.match(name)
            if single is not None:
                name = f"{single.group(1)}.{single.group(3)}"
            if name not in params:
                m = _LAYER_INDEX_RE.search(name)
                if m and int(m[2]) >= layer_limits[m[1]]:
                    continue
                raise ValueError(f"Unexpected checkpoint tensor: {name}")
            param = params[name]
            if isinstance(weight, _LocalExperts):
                param.data.copy_(weight.local)
                loaded.add(name)
                continue
            if single is not None:
                expert = int(single.group(2))
                if self.get_submodule(single.group(1)).is_local(expert):
                    param.weight_loader(param, weight.to(param.dtype), expert)
                loaded.add(name)
                continue
            if param.dtype != weight.dtype:
                if not (param.dtype.is_floating_point and weight.dtype.is_floating_point) or param.element_size() < 2:
                    raise ValueError(f"{name}: checkpoint dtype {weight.dtype} != {param.dtype}")
                weight = weight.to(param.dtype)
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard_id is None:
                loader(param, weight)
            else:
                loader(param, weight, shard_id)
                loaded_shards.add((name, shard_id))
            loaded.add(name)
        if self.visual is not None and visual_weights:
            loaded |= {f"visual.{n}" for n in self.visual.load_weights(visual_weights)}
        if audit is not None:
            if missing := params.keys() - loaded:
                raise ValueError(f"Inkling Action SFT load is missing resident tensor: {min(missing)}")
            for name, shard_id in loaded_shards:
                expected = {index for prefix, index in self._shards.values() if prefix in name}
                if any((name, index) not in loaded_shards for index in expected):
                    raise ValueError(f"Inkling Action SFT load is missing a fused slice: {name}/{shard_id}")
            self.titaninfra_hf_startup = {**audit.finish(), "resident_parameters": len(loaded)}
        self._zero_alignment_shards(loaded)
        self._refresh_derived(loaded)
        return loaded

    def _zero_alignment_shards(self, loaded: set[str]) -> None:
        """Zero ``qkvr``'s trailing alignment shard (``Inkling2Attention`` pads its fused output to
        a multiple of 8 columns; the extra columns are discarded). No checkpoint tensor fills it,
        and vLLM's loader rejects a stacked linear with an unloaded shard when the checkpoint is
        unquantized (the BF16 checkpoints SkyRL trains)."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp_size = get_tensor_model_parallel_world_size()
        for name in [n for n in loaded if n.endswith(".attn.qkvr.weight")]:
            attention = self.get_submodule(name.removesuffix(".qkvr.weight"))
            # Shards 0..5 are checkpoint tensors (the branch's ``_shards``); the pad shard follows.
            pad_shard = sum(new == ".attn.qkvr." for new, _ in self._shards.values())
            if len(attention.split_sizes) <= pad_shard:
                continue
            qkvr = getattr(attention.qkvr, "base_layer", attention.qkvr)
            param = qkvr.weight
            zeros = torch.zeros(
                attention.split_sizes[pad_shard] * tp_size, param.shape[1], dtype=param.dtype, device=param.device
            )
            param.weight_loader(param, zeros, pad_shard)

    def _refresh_derived(self, loaded: set[str]) -> None:
        """Recompute what ``process_weights_after_loading`` derives from reloaded weights, in place
        (CUDA graphs hold the tensors). Weight sync loads in place, without that pass; on the
        initial load it has not run yet and runs after this."""
        if isinstance(self.model, Inkling2LoopModel) and any(".middle_cycle_cross_pass" in n for n in loaded):
            # The message queries (stacked, scaled) are derived from the cross-pass queries; copied in place.
            self.model.process_weights_after_loading()
        for name in loaded:
            if name.endswith(".attn.rel_logits_proj"):
                attention = self.get_submodule(name.removesuffix(".rel_logits_proj"))
                shifted = getattr(attention, "rel_proj_shifted", None)
                if shifted is not None:
                    shifted.copy_(shift_rel_proj(attention.rel_logits_proj, attention.is_local))


class Inkling2LoopForRL(Inkling2ForRL):
    """:class:`Inkling2ForRL` under the looped checkpoints' architecture name
    (``Inkling2LoopForConditionalGeneration``); the build picks ``Inkling2LoopModel`` from ``loop_config``."""
