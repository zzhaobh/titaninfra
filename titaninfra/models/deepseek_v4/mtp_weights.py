"""DeepSeek V4 prediction weights in the original unquantized mtp.N.* layout."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING

import torch

from titaninfra.models.deepseek_v3.state_dict_adapter import DeepSeekV3StateDictAdapter

if TYPE_CHECKING:
    from .model import DeepSeekV4Model


# These fields distinguish a predictor from a historical inactive block. In HF,
# even a single mtp.* key belongs to a prediction layer.
_HEAD = {
    "enorm.weight": "enorm.weight",
    "hnorm.weight": "hnorm.weight",
    "e_proj.weight": "e_proj.weight",
    "h_proj.weight": "h_proj.weight",
    "norm.weight": "mtp_norm.weight",
    "hc_head_base": "hc_head.hc_base",
    "hc_head_fn": "hc_head.hc_fn",
    "hc_head_scale": "hc_head.hc_scale",
}


def has_mtp_weights(spec: DeepSeekV4Model.Config, keys: Iterable[str], *, hf: bool) -> bool:
    """Inspect source weights before DCP selects only the requested keys."""
    if getattr(spec, "released_layout", False):
        from ._released_weights import validate_topology

        keys = set(keys)
        validate_topology(spec, keys, hf=hf)
    for key in keys:
        if key.startswith("mtp."):
            _, index, suffix = key.split(".", 2)
            if not index.isdecimal() or int(index) >= spec.num_nextn_predict_layers:
                raise ValueError(f"Unexpected DeepSeek V4 prediction depth in {key}")
            if hf or spec.mtp_layers or suffix in _HEAD.values():
                return True
    return False


class PredictionWeights(DeepSeekV3StateDictAdapter):
    """Reuse TorchTitan's DTensor-aware expert split/merge, as in its V4 adapter.

    The local V4 block owns HC and sink parameters directly. Its prediction
    layers have no compressed attention or per-depth copy of the tied modules.
    """

    _MTP_SHARED_COPIES = {}
    hf_experts_key_fragment = "ffn.experts"

    def __init__(self, config: DeepSeekV4Model.Config):
        super().__init__(config, None)
        self.offset = len(config.layers)
        names = {
            **_HEAD,
            **{
                f"attn.{name}": f"attention.{name}"
                for name in (
                    "attn_sink",
                    "kv_norm.weight",
                    "q_norm.weight",
                    "wo_a.weight",
                    "wo_b.weight",
                    "wkv.weight",
                    "wq_a.weight",
                    "wq_b.weight",
                )
            },
            **{
                f"hc_{part}_{name}": f"hc_{part}_{name}" for part in ("attn", "ffn") for name in ("fn", "base", "scale")
            },
            "attn_norm.weight": "attention_norm.weight",
            "ffn_norm.weight": "ffn_norm.weight",
            "ffn.gate.weight": "feed_forward.router.gate.weight",
            "ffn.gate.bias": "feed_forward.expert_bias_E",
            "ffn.experts.{}.w1.weight": "feed_forward.routed_experts.w1_EFD",
            "ffn.experts.{}.w2.weight": "feed_forward.routed_experts.w2.weight",
            "ffn.experts.{}.w3.weight": "feed_forward.routed_experts.w3_EFD",
            **{f"ffn.shared_experts.w{i}.weight": f"feed_forward.shared_experts.w{i}.weight" for i in (1, 2, 3)},
            **{f"ffn.w{i}.weight": f"feed_forward.w{i}.weight" for i in (1, 2, 3)},
        }
        self.from_hf_map = {"layers.{}." + hf: "layers.{}." + native for hf, native in names.items()}

    @cached_property
    def _shapes(self) -> dict[str, torch.Size]:
        with torch.device("meta"):
            return {
                f"mtp.{depth}.{key}": tensor.shape
                for depth, layer in enumerate(self.model_config.mtp_layers)
                for key, tensor in layer.build().state_dict().items()
            }

    def _check(self, state: dict[str, torch.Tensor], *, complete: bool) -> None:
        for key in state:
            depth = int(key.split(".", 2)[1])
            if not 0 <= depth < len(self.model_config.mtp_layers):
                raise ValueError(f"Unexpected DeepSeek V4 prediction depth in {key}")
        if complete:
            for key, shape in self._shapes.items():
                if key not in state or state[key].shape != shape:
                    raise ValueError(f"Missing or incompatible DeepSeek V4 MTP weight: {key}")

    def export(self, state: dict[str, torch.Tensor], *, complete: bool) -> dict[str, torch.Tensor]:
        self._check(state, complete=complete)
        native = {key.replace("mtp.", "mtp_layers.", 1): value for key, value in state.items()}
        result = {}
        for key, value in super().to_hf(native).items():
            _, index, suffix = key.split(".", 2)
            result[f"mtp.{int(index) - self.offset}.{suffix}"] = value
        return result

    def restore(self, state: dict[str, torch.Tensor], *, complete: bool) -> dict[str, torch.Tensor]:
        numbered = {}
        for key, value in state.items():
            _, index, suffix = key.split(".", 2)
            if not index.isdecimal() or int(index) >= len(self.model_config.mtp_layers):
                raise ValueError(f"Unexpected DeepSeek V4 prediction depth in {key}")
            if suffix.startswith("ffn.experts."):
                # The upstream merger stacks by count. A wrong expert ID must
                # never replace a missing expert or be left over after a stack.
                expert = suffix.split(".", 3)[2]
                feed_forward = self.model_config.mtp_layers[int(index)].feed_forward
                if not expert.isdecimal() or int(expert) >= getattr(feed_forward, "num_experts", 0):
                    raise ValueError(f"Unexpected DeepSeek V4 MTP expert in {key}")
            numbered[f"layers.{self.offset + int(index)}.{suffix}"] = value
        result = {k.replace("mtp_layers.", "mtp.", 1): v for k, v in super().from_hf(numbered).items()}
        self._check(result, complete=complete)
        return result
