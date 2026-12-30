"""Project text GRPO trainers onto ordinary vLLM policy receivers."""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from titaninfra.rl.weights.hf_source import ExportScope


def _shared_embedding(embedding: torch.Tensor, head: torch.Tensor) -> bool:
    """state_dict() detaches each alias. Compare views without gathering or reading weights."""
    if embedding.shape != head.shape or embedding.dtype != head.dtype:
        return False
    if isinstance(embedding, DTensor) or isinstance(head, DTensor):
        if not isinstance(embedding, DTensor) or not isinstance(head, DTensor):
            return False
        if embedding.device_mesh != head.device_mesh or embedding.placements != head.placements:
            return False
        embedding, head = embedding.to_local(), head.to_local()
    return not embedding.is_meta and embedding.numel() > 0 and embedding.is_set_to(head)


def policy_export(
    family: str,
    state_dict: Mapping[str, torch.Tensor],
    adapter: Any,
    expected_hf_keys: Iterable[str],
    revision: str,
    *,
    expected_enabled: bool,
) -> tuple[dict[str, torch.Tensor], Any, ExportScope, tuple[str, ...]]:
    """Restrict both sides of the independent HF scope check before planning gathers."""
    if family not in ("deepseek_v3", "deepseek_v4", "qwen3_5"):
        raise ValueError(f"Unsupported text policy family {family!r}")
    spec = adapter.model_config
    depth = len(spec.mtp_layers)
    v4 = family == "deepseek_v4"
    capacity = spec.num_nextn_predict_layers if v4 else 1
    if bool(depth) is not expected_enabled or (depth and depth != capacity):
        raise ValueError(f"Invalid {family} MTP depth {depth} for expected_enabled={expected_enabled}")

    native = "mtp" if v4 else "mtp_layers"
    prefixes = tuple(f"{native}.{i}." for i in range(capacity if v4 else depth))
    if depth:
        projection = "e_proj.weight" if v4 else "eh_proj.weight"
        for prefix in prefixes:
            if prefix + projection not in state_dict:
                raise ValueError(f"Missing MTP projection {prefix}{projection}")
    elif v4:
        # V4's historical disabled model registers inactive copies of its last
        # transformer block under mtp.N. A real predictor has extra head fields.
        from titaninfra.models.deepseek_v4 import has_mtp_weights

        if has_mtp_weights(spec, state_dict, hf=False):
            raise ValueError("Unexpected active DeepSeek V4 MTP weights")
    policy = {key: value for key, value in state_dict.items() if not key.startswith(prefixes)}
    if not policy or any(key.startswith(("mtp.", "mtp_layers.")) for key in policy):
        raise ValueError(f"Invalid {family} MTP policy layout")

    # A V3 checkpoint adapter synthesizes predictor copies even from a lone
    # trunk embedding or head. Leave that adapter and its index intact for DCP.
    serving = type(adapter)(replace(spec, mtp_layers=[]), adapter.hf_assets_path)
    scope = ExportScope(("model.", "lm_head."), (), revision)
    if family == "deepseek_v3":
        predictor = (f"model.layers.{len(spec.layers)}.",)
    elif v4:
        predictor = prefixes
    else:
        predictor = ("mtp.",)
        if serving.hf_language_model_prefix != adapter.hf_language_model_prefix:
            raise ValueError("Qwen3.5 HF policy prefix changed during export")
        text = (
            ("model.language_model.",)
            if serving.hf_language_model_prefix == "model.language_model"
            else ("model.embed_tokens.", "model.layers.", "model.norm.")
        )
        if spec.hf_tie_word_embeddings != spec.enable_weight_tying:
            raise ValueError("Qwen3.5 HF and trainer weight tying must agree")
        if spec.hf_tie_word_embeddings:
            if not {"tok_embeddings.weight", "lm_head.weight"} <= policy.keys() or not _shared_embedding(
                policy["tok_embeddings.weight"], policy["lm_head.weight"]
            ):
                raise ValueError("Expected Qwen3.5 embedding and lm_head to alias")
            del policy["lm_head.weight"]
        else:
            text = (*text, "lm_head.")
        scope = ExportScope(text, ("model.visual.",), revision)
    expected = tuple(key for key in expected_hf_keys if not key.startswith(predictor))
    return policy, serving, scope, expected
