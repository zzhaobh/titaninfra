"""Disambiguate archived options whose old factories ignored the requested value."""

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig


# Before Gemma4 overrides reached the separate routed branch, the model always
# used these flavor defaults. Keep this table shared with the model factory.
GEMMA4_TOP_K = {"debugmodel": 4, "26B-A4B": 8}


def model_execution(model: "ModelConfig", fields: Mapping[str, object] | None = None) -> dict | None:
    """Bind only ambiguous choices to the original serialized model section."""
    choice: dict[str, object]
    if model.family == "qwen2_5" and model.attn_backend == "varlen":
        choice = {"attn_backend": model.attn_backend}
    elif model.family in {"deepseek_v3", "deepseek_v4"} and model.moe_aux_loss_coeff:
        choice = {"moe_aux_loss_coeff": model.moe_aux_loss_coeff}
    elif (
        model.family == "gemma4"
        and model.moe_top_k is not None
        and model.moe_top_k != GEMMA4_TOP_K.get(model.flavor.removesuffix("_titaninfra"))
    ):
        choice = {"moe_top_k": model.moe_top_k}
    else:
        return None
    original = model.model_dump(mode="json") if fields is None else dict(fields)
    digest = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    return {**choice, "model_sha256": digest}


def validate_model_execution(model: "ModelConfig", fields: Mapping[str, object], receipt: object) -> None:
    expected = model_execution(model, fields)
    if expected is None:
        if receipt is not None:
            raise ValueError(f"Unexpected model_execution for {model.name!r}")
        return
    if isinstance(receipt, Mapping) and receipt == expected and all(
        type(receipt[key]) is type(value) for key, value in expected.items()
    ):
        return
    option = next(k for k in expected if k != "model_sha256")
    raise ValueError(
        f"Cannot establish the archived model.{option} for {model.name!r}. Older factories ignored this "
        "setting. Supply model_execution from the matching verified run.json or replay with the original code."
    )
