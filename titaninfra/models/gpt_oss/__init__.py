"""TitanInfra GPT-OSS family adapter over upstream torchtitan.models.gpt_oss.

The model implementation, flavors, sharding declarations, and state-dict
adapter live upstream in torchtitan (commit 429b33b9). TitanInfra keeps only
the family entry point expected by titaninfra.models.load_model_spec and the
supported parallelism contract for this family.

GPT-OSS-20B and GPT-OSS-120B both use hidden_size=2880 and per-expert
intermediate_size=2880. Since 2880 % 256 == 64, they violate the DeepEP /
HybridEP combine kernel static assertion (kHidden % 256 == 0 in combine.cuh
and hybrid_combine.cuh) and must run ep_backend="standard" (NCCL AllToAll).
GPT-OSS has no tensor-parallel path: tp must stay 1 (EP / FSDP / CP only).
"""

from torchtitan.models.gpt_oss import (
    MODEL_FLAVORS,
    GptOssModel,
)
from torchtitan.models.gpt_oss import (
    build_model_config as _upstream_build_model_config,
)

__all__ = [
    "GptOssModel",
    "MODEL_FLAVORS",
    "build_model_config",
    "gpt_oss_configs",
    "gptoss_configs",
    "model_registry",
]

# titaninfra.models.load_model_spec lists these keys when a flavor is unknown.
gpt_oss_configs = MODEL_FLAVORS
# Backward-compatible name used by older flavor-discovery tooling.
gptoss_configs = MODEL_FLAVORS


def _reject_tensor_parallelism(flavor: str, parallelism) -> None:
    """Fail loudly when GPT-OSS is asked to run with tensor parallelism."""
    if parallelism is None:
        return
    tp = parallelism.tensor_parallel_degree
    if tp > 1:
        raise ValueError(
            f"gpt_oss/{flavor} does not support tensor parallelism "
            f"(tensor_parallel_degree={tp}). GPT-OSS supports EP / FSDP / CP "
            "only; set tp=1 and use ep, dp_shard, and cp instead."
        )


def build_model_config(
    flavor: str,
    *,
    parallelism,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
) -> GptOssModel.Config:
    """Build an upstream GPT-OSS config with the TitanInfra TP guard."""
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    _reject_tensor_parallelism(flavor, parallelism)
    return _upstream_build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
    )


def model_registry(
    flavor: str,
    attn_backend: str = "flex",
    parallelism=None,
    seq_len: int | None = None,
) -> GptOssModel.Config:
    """Build a GPT-OSS config for the TitanInfra model registry.

    Delegates flavor construction to upstream torchtitan.models.gpt_oss with
    TitanInfra's flex attention default and an explicit TP>1 rejection.
    """
    if flavor not in MODEL_FLAVORS:
        raise KeyError(flavor)
    if parallelism is None:
        from torchtitan.config.parallelism import ParallelismConfig

        parallelism = ParallelismConfig()
    _reject_tensor_parallelism(flavor, parallelism)
    return _upstream_build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
    )
