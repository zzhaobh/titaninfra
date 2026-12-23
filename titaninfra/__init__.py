"""TitanInfra public API for Pretrain, SFT, and CPT.

Typical usage:

    from titaninfra import ModelConfig, StreamConfig, TrainConfig, Trainer

    result = Trainer(
        model=ModelConfig(
            name="qwen3/8B",
            dtype="bf16",
            param_dtype="fp32",
            attn_backend="flex",
            attn_mask_type="block_causal",
            ac_mode="selective",
            compile=False,
        ),
        train=TrainConfig(
            local_batch_size=1,
            global_batch_size=-1,
            seq_len=4096,
            steps=100,
            optimizer_name="AdamW",
            lr=1e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            optimizer_state_dtype="fp32",
            warmup_steps=10,
            min_lr_ratio=0.1,
            lr_decay_type="cosine",
            max_grad_norm=1.0,
        ),
        streams=[StreamConfig(local="/data/train", tokenizer_name="qwen3")],
    )
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("titaninfra")
except PackageNotFoundError:
    __version__ = "1.4.0"

_LAZY_EXPORTS = {
    "MessageCenter": ("titaninfra.message_center", "MessageCenter"),
    "MessageMaskConfig": ("titaninfra.config", "MessageMaskConfig"),
    "ModelConfig": ("titaninfra.config", "ModelConfig"),
    "DiagnosticsConfig": ("titaninfra.config", "DiagnosticsConfig"),
    "BlockMetricsConfig": ("titaninfra.config", "BlockMetricsConfig"),
    "TrainConfig": ("titaninfra.config", "TrainConfig"),
    "StreamConfig": ("titaninfra.config", "StreamConfig"),
    "PackStrategy": ("titaninfra.config", "PackStrategy"),
    "Trainer": ("titaninfra.trainer", "Trainer"),
    "TrainResult": ("titaninfra.trainer", "TrainResult"),
    "to_hf": ("titaninfra.convert", "to_hf"),
    "from_hf": ("titaninfra.convert", "from_hf"),
    "download_hf_assets": ("titaninfra.tools", "download_hf_assets"),
    "compare_losses": ("titaninfra.tools", "compare_losses"),
    "diagnose_hf_checkpoint": ("titaninfra.tools", "diagnose_hf_checkpoint"),
    "get_template": ("titaninfra.data.templates", "get_template"),
    "list_templates": ("titaninfra.data.templates", "list_templates"),
    "register_template": ("titaninfra.data.templates", "register_template"),
    "MoEHealthPlugin": ("titaninfra.monitoring", "MoEHealthPlugin"),
    "MoEBiasSchedule": ("titaninfra.config.train", "MoEBiasSchedule"),
}

__all__ = [
    "MessageCenter",
    "MessageMaskConfig",
    "ModelConfig",
    "DiagnosticsConfig",
    "BlockMetricsConfig",
    "TrainConfig",
    "StreamConfig",
    "PackStrategy",
    "Trainer",
    "TrainResult",
    "to_hf",
    "from_hf",
    "download_hf_assets",
    "compare_losses",
    "diagnose_hf_checkpoint",
    "get_template",
    "list_templates",
    "register_template",
    "MoEHealthPlugin",
    "MoEBiasSchedule",
]


def __getattr__(name: str):
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
