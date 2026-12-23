"""Public entry points for Pretrain, SFT, CPT and reinforcement learning.

Trainer reads streams through the configured loader. For Kimi-VL-A3B,
use the registry name "kimi_k2_7/Kimi-VL-A3B", the "kimi_vl" encoder and
data_backend="in_memory". Trainer starts the job when called.
titaninfra.rl.RLTrainer builds a controller whose run() method starts RL.

See docs/assets/kimi_vl/ for complete runnable recipes and docs/en/public-api.md
for the roles, input formats and return values of the exported helpers.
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
