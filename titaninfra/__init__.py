"""Public entry points for Pretrain, SFT, CPT and reinforcement learning.

Trainer reads streams through the configured loader. For Kimi-VL-A3B,
use the registry name "kimi_k2_7/Kimi-VL-A3B", the "kimi_vl" encoder and
data_loading="full_preload". Trainer starts the job when called.
titaninfra.rl.RLTrainer builds a controller whose run() method starts RL.

See docs/assets/kimi_vl/ for complete runnable recipes and docs/en/public-api.md
for the roles, input formats and return values of the exported helpers.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import TYPE_CHECKING

try:
    __version__ = _pkg_version("titaninfra")
except PackageNotFoundError:
    __version__ = "1.4.0"

if TYPE_CHECKING:
    from titaninfra.convert import from_hf, to_hf
    from titaninfra.data.templates import get_template, list_templates, register_template
    from titaninfra.message_center import MessageCenter
    from titaninfra.monitoring import MoEHealthPlugin
    from titaninfra.tools import compare_losses, diagnose_hf_checkpoint, download_hf_assets
    from titaninfra.trainer import Trainer, TrainResult

_LAZY_EXPORTS = {
    "from_hf": "titaninfra.convert",
    "to_hf": "titaninfra.convert",
    "get_template": "titaninfra.data.templates",
    "list_templates": "titaninfra.data.templates",
    "register_template": "titaninfra.data.templates",
    "MessageCenter": "titaninfra.message_center",
    "MoEHealthPlugin": "titaninfra.monitoring",
    "compare_losses": "titaninfra.tools",
    "diagnose_hf_checkpoint": "titaninfra.tools",
    "download_hf_assets": "titaninfra.tools",
    "TrainResult": "titaninfra.trainer",
    "Trainer": "titaninfra.trainer",
}

__all__ = [
    "MessageCenter",
    "MoEHealthPlugin",
    "TrainResult",
    "Trainer",
    "compare_losses",
    "diagnose_hf_checkpoint",
    "download_hf_assets",
    "from_hf",
    "get_template",
    "list_templates",
    "register_template",
    "to_hf",
]


def __getattr__(name: str):
    try:
        module_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
