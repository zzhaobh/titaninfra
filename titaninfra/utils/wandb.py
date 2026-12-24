"""WandB environment and MetricsProcessor configuration helpers.

A wandb_state.json file lets DCP resume continue the same WandB run instead of
creating a new run.
"""

import importlib.util
import json
import logging
import os
import re
import tempfile
from typing import TYPE_CHECKING

from titaninfra.config.schedule import resolve_schedule

if TYPE_CHECKING:
    from titaninfra.config import TrainConfig
    from titaninfra.monitoring.run import RunPaths

logger = logging.getLogger(__name__)

WANDB_STATE_FILE = "wandb_state.json"
# Track only optional metadata written by this helper. Do not erase the
# launcher's settings or values changed by the caller between invocations.
_metadata_overrides: dict[str, tuple[str | None, str]] = {}


def _set_metadata(key: str, value: str | None, *, archived: bool) -> None:
    current = os.environ.get(key)
    last = _metadata_overrides.get(key)
    if last is not None and current != last[1]:
        _metadata_overrides.pop(key)
        last = None
    if value is not None:
        _metadata_overrides[key] = (last[0] if last else current, value)
        os.environ[key] = value
    elif archived and last is not None:
        original, _ = _metadata_overrides.pop(key)
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original


def setup_wandb_env(
    config: "TrainConfig",
    dump_folder: str = "",
    is_resume: bool = False,
    *,
    resume_folders: tuple[str, ...] = (),
    rl: bool = False,
) -> None:
    """Configure WandB environment variables for a training run.

    During DCP resume, restore run_id from wandb_state.json and set
    WANDB_RESUME=allow so logging continues the existing run.
    """
    if not resolve_schedule(config, rl=rl).wandb:
        return

    if importlib.util.find_spec("wandb") is None:
        logger.warning("W&B logging requires wandb. Install it or set logging.wandb.enabled=False.")

    run_id = config.wandb_run_id
    archived = isinstance(getattr(getattr(config, "logging", None), "archive_project", None), str)

    if is_resume and run_id is None:
        folders = (dump_folder, *resume_folders)
        if archived:
            # Prefer newest-first archive attempts over checkpoint directories,
            # and never infer an archived ID from a shared legacy dump folder.
            attempts, sources = [], []
            for folder in resume_folders:
                if not folder:
                    continue
                if re.fullmatch(r"attempt-\d+", os.path.basename(os.path.normpath(folder))):
                    attempts.append(folder)
                elif not dump_folder or os.path.abspath(folder) != os.path.abspath(dump_folder):
                    sources.append(folder)
            folders = (*attempts, *sources)
        for folder in folders:
            if folder:
                run_id = _load_wandb_run_id(folder)
                if run_id is not None:
                    logger.info(f"从 {WANDB_STATE_FILE} 恢复 WandB run_id={run_id}")
                    break

    if archived and run_id is None:
        # A previous experiment in the same interpreter may have resumed an SDK run.
        os.environ.pop("WANDB_RUN_ID", None)
        os.environ.pop("WANDB_RESUME", None)

    # Continue an existing run when an ID is available.
    if run_id is not None:
        os.environ["WANDB_RUN_ID"] = run_id
        os.environ["WANDB_RESUME"] = "allow"

    # Propagate remaining optional environment variables.
    env_mappings = {
        "WANDB_PROJECT": config.wandb_project,
        "WANDB_TEAM": config.wandb_entity,
        "WANDB_RUN_NAME": config.wandb_run_name,
        "WANDB_RUN_TAGS": config.wandb_tags,
        "WANDB_RUN_NOTES": config.wandb_notes,
        "WANDB_MODE": config.wandb_mode,
    }
    for env_key, value in env_mappings.items():
        if env_key in {"WANDB_TEAM", "WANDB_RUN_NAME", "WANDB_RUN_TAGS", "WANDB_RUN_NOTES"}:
            _set_metadata(env_key, value, archived=archived)
        elif value is not None:
            os.environ[env_key] = value

    resume_hint = f"，续写 run_id={run_id}" if run_id else ""
    logger.info(
        f"WandB 已启用，项目: {config.wandb_project or os.getenv('WANDB_PROJECT', 'torchtitan')}，"
        f"模式: {config.wandb_mode or 'offline'}{resume_hint}"
    )


def save_wandb_run_id(dump_folder: str, *, run_paths: "RunPaths | None" = None) -> None:
    """Persist the run ID in the explicit attempt, or the legacy output folder."""
    if run_paths is not None:
        import wandb

        if wandb.run is not None and wandb.run.id:
            _write_wandb_run_id(str(run_paths.attempt_root), wandb.run.id)
        return
    try:
        import wandb

        if wandb.run is not None and wandb.run.id:
            path = os.path.join(dump_folder, WANDB_STATE_FILE)
            os.makedirs(dump_folder, exist_ok=True)
            with open(path, "w") as f:
                json.dump({"run_id": wandb.run.id}, f)
            logger.info(f"WandB run_id={wandb.run.id} 已保存到 {path}")
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"保存 WandB run_id 失败: {e}")


def _write_wandb_run_id(directory: str, run_id: str) -> None:
    path = os.path.join(directory, WANDB_STATE_FILE)
    temporary = None
    stream = None
    try:
        stream = tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=f".{WANDB_STATE_FILE}.",
                                             suffix=".tmp", delete=False)
        temporary = stream.name
        json.dump({"run_id": run_id}, stream)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        stream = None
        os.replace(temporary, path)
    except BaseException:
        if stream is not None:
            try:
                stream.close()
            except BaseException:
                pass
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
        raise


def _load_wandb_run_id(dump_folder: str) -> str | None:
    """Read a previously saved run ID, returning None when unavailable."""
    path = os.path.join(dump_folder, WANDB_STATE_FILE)
    try:
        with open(path) as f:
            return json.load(f).get("run_id")
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return None


def build_metrics_config(
    train_config: "TrainConfig", *, run_paths: "RunPaths | None" = None, model_config=None, defer_wandb=False
):
    """Build the existing metrics processor, optionally routing exporters to an attempt."""
    from torchtitan.observability.metrics import MetricsProcessor

    plan = resolve_schedule(train_config)
    processor = MetricsProcessor
    if not plan.metrics.enabled:
        from titaninfra.engine._monitoring import DiagnosticMetrics

        processor = DiagnosticMetrics

    # A diagnostic or resource sample can still need its own destination
    # when periodic training scalars are disabled.
    loggers = []
    if plan.tensorboard:
        if run_paths is None:
            from torchtitan.observability.metrics import TensorBoardLogger

            loggers.append(TensorBoardLogger.Config())
        else:
            from titaninfra.monitoring.adapters import RunTensorBoardConfig

            loggers.append(RunTensorBoardConfig(output_dir=str(run_paths.tensorboard)))
    if plan.wandb:
        from titaninfra.monitoring.adapters import RunWandBConfig
        from titaninfra.monitoring.experiment import selected_hparams

        display_name = None
        if run_paths is not None and (run_paths.project is not None or train_config.logging.scheduled):
            display_name = train_config.wandb_run_name or run_paths.attempt_root.parent.name
        loggers.append(
            RunWandBConfig(
                output_dir=str(run_paths.attempt_root) if run_paths is not None else None,
                selected_config={} if defer_wandb else selected_hparams(model_config, train_config),
                display_name=display_name,
                defer_init=defer_wandb,
            )
        )

    return processor.Config(
        log_freq=plan.metrics.interval,
        loggers=loggers,
        disable_color_printing=False,
    )
