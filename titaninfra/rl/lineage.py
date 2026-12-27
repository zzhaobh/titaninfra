import json
import logging
from collections.abc import Mapping
from pathlib import Path

from titaninfra.config.monitoring import validate_run_id

logger = logging.getLogger(__name__)


def validate_stream_cursor(state: Mapping[str, object]) -> None:
    """A cursor over previously selected IDs cannot address the original stream."""
    if "prompt_filter" in state:
        raise ValueError(
            "This prompt_filter checkpoint uses a selected dataset. Resume with the revision that created it."
        )


def restored_empty_steps(state: Mapping[str, object], limit: int) -> int:
    """Read the transient retry count derived by the synchronous trainer service."""
    if "consecutive_empty" not in state:
        return 0
    count, serial = state["consecutive_empty"], state.get("step_serial")
    if type(count) is not int or type(serial) is not int or not 0 <= count <= serial:
        raise ValueError("Invalid consecutive_empty in the resumed synchronous stream")
    if count > limit:
        raise RuntimeError("Restored stream already exceeded schedule.max_consecutive_empty_steps")
    return count


def validate_logging_lineage(lineage):
    if not isinstance(lineage, Mapping):
        raise ValueError("logging_lineage must be a mapping")
    if set(lineage) != {"run_id", "attempt", "wandb_run_id"}:
        raise ValueError("logging_lineage must contain exactly run_id, attempt, and wandb_run_id")
    try:
        validate_run_id(lineage.get("run_id"))
    except ValueError as error:
        raise ValueError(f"logging_lineage.run_id: {error}") from error
    attempt = lineage.get("attempt")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("logging_lineage.attempt must be a positive integer")
    wandb_id = lineage.get("wandb_run_id")
    if wandb_id is not None and (not isinstance(wandb_id, str) or not wandb_id.strip()):
        raise ValueError("logging_lineage.wandb_run_id must be a nonempty string or null")


def restore_logging_lineage(train, *, bound: bool = False):
    from titaninfra.rl.checkpoint_integrity import SIDECAR_NAME, bound_resume_location, latest_checkpoint_step

    if bound:
        if train.resume_from:
            parent, step = bound_resume_location(Path(train.resume_from))
        else:
            parent, step = Path(train.dump_folder) / train.ckpt_subdir, None
        if step is None:
            step = latest_checkpoint_step(parent)
        if step is None:
            return
        path = parent / f"step-{step}" / SIDECAR_NAME
    else:
        if not train.resume_from:
            return
        from titaninfra.utils.resume import _find_latest_step, _list_checkpoints, _resolve_resume_parent

        request = Path(train.resume_from)
        _, explicit_step = bound_resume_location(request)
        if explicit_step is not None:
            path = request / SIDECAR_NAME
        else:
            parent = Path(_resolve_resume_parent(train.resume_from))
            steps = _list_checkpoints(str(parent))
            if not steps:
                logger.debug("RL resume has no checkpoint logging lineage at %s", parent)
                return
            path = parent / _find_latest_step(steps) / SIDECAR_NAME
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.debug("RL resume has no checkpoint logging lineage at %s", path)
        return
    if not isinstance(state, dict):
        raise ValueError(f"committed sidecar {path} must hold a JSON object")
    validate_stream_cursor(state)
    if "logging_lineage" not in state:
        logger.debug("RL resume checkpoint has no logging lineage: %s; retaining configured defaults", path)
        return
    lineage = state["logging_lineage"]
    validate_logging_lineage(lineage)
    if train.logging.run_id is None:
        train.logging.run_id = lineage["run_id"]
        logger.info("Restored RL logging run_id=%s from checkpoint lineage", lineage["run_id"])
    if train.wandb_run_id is None and lineage.get("wandb_run_id") is not None:
        train.wandb_run_id = lineage["wandb_run_id"]
    if lineage.get("wandb_run_id") is None:
        logger.debug("RL checkpoint lineage has no W&B run id: %s", path)
