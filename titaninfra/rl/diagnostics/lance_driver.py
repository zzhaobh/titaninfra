"""Keep optional trajectory delivery independent of optimizer commits."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.monitoring.output import RunOutput
    from titaninfra.rl.scheduling.controller import StepResult

logger = logging.getLogger(__name__)


def processor_revision(hf_path: str | None) -> str:
    """Identify the exact local processor assets and image serialization code."""
    from titaninfra.data.multimodal import image_processor
    from titaninfra.recipes.action.assets import asset_hashes
    from titaninfra.rl import vision

    files = {}
    if hf_path:
        root = Path(hf_path)
        files.update(asset_hashes(root))
        for pattern in ("*processor*.py", "tokenization_*.py", "*.model", "*processor_config.json"):
            for asset in root.glob(pattern):
                if asset.is_file():
                    with asset.open("rb") as stream:
                        files[asset.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    for module in (image_processor, vision):
        files[module.__name__] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


class LanceDelivery:
    """A failed diagnostic must remain visible without rolling back training."""

    def __init__(self, output: RunOutput, hf_path: str | None):
        self._writer = None
        self._lost: set[int] = set()
        self._errors: set[str] = set()
        self._counts = None
        try:
            from titaninfra.rl.diagnostics.lance import RolloutLanceWriter

            self._writer = RolloutLanceWriter(
                output.paths.attempt_root,
                output.schedule.rl.rollout_lance_queue_size,
                run_id=output.identity.run_id,
                attempt=output.identity.attempt,
                artifact_revision=output.state["resolved_config_sha256"],
                processor_revision=processor_revision(hf_path),
            )
        except Exception as exc:
            self._error("open", exc)

    def _error(self, stage: str, error: Exception) -> None:
        # Do not copy tool payloads, local paths or exceptions into public records.
        code = f"{stage}/{type(error).__name__}"
        self._errors.add(code)
        logger.warning("Rollout Lance delivery incomplete (%s)", code)

    def submit(self, draw: int, result: StepResult, drawn_groups: int) -> None:
        from titaninfra.rl.scheduling.controller import RunState

        if self._writer is None:
            self._lost.add(draw)
            return
        groups = result.rollout_groups
        try:
            if groups is None and (result.state is RunState.COMMITTED or result.rollout_metrics is not None):
                raise ValueError("resolved draw missing raw groups")
            if result.optimizer_updated and not result.lance_admitted:
                raise ValueError("updated draw missing admitted groups")
            columns = result.lance_columns if result.optimizer_updated else None
            if result.optimizer_updated and not columns:
                raise ValueError("updated draw missing packed columns")
            self._writer.submit(
                draw,
                tuple(groups or ()),
                admitted=result.lance_admitted,
                rejections=result.lance_rejections,
                committed_version=result.committed_version,
                optimizer_updated=result.optimizer_updated,
                drawn_groups=drawn_groups,
                committed=result.state is RunState.COMMITTED,
                index_by_group=columns[0]["indices"] if columns else None,
                columns=columns,
            )
        except Exception as exc:
            self._lost.add(draw)
            self._error("submit", exc)

    def close(self, *, aborted: bool = False) -> dict:
        if self._counts is not None:
            return self._counts
        counts = {}
        if self._writer is not None:
            try:
                self._writer.close(aborted=aborted or bool(self._lost))
            except Exception as exc:
                self._error("close", exc)
            counts = self._writer.counts
            self._lost.update(counts.get("lost_steps", ()))
        counts.update(
            complete=not (aborted or self._errors or self._lost),
            lost_steps=sorted(self._lost),
            errors=sorted(self._errors),
        )
        self._counts = counts
        return counts
