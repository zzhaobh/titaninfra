import os
from dataclasses import dataclass
from pathlib import Path

from titaninfra.config import LoggingConfig
from titaninfra.config.monitoring import validate_run_id


@dataclass(frozen=True)
class RunPaths:
    attempt_root: Path
    run_manifest: Path
    resolved_config: Path
    console: Path
    metrics: Path
    workers: Path
    resources: Path
    failures: Path
    tensorboard: Path
    wandb: Path
    profiles: Path
    project: str | None = None

    @property
    def log_root(self) -> Path:
        return self.attempt_root.parents[3 if self.project is not None else 2]

    @property
    def trackio_dir(self) -> Path:
        return self.log_root / "trackio"


def resolve_run_paths(
    logging_config: LoggingConfig, *, dump_folder: str | Path,
    inferred_task: str, run_id: str, attempt: int,
) -> RunPaths:
    task = logging_config.task if logging_config.task is not None else inferred_task
    identity = logging_config.run_id if logging_config.run_id is not None else run_id
    number = logging_config.attempt if logging_config.attempt is not None else attempt
    if task not in {"pretrain", "sft", "cpt", "rl"}:
        raise ValueError("invalid logging task")
    validate_run_id(identity)
    if type(number) is not int or number < 1:
        raise ValueError("attempt must be a positive integer")
    root = Path(logging_config.log_root) if logging_config.log_root is not None else Path(dump_folder) / "logs"
    project = logging_config.archive_project
    if project is not None:
        root = root / validate_run_id(project)
    root = Path(os.path.abspath(root)) / task / identity / f"attempt-{number:04d}"
    return RunPaths(root, root / "run.json", root / "resolved_config.json", root / "console.log",
                    root / "metrics.jsonl", root / "workers", root / "resources", root / "failures",
                    root / "tensorboard", root / "wandb", root / "profiles", project)


def claim_run_paths(paths: RunPaths, *, require_new_run: bool = False) -> None:
    root = paths.attempt_root
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("attempt_root must be absolute and normalized")
    fd = os.open(root.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for index, part in enumerate(root.parts[1:]):
            try:
                os.mkdir(part, dir_fd=fd)
            except FileExistsError:
                if index == len(root.parts) - 2 or (require_new_run and index == len(root.parts) - 3):
                    raise
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as error:
                if os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode & 0o170000 == 0o120000:
                    raise ValueError("symlink in run path") from error
                raise
            os.close(fd)
            fd = child
    finally:
        os.close(fd)
