"""Build a local logs-only Mini recipe without starting the trainer or the dashboard."""

from pathlib import Path

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.monitoring.config import LoggingConfig, TrackioConfig, WandbConfig


def local_experiment(root: Path, *, wandb=True, trackio=True, save_weights=False):
    base = build_config(root=root / "training")
    logging = LoggingConfig(
        log_root=str(root / "experiments"),
        project="titaninfra",
        experiment_name="inkling2-mini-grpo",
        wandb=WandbConfig(enabled=wandb),
        trackio=TrackioConfig(enabled=trackio),
        save_weights=save_weights,
    )
    train = base.train.model_copy(
        update={
            "logging": logging,
            "enable_wandb": wandb,
            "wandb_project": logging.project,
            "wandb_mode": "offline",
        }
    )
    return base.model_copy(update={"train": train})
