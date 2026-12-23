"""Shared local experiment projections. Never pass raw recipes to optional SDKs."""

import logging
import math
import shlex


def finite_scalars(metrics):
    """Project only host scalars. Never call item() on an accelerator tensor."""
    return {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }


def selected_hparams(model, train, *, rl=None):
    """Allowlist effective settings and omit raw data, paths, prompts and SDK credentials."""
    values = {"model": model.name, "save_weights": train.logging.save_weights}
    for key in (
        "optimizer_name",
        "lr",
        "lr_decay_type",
        "min_lr_ratio",
        "weight_decay",
        "layer_lr_overrides",
        "warmup_steps",
        "warmup_ratio",
        "global_batch_size",
        "local_batch_size",
        "seq_len",
        "steps",
        "seed",
        "log_interval",
        "ckpt_interval",
    ):
        values[key] = getattr(train, key, None)
    if any(getattr(train.logging, key, None) is not None for key in ("metrics", "diagnostics", "checkpoint")):
        from titaninfra.monitoring.schedule import resolve_schedule

        values["schedule"] = resolve_schedule(train).model_dump(mode="json")
    if train.optimizer_name in ("MuonAdamW", "DistMuon"):
        values["muon_lr"] = train.muon_lr
        values["muon_scale_factor"] = train.muon_scale_factor
    if rl is not None:
        for key in ("temperature", "top_p", "top_k", "max_prompt_tokens", "max_response_tokens"):
            values[key] = getattr(rl.rollout, key)
        values["rollout_seed"] = rl.rollout.seed
        values["group_size"] = rl.algorithm.group_size
        values["num_prompts_per_step"] = rl.algorithm.num_prompts_per_step
    return {key: value for key, value in values.items() if value is not None}


def trackio_enabled(train):
    config = getattr(train.logging, "trackio", None)
    return config is not None and config.enabled


class TrackioProjection:
    """Queue explicit axes with each immutable scalar batch, including fractional host timestamps."""

    def __init__(self, output, hparams, queue_config=None, *, rl=False):
        from titaninfra.config.diagnostics import MetricQueueConfig
        from titaninfra.monitoring.trackio import TrackioLogger
        from titaninfra.rl.diagnostics.metric_queue import QueuedLogger

        paths, identity = output.paths, output.identity
        self._rl = rl
        limits = queue_config or MetricQueueConfig()
        writer = TrackioLogger(
            directory=paths.trackio_dir,
            project=paths.project,
            task=identity.task,
            run_id=identity.run_id,
            attempt=identity.attempt,
            config=hparams,
            timeout_seconds=min(7.0, limits.timeout_seconds * 0.75),
        )
        self._queue = QueuedLogger(writer, limits)
        command = (
            f"TRACKIO_DIR={shlex.quote(str(paths.trackio_dir))} TRACKIO_STORAGE_MODE=jsonl "
            f"trackio show --project {shlex.quote(paths.project)} --host 127.0.0.1"
        )
        output.state["trackio"] = {"directory": str(paths.trackio_dir), "dashboard_command": command}
        logging.getLogger(__name__).info("Local Trackio dashboard command: %s", command)

    def log(self, metrics, step):
        if not metrics:
            return
        if self._rl:
            from titaninfra.rl.diagnostics.metrics_projection import axis_for_metrics

            axis = axis_for_metrics(metrics)
        else:
            axis = "trainer/step"
        self._queue.log({**metrics, axis: step}, step)

    def log_system(self, metrics, timestamp):
        self._queue.log({**metrics, "system/sample_time": timestamp}, timestamp)

    def close(self):
        self._queue.close()


class _WandbDispatch:
    """Keep training and system records on the same SDK thread."""

    def __init__(self, logger):
        self.logger = logger

    def log(self, payload, step):
        method = self.logger.log_system if payload["system"] else self.logger.log
        method(payload["metrics"], step)

    def close(self):
        self.logger.close()


class OrdinaryProjection:
    """Borrowed by TorchTitan until its last completed metrics window."""

    def __init__(self, output, hparams, wandb, trackio):
        from titaninfra.config.diagnostics import MetricQueueConfig
        from titaninfra.rl.diagnostics.metric_queue import QueuedLogger

        self.output = output
        self.wandb = QueuedLogger(_WandbDispatch(wandb), MetricQueueConfig()) if wandb is not None else None
        self.trackio = TrackioProjection(output, hparams) if trackio else None

    def log(self, metrics, step):
        identity = self.output.identity
        self.output.metrics_sink.emit(
            {
                "event": "train_metrics",
                "task": identity.task,
                "run_id": identity.run_id,
                "attempt": identity.attempt,
                "trainer/step": step,
                "scalars": {key: value for key, value in metrics.items() if isinstance(value, (int, float))},
            }
        )
        metrics = finite_scalars(metrics)
        if not metrics:
            return
        if self.wandb is not None:
            self.wandb.log({"system": False, "metrics": metrics}, step)
        if self.trackio is not None:
            self.trackio.log(metrics, step)

    def log_system(self, metrics, timestamp):
        if self.wandb is not None:
            self.wandb.log({"system": True, "metrics": metrics}, timestamp)
        if self.trackio is not None:
            self.trackio.log_system(metrics, timestamp)

    def close(self):
        # Resource observations can arrive after the processor's final flush.
        pass

    def finish(self):
        try:
            if self.wandb is not None:
                self.wandb.close()
        finally:
            if self.trackio is not None:
                self.trackio.close()
