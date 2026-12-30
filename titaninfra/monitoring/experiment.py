"""Shared local experiment projections. Never pass raw recipes to optional SDKs."""

import logging
import math
import shlex
from types import SimpleNamespace


def ordinary_metric_names(metrics):
    """Match the RL history namespace while keeping the scheduler's raw keys."""
    if not any(key.startswith("lr/") for key in metrics):
        return metrics
    return {f"train/{key}" if key.startswith("lr/") else key: value for key, value in metrics.items()}


def finite_scalars(metrics):
    """Project only host scalars. Never call item() on an accelerator tensor."""
    return {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }


def _schedule_hparams(values, train, scheduler):
    """Project the phase lengths used by TorchTitan's scheduler before calibration."""
    steps = values["steps"]
    if steps is None:
        return
    warmup = values["warmup_steps"]
    if scheduler is not None:
        warmup = scheduler.warmup_steps
    elif values["warmup_ratio"] is not None:
        from titaninfra.config.train import resolve_warmup_steps

        warmup = resolve_warmup_steps(train, steps)
    if warmup is None:
        return
    if values["warmup_ratio"] is not None:
        values["warmup_steps"] = warmup
    # The pinned scheduler bounds warmup and decay locally without updating
    # its input config. Export the effective lengths without changing that recipe.
    horizon = getattr(scheduler, "total_steps", None) or steps
    warmup = min(horizon, warmup)
    if warmup != values["warmup_steps"]:
        values["resolved_warmup_steps"] = warmup
    decay_ratio = scheduler.decay_ratio if scheduler is not None else values["decay_ratio"]
    if decay_ratio is not None:
        values["resolved_decay_steps"] = min(horizon - warmup, round(horizon * decay_ratio))
    if scheduler is not None:
        minimum = scheduler.min_lr_factor
    else:
        minimum = 1.0 if values["lr_decay_type"] == "constant" else values["min_lr_ratio"]
    if minimum != values["min_lr_ratio"]:
        values["resolved_min_lr_ratio"] = minimum


def _lookahead(value, pp):
    """Use the same JSON scalar or integer list in local and SDK records."""
    if type(value) is str and value in ("auto", "full"):
        return value
    if isinstance(value, (list, tuple)) and len(value) == pp and all(type(n) is int and n > 0 for n in value):
        return list(value)
    return None


def _draft_only(train):
    return getattr(getattr(train, "speculative", None), "draft_only", False) is True


def performance_hparams(model, train, *, rl=None, trainer_config=None):
    """Project typed recipe settings and distinguish engine flags from preflight decisions."""
    from titaninfra.config import ModelConfig, TrainConfig
    from titaninfra.config._dist_muon import resolve_dist_muon_ctas
    from titaninfra.config._execution import Execution, resolve_execution

    if not isinstance(model, ModelConfig) or not isinstance(train, TrainConfig):
        return None
    requested = {
        "dtype": model.dtype,
        "param_dtype": model.param_dtype,
        "reduce_dtype": model.reduce_dtype,
        "fsdp_defer_gradient_reduction": model.fsdp_defer_gradient_reduction,
        "fsdp_symm_mem_scope": model.fsdp_symm_mem_scope,
        "fsdp_unshard_in_current_stream": model.fsdp_unshard_in_current_stream,
        "cpu_offload": model.cpu_offload,
        "ac_mode": model.ac_mode,
        "compile": model.compile,
        "enable_sequence_parallel": model.enable_sequence_parallel,
        "num_pp_microbatches": model.num_pp_microbatches,
        "accelerator_graph": train.accelerator_graph,
        "preprocess_microbatch_groups_lazily": train.preprocess_microbatch_groups_lazily,
    }
    # Keep region names in resolved_config.json. Counts describe only explicit
    # selections and do not establish which regions executed on a worker.
    for key in ("ac_save_regions", "ac_recompute_regions", "ac_offload_regions", "local_compile_regions"):
        regions = getattr(model, key)
        requested[f"{key}_count"] = None if regions is None else len(regions)
    pipeline = {}
    if model.pp > 1:
        pipeline = dict(
            pipeline_parallel_schedule=model.pipeline_parallel_schedule,
            pipeline_parallel_layers_per_stage=model.pipeline_parallel_layers_per_stage,
            pipeline_parallel_first_stage_less_layers=model.pipeline_parallel_first_stage_less_layers,
            pipeline_parallel_last_stage_less_layers=model.pipeline_parallel_last_stage_less_layers,
            pipeline_parallel_max_outstanding_sends=model.pipeline_parallel_max_outstanding_sends,
            pp_max_unsharded_active_stages=model.pp_max_unsharded_active_stages,
        )
        requested.update(pipeline)
        requested["pp_num_unshard_lookahead_factor"] = _lookahead(model.pp_num_unshard_lookahead_factor, model.pp)
    resolved = {
        "compute_dtype": model.torchtitan_dtype(),
        "master_dtype": model.torchtitan_param_dtype(),
        "reduce_dtype": model.torchtitan_reduce_dtype(),
        "sequence_parallel_degree": model.tp if model.enable_sequence_parallel else 1,
    }
    if train.uses_grain:
        # Planning width is internal. Only the bound loader can report it.
        window = getattr(getattr(trainer_config, "dataloader", None), "window", None)
        if type(window) is int and 1 <= window <= 1024:
            resolved["grain_planner_window"] = window
    if train.optimizer.name == "DistMuon" and not _draft_only(train):
        # The communicator cap is a policy limit. Kernel occupancy is measured separately.
        requested["max_nccl_ctas_for_comms"] = train.optimizer.max_nccl_ctas_for_comms
        resolved["max_nccl_ctas_for_comms"] = resolve_dist_muon_ctas(train, model)

    training = getattr(trainer_config, "training", None)
    disabled = getattr(training, "disable_accelerator_graphs", None)
    per_group = getattr(training, "accelerator_graph_per_microbatch_group", None)
    lazy = getattr(training, "preprocess_microbatch_groups_lazily", None)
    pending = isinstance(training, Execution) and training.pending
    if not pending and all(type(flag) is bool for flag in (disabled, per_group, lazy)):
        source = "trainer_config"
        resolved.update(
            accelerator_graph="off" if disabled else "per_group" if per_group else "all_groups",
            disable_accelerator_graphs=disabled,
            accelerator_graph_per_microbatch_group=per_group,
            preprocess_microbatch_groups_lazily=lazy,
        )
        precision = getattr(trainer_config, "precision", None)
        fields = (("compute_dtype", "param_dtype"), ("master_dtype", "dtype"), ("reduce_dtype", "reduce_dtype"))
        for key, field in fields:
            value = getattr(precision, field, None)
            if type(value) is str and value in ("bfloat16", "float16", "float32"):
                resolved[key] = value
            elif rl is not None:
                raise ValueError(f"RL trainer precision requires a valid {field}")
        parallel = getattr(trainer_config, "parallelism", None)
        for key in (
            "fsdp_defer_gradient_reduction",
            "fsdp_unshard_in_current_stream",
            "cpu_offload",
            "enable_sequence_parallel",
            "num_pp_microbatches",
            *pipeline,
        ):
            # The CPU-only receipt validator projects these fields directly from the model.
            field = "fsdp_enable_cpu_offloading" if key == "cpu_offload" and parallel is not model else key
            value = getattr(parallel, field, None)
            if type(value) in (bool, int) or (type(value) is str and value == requested[key]):
                resolved[key] = value
        scope = getattr(parallel, "fsdp_symm_mem_scope", None)
        if type(scope) is str and scope in ("all", "dense"):
            resolved["fsdp_symm_mem_scope"] = scope
        if model.pp > 1:
            lookahead = _lookahead(getattr(parallel, "pp_num_unshard_lookahead_factor", None), model.pp)
            if lookahead is not None and lookahead != "auto":
                resolved["pp_num_unshard_lookahead_factor"] = lookahead
        if "enable_sequence_parallel" in resolved:
            resolved["sequence_parallel_degree"] = model.tp if resolved["enable_sequence_parallel"] else 1
    else:
        # An unbound Grain layout can have provisional eager flags. As with
        # RL worker startup, leave the mode absent until it is known.
        source = "recipe"
        decision = training if pending else resolve_execution(train, model, rl=rl)
        resolved["preprocess_microbatch_groups_lazily"] = decision.preprocess_microbatch_groups_lazily
        if not decision.pending and (train.accelerator_graph != "auto" or decision.mode == "off"):
            resolved["accelerator_graph"] = decision.mode
    return {"requested": requested, "resolved": resolved, "execution_source": source}


def _same_setting(value, expected):
    """Require exact JSON types, including bool versus int and entries in PP lists."""
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return (
            all(type(key) is str for key in value)
            and value.keys() == expected.keys()
            and all(_same_setting(value[key], item) for key, item in expected.items())
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(_same_setting(v, e) for v, e in zip(value, expected, strict=True))
    return value == expected


def bind_model_execution(state, record):
    """Preserve a prior execution receipt and reject any conflict before publication."""
    if "model_execution" in state and not _same_setting(state["model_execution"], record):
        raise ValueError("Conflicting model_execution in run state")
    if record is not None:
        state.setdefault("model_execution", record)


def record_model_execution(state, model, spec, *, engine=None):
    """Check the complete engine spec before a local or rank-agreed archive receipt."""
    from titaninfra.config import ModelConfig
    from titaninfra.config._model_manifest import model_execution

    if not isinstance(model, ModelConfig):
        return
    if (record := model_execution(model)) is None:
        return bind_model_execution(state, None)
    if "moe_aux_loss_coeff" in record:
        from titaninfra.data.loss import WeightedCELoss
        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        loss = getattr(engine, "loss_fn", None)
        plugin = getattr(engine, "_moe_aux_plugin", None)
        if (
            not isinstance(loss, WeightedCELoss)
            or not isinstance(plugin, MoEAuxLossPlugin)
            or not plugin.has_moe
            or loss._aux_source is not plugin
            or plugin._aux_scope != "sequence"
            or plugin._coeff != record["moe_aux_loss_coeff"]
        ):
            raise ValueError("Engine loss disagrees with model.moe_aux_loss_coeff")
        return bind_model_execution(state, record)
    # The engine config covers all stages, even when model_parts is a PP subset.
    layers = getattr(spec, "layers", None)
    if not layers:
        raise ValueError(f"Missing engine layers for {model.name!r}")
    if "attn_backend" in record:
        from torchtitan.models.common.attention import VarlenInnerAttention

        if any(type(layer.attention.inner_attention) is not VarlenInnerAttention.Config for layer in layers):
            raise ValueError("Qwen2.5 engine layers disagree with model.attn_backend='varlen'")
    else:
        for layer in layers:
            moe = layer.moe
            for branch in (moe.router, moe.routed_experts.token_dispatcher):
                if type(branch.top_k) is not int or branch.top_k != model.moe_top_k:
                    raise ValueError("Gemma4 router or dispatcher disagrees with model.moe_top_k")
    bind_model_execution(state, record)


def validate_trainer_performance(config, receipt):
    """Rebuild a matching RL startup record locally. Never forward arbitrary worker fields."""
    from titaninfra.config._execution import resolve_execution
    from titaninfra.config._model_manifest import model_execution

    model, train = config.model, config.train
    # Auto can fall back to eager after the worker sees the transformed model
    # and device. The driver neither probes the device nor predicts capture.
    for supported in (None, False) if train.accelerator_graph == "auto" else (None,):
        decision = resolve_execution(train, model, rl=config, graphs_supported=supported)
        reference = SimpleNamespace(training=decision, parallelism=model)
        expected = performance_hparams(model, train, trainer_config=reference)
        if expected is not None and (record := model_execution(model)) is not None:
            expected["model_execution"] = record
        if expected is not None and _same_setting(receipt, expected):
            return expected
    raise ValueError("invalid trainer performance receipt for the resolved recipe")


def selected_hparams(
    model,
    train,
    *,
    rl=None,
    resolved_global_batch_size=None,
    main_steps=None,
    scheduler=None,
    requested_steps=None,
    trainer_config=None,
    draft_optimizer=None,
):
    """Allowlist effective settings and omit raw data, paths, prompts and SDK credentials."""
    values = {"model": getattr(model, "name", None), "save_weights": train.logging.save_weights}
    values["performance"] = performance_hparams(model, train, rl=rl, trainer_config=trainer_config)
    for key in ("dp_shard", "dp_replicate", "tp", "pp", "cp", "ep"):
        values[key] = getattr(model, key, None)
    # Keep established SDK series names independent of the recipe structure.
    offline = _draft_only(train)
    optimizer = draft_optimizer if offline else train.optimizer
    prefix = "draft_" if offline else ""
    if offline:
        # Before binding, a saved draft can still select a different optimizer.
        values["draft_only"] = True
    if optimizer is not None:
        values[f"{prefix}optimizer_name"] = optimizer.name
        values[f"{prefix}lr"] = optimizer.lr
        values[f"{prefix}weight_decay"] = optimizer.weight_decay
    if not offline:
        schedule = train.scheduler
        values.update(
            lr_decay_type=schedule.name,
            decay_ratio=schedule.decay_ratio,
            min_lr_ratio=schedule.min_lr_ratio,
            warmup_steps=schedule.warmup_steps,
            warmup_ratio=schedule.warmup_ratio,
        )
    for key in (
        "global_batch_size",
        "local_batch_size",
        "seq_len",
        "steps",
        "seed",
        "log_interval",
        "ckpt_interval",
    ):
        values[key] = getattr(train, key, None)
    if main_steps is not None:
        values["steps"] = main_steps
    if requested_steps is not None and requested_steps != values["steps"]:
        values["requested_steps"] = requested_steps
    if rl is None and (calibration := getattr(getattr(train, "moe_bias_schedule", None), "calibration_steps", 0)):
        values["calibration_steps"] = calibration
        values["resolved_steps"] = values["steps"] + calibration
    if not offline:
        _schedule_hparams(values, train, scheduler)
    if values["global_batch_size"] == -1:
        values["resolved_global_batch_size"] = resolved_global_batch_size
    if not offline and (overrides := optimizer.layer_lr_overrides) is not None:
        # Expressions may carry arbitrary text in regex comments. Keep rule order
        # and multipliers in the SDKs, and retain expressions only in the local recipe.
        values["layer_lr_overrides"] = {str(index): rate for index, rate in enumerate(overrides.values())}
    if any(getattr(train.logging, key, None) is not None for key in ("metrics", "diagnostics", "checkpoint")):
        from titaninfra.config.schedule import resolve_schedule

        # Export only the scalar, probe and checkpoint policy. The full
        # schedule can contain a user-supplied profiler directory.
        values["schedule"] = resolve_schedule(train, rl=rl is not None).model_dump(
            mode="json", include={"metrics", "diagnostics", "checkpoint"}
        )
    if optimizer is not None and optimizer.name in ("MuonAdamW", "DistMuon"):
        values[f"{prefix}muon_lr"] = optimizer.muon_lr
        values[f"{prefix}muon_scale_factor"] = optimizer.muon_scale_factor
        values[f"{prefix}muon_weight_decay"] = optimizer.muon_weight_decay
    if rl is not None:
        values["algorithm"] = getattr(rl.algorithm, "name", None)
        for key in ("temperature", "top_p", "top_k", "max_prompt_tokens", "max_response_tokens"):
            values[key] = getattr(rl.rollout, key)
        values["rollout_seed"] = rl.rollout.seed
        values["group_size"] = rl.algorithm.group_size
        values["num_prompts_per_step"] = rl.algorithm.num_prompts_per_step
    return {key: value for key, value in values.items() if value is not None}


class TrackioProjection:
    """Queue explicit axes with each immutable scalar batch, including fractional host timestamps."""

    def __init__(self, output, hparams, queue_config=None, *, rl=False):
        from titaninfra.config import MetricQueueConfig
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

    def bind_trainer_performance(self, receipt, *, preflight=None):
        self._queue.bind_trainer_performance(receipt, preflight=preflight)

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
        self.output = output
        self.wandb = None
        if wandb is not None:
            from titaninfra.config import MetricQueueConfig
            from titaninfra.rl.diagnostics.metric_queue import QueuedLogger

            self.wandb = QueuedLogger(_WandbDispatch(wandb), MetricQueueConfig())
        try:
            self.trackio = TrackioProjection(output, hparams) if trackio else None
        except BaseException as primary:
            if self.wandb is not None:
                try:
                    self.wandb.close()
                except BaseException as cleanup:
                    primary.add_note(f"Closing W&B after Trackio setup failed: {cleanup!r}")
            raise

    def log(self, metrics, step):
        identity = self.output.identity
        metrics = ordinary_metric_names(metrics)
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
        if self.wandb is None and self.trackio is None:
            return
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
