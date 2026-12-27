"""Builders for TorchTitan training configuration and runtime components.

Helpers map TitanInfra configs to model, parallelism, optimizer, LR scheduler,
checkpoint, metric, and data-loader settings while preserving explicit
precision and algorithm semantics."""

import logging
import os
import re
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from titaninfra.config import TrainConfig

logger = logging.getLogger(__name__)


def _resolve_training_execution(model, train, model_spec, *, rl=None):
    """Resolve both training engines against the actual model and accelerator."""
    from torchtitan.distributed.accelerator_graph import accelerator_graphs_supported

    from titaninfra.config._execution import resolve_execution

    if model.fsdp_unshard_in_current_stream:
        owner = getattr(model_spec, "_owner", None)
        encoders = getattr(model_spec, "multimodal_encoder_fqns", getattr(owner, "multimodal_encoder_fqns", ()))
        if encoders or getattr(model_spec, "mtp_layers", ()):
            raise ValueError(
                "model.fsdp_unshard_in_current_stream=True excludes multimodal encoders and MTP. "
                "Keep the default separate stream for this model."
            )
    execution = resolve_execution(
        train, model, rl=rl, model_spec=model_spec, graphs_supported=accelerator_graphs_supported()
    )
    logger.info("Accelerator graph mode=%s reason=%s", execution.mode, execution.reason)
    return execution


def validate_initial_checkpoint(ckpt_setup) -> None:
    """Validate the supplied configuration."""
    if not ckpt_setup.initial_load_path:
        return

    if not os.path.exists(ckpt_setup.initial_load_path):
        raise FileNotFoundError(
            f"initial_load_path 不存在: {ckpt_setup.initial_load_path}\n"
            f"请检查 initial_load_path 或 hf_ckpt_path 配置是否正确。"
        )
    logger.info(f"initial_load_path 路径验证通过: {ckpt_setup.initial_load_path}")

    if not ckpt_setup.initial_load_in_hf:
        logger.info("initial_load_in_hf=False，按 DCP checkpoint 加载初始权重")
        return

    _validate_hf_checkpoint_files(ckpt_setup.initial_load_path)


def _validate_hf_checkpoint_files(hf_path: str) -> None:
    """Validate the supplied configuration."""
    has_config = os.path.exists(os.path.join(hf_path, "config.json"))
    has_index = os.path.exists(os.path.join(hf_path, "model.safetensors.index.json"))
    has_model = os.path.exists(os.path.join(hf_path, "model.safetensors"))
    has_shards = (
        os.path.isdir(hf_path) and any(
            f.startswith("model-") and f.endswith(".safetensors")
            for f in os.listdir(hf_path)
        )
    )

    is_valid = has_config and (has_model or has_index or has_shards)

    if has_shards:
        logger.info(
            f"HF checkpoint 文件检查（分片模型）：\n"
            f"  - config.json: {'OK' if has_config else 'MISSING'}\n"
            f"  - model.safetensors.index.json: {'OK' if has_index else 'MISSING'}\n"
            f"  - 分片权重文件: OK"
        )
    else:
        logger.info(
            f"HF checkpoint 文件检查（单一文件）：\n"
            f"  - config.json: {'OK' if has_config else 'MISSING'}\n"
            f"  - model.safetensors: {'OK' if has_model else 'MISSING'}"
        )

    if not is_valid:
        raise FileNotFoundError(
            f"无效的 HuggingFace checkpoint 目录: {hf_path}\n"
            f"缺少必要的模型文件（需要 config.json + model.safetensors 或分片文件）"
        )


def build_and_inject_data_metrics(
    trainer,
    train_config: "TrainConfig",
    streams: list | None = None,
    model_config=None,
) -> None:
    """Build and inject configured metrics plugins into the trainer."""
    from titaninfra.config.schedule import resolve_schedule

    logging_config = train_config.logging
    optimizer = train_config.optimizer
    policy = resolve_schedule(train_config)
    probes = policy.diagnostics
    scalars = policy.metrics.enabled
    plugins: list = []
    if scalars:
        from titaninfra.utils.metrics_plugin import DataMetricsPlugin

        stream_proportions: dict[str, float] = {}
        if streams:
            for stream in streams:
                if getattr(stream, "proportion", None) and stream.proportion > 0:
                    stream_proportions[stream.resolve_stream_id()] = stream.proportion
            if len(streams) == 1 and not stream_proportions:
                stream_proportions[streams[0].resolve_stream_id()] = 1.0
        plugins.append(
            DataMetricsPlugin(
                tokens_per_step=max(0, int(train_config.global_batch_size)) * train_config.seq_len,
                stream_proportions=stream_proportions,
                enable_wandb_chart=policy.wandb
                and not logging_config.scheduled
                and logging_config.archive_project is None,
            )
        )

    # Standalone loss/plugin probes do not own a Trainer update lifecycle.
    dispatch = (
        policy.has_metrics
        and (logging_config.metrics is not None or logging_config.diagnostics is not None)
        and hasattr(trainer, "train_step")
    )
    moe_plugin = sv_plugin = None
    moe = probes.moe_health
    if moe.enabled and model_config is not None:
        from titaninfra.monitoring.moe_health import MoEHealthPlugin

        moe_plugin = MoEHealthPlugin(
            model_parts=trainer.engine.model_parts,
            has_ac=model_config.ac_mode != "none",
            ep_reduce_interval=moe.ep_reduce_interval,
            mode=moe.mode if dispatch else None,
            loop_drift=moe.loop_drift,
            parallel_dims=getattr(trainer.engine, "parallelism_context", None),
        )
        if moe_plugin.has_moe and not dispatch:
            plugins.append(moe_plugin)

    # A registered extension must not turn on a new loss in an existing recipe.
    balance_spec = None
    if getattr(model_config, "moe_aux_loss_coeff", None) is not None:
        from titaninfra.models.moe_balance import resolve_balance

        family, _ = model_config.parse_name()
        balance_spec = resolve_balance(family, model_config)
    if balance_spec is not None and balance_spec.aux_coeff is not None and balance_spec.aux_coeff > 0:
        from titaninfra.data.loss import WeightedCELoss
        from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

        if getattr(trainer.engine, "_moe_aux_plugin", None) is not None:
            raise RuntimeError("MoE auxiliary loss is already attached")
        aux_plugin = MoEAuxLossPlugin(
            model_parts=trainer.engine.model_parts,
            coeff=balance_spec.aux_coeff,
            parallel_dims=getattr(trainer.engine, "parallelism_context", None),
            aux_scope=balance_spec.aux_scope,
            collect_metrics=scalars,
        )
        if not aux_plugin.has_moe:
            raise ValueError("model.moe_aux_loss_coeff requires a supported MoE router")
        # Attach once on the outer loss, after any chunk-local head backwards.
        loss = trainer.engine.loss_fn
        if not isinstance(loss, WeightedCELoss):
            trainer.engine.loss_fn = loss = WeightedCELoss(loss)
        loss.set_aux_loss_source(aux_plugin)
        trainer.engine._moe_aux_plugin = aux_plugin
        if scalars:
            plugins.append(aux_plugin)

    sv = probes.sv_entropy
    if sv.enabled:
        from titaninfra.monitoring.sv_entropy import SVEntropyPlugin

        sv_plugin = SVEntropyPlugin(
            model_parts=trainer.engine.model_parts,
            interval=sv.interval,
            max_layers=sv.max_layers,
            offset=sv.offset,
            asynchronous=sv.asynchronous,
            max_pending=sv.max_pending,
            max_snapshot_bytes=sv.max_snapshot_bytes,
            on_busy=sv.on_busy,
            min_ndim_size=4096 if optimizer.name == "AdamW" else optimizer.muon_min_ndim_size,
        )
        if not dispatch and (sv_plugin._params or sv_plugin._router_params):
            plugins.append(sv_plugin)

    qk_plugin = None
    if (
        scalars
        and optimizer.name == "MuonAdamW"
        and optimizer.muon_qk_clip_tau is not None
        and hasattr(trainer.engine, "optim")
    ):
        from titaninfra.utils.metrics_plugin import QKClipMetricsPlugin

        qk_plugin = QKClipMetricsPlugin(trainer.engine.optim.optimizers)
        plugins.append(qk_plugin)

    if plugins:
        from titaninfra.utils.metrics_plugin import inject_metrics_plugins

        inject_metrics_plugins(trainer, plugins)
    if dispatch:
        from titaninfra.monitoring.update_dispatch import install_dispatch

        install_dispatch(trainer, train_config, moe=moe_plugin, sv=sv_plugin, schedule=policy)

    if qk_plugin is not None:
        # Dispatch can replace the native first-step and interval policy.
        qk_plugin.bind(getattr(trainer, "metrics_processor", None))

    if not policy.checkpoint.save_last:
        # Both Grain and ordinary engines forward last_step to the manager.
        # Preserve first/periodic saves and suppress only the final override.
        save = trainer.engine.save_checkpoint

        def save_without_final_override(*, last_step=False):
            return save(last_step=False)

        trainer.engine.save_checkpoint = save_without_final_override


@runtime_checkable
class _KinetoRanges(Protocol):
    def set_kineto_ranges(self, enabled: bool) -> None: ...


def setup_training_hooks(trainer, train_config: "TrainConfig", model_config=None) -> None:
    """Setup training hooks."""
    from titaninfra.config.schedule import resolve_schedule

    if train_config.neftune_noise_alpha is not None:
        from titaninfra.utils.neftune import setup_neftune_hook
        for model_part in trainer.engine.model_parts:
            if hasattr(model_part, "tok_embeddings"):
                setup_neftune_hook(
                    model_part,
                    alpha=train_config.neftune_noise_alpha,
                    seq_len=train_config.seq_len,
                )

    if model_config is not None:
        _setup_moe_bias_schedule(trainer, train_config, model_config)
        for part in trainer.engine.model_parts:
            if isinstance(part, _KinetoRanges):
                part.set_kineto_ranges(resolve_schedule(train_config).profiling.kineto)

    optimizer = train_config.optimizer
    if optimizer.name == "MuonAdamW" and optimizer.muon_qk_clip_tau is not None:
        from titaninfra.optimizers.qk_clip import register_qk_clip_hook

        register_qk_clip_hook(
            trainer.engine.optim.optimizers,
            trainer.engine.model_parts,
            tau=optimizer.muon_qk_clip_tau,
            head_dim=128,
            parallelism_context=getattr(trainer.engine, "parallelism_context", None),
            collect_metrics=resolve_schedule(train_config).metrics.enabled,
        )


def _setup_moe_bias_schedule(trainer, train_config, model_config) -> None:
    """Resolve the same family defaults used when constructing the MoE layers."""
    from titaninfra.models.moe_balance import resolve_balance, resolve_gamma_at

    sched = train_config.moe_bias_schedule
    if sched is None:
        return
    if model_config.freeze_expert_bias:
        # The launch preflight has already excluded bias-specific settings.
        # Learning-rate calibration runs independently of this hook.
        return
    base_gamma = resolve_balance(model_config.family, model_config).bias_gamma
    if base_gamma is None:
        logger.info("%s has no expert bias. Only the LR calibration applies.", model_config.family)
        return

    layers = [
        module for part in trainer.engine.model_parts for module in part.modules()
        if getattr(module, "load_balance_coeff", None) is not None
    ]
    if not layers:
        logger.warning("No local MoE layers for moe_bias_schedule")
        return

    def apply_gamma(step):
        gamma = resolve_gamma_at(
            step, base_gamma,
            calibration_steps=sched.calibration_steps,
            calibration_multiplier=sched.calibration_multiplier,
            freeze_after=sched.freeze_after,
        )
        for layer in layers:
            layer.load_balance_coeff = gamma

    trainer.engine._apply_bias_schedule = apply_gamma


def apply_calibration_schedule(trainer, train_config) -> None:
    """Apply the requested transformation."""
    cfg = train_config.moe_bias_schedule
    if not cfg or not cfg.calibration_steps:
        return

    cal_steps = cfg.calibration_steps

    trainer.config.training.steps += cal_steps

    for scheduler in trainer.engine.optim.lr_schedulers.schedulers:
        original_lambdas = list(scheduler.lr_lambdas)
        new_lambdas = []
        for fn in original_lambdas:
            def make_wrapped(orig_fn, offset):
                def wrapped(step):
                    if step < offset:
                        return 0.0
                    return orig_fn(step - offset)
                return wrapped

            new_lambdas.append(make_wrapped(fn, cal_steps))
        scheduler.lr_lambdas = new_lambdas

    for scheduler in trainer.engine.optim.lr_schedulers.schedulers:
        for i, (group, lambda_fn) in enumerate(
            zip(scheduler.optimizer.param_groups, scheduler.lr_lambdas, strict=False)
        ):
            rate = scheduler.base_lrs[i] * lambda_fn(scheduler.last_epoch)
            if hasattr(group["lr"], "fill_"):
                group["lr"].fill_(rate)
            else:
                group["lr"] = rate
            if hasattr(scheduler, "host_lrs"):
                scheduler.host_lrs[i] = float(rate)
        scheduler._last_lr = [g["lr"] for g in scheduler.optimizer.param_groups]

    logger.info(
        f"MoE calibration LR schedule: 前 {cal_steps} 步 lr=0（平坦校准），"
        f"之后正常 warmup→decay，total_steps 延伸到 {trainer.config.training.steps}"
    )






def _loss_vocab_size(model_spec) -> int:
    return getattr(getattr(model_spec, "lm_head", None), "out_features", model_spec.vocab_size)


def _build_loss_config(train_config, chunked_loss_cls, cross_entropy_cls, *, global_vocab_size=None):
    """Build and return the configured objects."""
    if train_config.chunked_loss:
        return chunked_loss_cls.Config(
            num_chunks=train_config.loss_num_chunks,
            loss_fn=cross_entropy_cls.Config(global_vocab_size=global_vocab_size),
        )
    return cross_entropy_cls.Config(global_vocab_size=global_vocab_size)


def _adamw_shared_kwargs(train_config: "TrainConfig") -> dict:
    """Keep moment precision and placement identical across all AdamW groups."""
    optimizer = train_config.optimizer
    if optimizer.state_dtype == "bf16":
        fused, moment_dtype = True, "bfloat16"
    else:
        fused = optimizer.implementation in ("fused", "fused_opt_states_bf16")
        moment_dtype = "parameter"
    foreach = optimizer.implementation == "foreach" and not fused
    kwargs = {
        "betas": (optimizer.beta1, optimizer.beta2),
        "eps": optimizer.eps,
        "weight_decay": optimizer.weight_decay,
        "fused": fused,
        "foreach": foreach,
        "moment_dtype": moment_dtype,
    }
    if optimizer.name == "AdamW" and optimizer.adamw_moment_cpu_offload_fraction:
        kwargs["moment_cpu_offload_fraction"] = optimizer.adamw_moment_cpu_offload_fraction
    return kwargs


def _adamw_search_pattern(pattern: str) -> str:
    """TorchTitan searches each name and reserves the exact string `.*` for the base group."""
    return "(?:.*)" if pattern == ".*" else pattern


def _layer_lr_adamw_groups(train_config: "TrainConfig", adamw_shared):
    """Build legacy AdamW override entries, leaving Muon multipliers to its container."""
    optimizer = train_config.optimizer
    if optimizer.name == "MuonAdamW" or (optimizer.name == "DistMuon" and optimizer.dist_muon_compile_ns is not None):
        return []
    from torchtitan.components.optim import AdamW

    return [
        AdamW.Config(pattern=_adamw_search_pattern(pattern), lr=optimizer.lr * multiplier, **adamw_shared)
        for pattern, multiplier in (optimizer.layer_lr_overrides or {}).items()
    ]


def _build_optimizer_config(
    train_config: "TrainConfig",
    param_groups: list,
    model_config=None,
    model_spec=None,
    *,
    streams=None,
    stage=None,
):
    """Build optimizer config: MixedOptimizersContainer for MuonAdamW, else OptimizersContainer.

    ``param_groups`` is a list of ``AdamW.Config`` entries for specific
    patterns (``layer_lr_overrides``/``freeze_params``, built by
    ``build_torchtitan_trainer_config`` using the same ``_adamw_shared_kwargs``
    so every entry -- specific or catch-all -- shares one consistent
    betas/eps/weight_decay/fused/foreach/moment_dtype recipe). This function
    appends the catch-all entry (always last -- upstream's
    ``OptimizersContainer._build_param_group`` claims parameters in pattern
    order, first-match-wins, so specific overrides must be listed before the
    ``.*`` catch-all; the caller already builds ``param_groups`` in that
    order and this function only appends to the end).
    """
    from torchtitan.components.optim import AdamW

    from titaninfra.optimizers.resume import OptimizersContainer

    optimizer = train_config.optimizer
    if optimizer.name == "AdamW" and optimizer.adamw_moment_cpu_offload_fraction:
        if stage == "rl" or getattr(model_config, "cpu_offload", False):
            raise ValueError(
                "train.optimizer.adamw_moment_cpu_offload_fraction requires Grain training without FSDP CPU offload"
            )

    _catch_all = AdamW.Config(
        pattern=r".*",
        lr=optimizer.lr,
        **_adamw_shared_kwargs(train_config),
    )
    _optimizers = list(param_groups) + [_catch_all] if param_groups else [_catch_all]
    dist_muon = None
    if (
        optimizer.name == "DistMuon"
        and optimizer.dist_muon_compile_ns is not None
        and getattr(model_config, "name", None) == "kimi_k2_7/Kimi-VL-A3B"
    ):
        from titaninfra.config._dist_muon import resolve_dist_muon_ctas, validate_kimi_vl_dist_muon
        from titaninfra.optimizers.kimi_vl_dist_muon_container import KimiVLDistMuonContainer

        if (
            stage != "rl" or streams or param_groups or tuple(train_config.freeze_params or ()) != ("vision_encoder",)
        ):
            raise ValueError("Kimi-VL DistMuon requires text-only GRPO with frozen vision")
        # RL preflight resolves automatic DP sharding from the trainer allocation.
        # The optimizer checks the resolved rank mesh again before allocating state.
        shard = 2 if model_config.dp_shard == -1 else model_config.dp_shard
        validate_kimi_vl_dist_muon(train_config, model_config, shard)
        return KimiVLDistMuonContainer.Config(
            adamw=_catch_all,
            layer_lr_overrides=optimizer.layer_lr_overrides,
            muon_lr=optimizer.muon_lr,
            muon_weight_decay=optimizer.muon_weight_decay,
            muon_momentum=optimizer.muon_momentum,
            muon_nesterov=optimizer.muon_nesterov,
            muon_ns_steps=optimizer.muon_ns_steps,
            max_nccl_ctas_for_comms=resolve_dist_muon_ctas(train_config, model_config),
        )
    if optimizer.name == "DistMuon" and optimizer.dist_muon_compile_ns is not None:
        rl_policy = stage == "rl" and train_config.receives_rollouts and not streams
        grain_sft = (
            stage != "rl" and train_config.uses_grain and streams and len(streams) == 1
            and streams[0].data_type == "messages" and streams[0].resolution_policy is None
        )
        if (
            not (rl_policy or grain_sft)
            or getattr(model_config, "name", None) != "inkling2_loop/Mini"
            or tuple(train_config.freeze_params or ()) != ("vision_encoder",)
            or param_groups
        ):
            raise ValueError("Mini DistMuon requires text-only Grain SFT or rollout GRPO with frozen vision")
        from titaninfra.config._dist_muon import resolve_dist_muon_ctas
        from titaninfra.models.inkling2_loop.sharding import validate_dist_muon_mesh
        from titaninfra.optimizers.inkling2_dist_muon_container import Inkling2DistMuonContainer

        dist_muon = Inkling2DistMuonContainer.Config(
            ep=validate_dist_muon_mesh(model_config, train_config),
            max_nccl_ctas_for_comms=resolve_dist_muon_ctas(train_config, model_config),
            adamw=_catch_all,
            layer_lr_overrides=optimizer.layer_lr_overrides,
            muon_lr=optimizer.muon_lr,
            muon_weight_decay=optimizer.muon_weight_decay,
            muon_momentum=optimizer.muon_momentum,
            muon_nesterov=optimizer.muon_nesterov,
            muon_ns_steps=optimizer.muon_ns_steps,
            muon_ns_dtype=optimizer.muon_ns_dtype,
            muon_compile_ns=optimizer.dist_muon_compile_ns,
            muon_ns_backend=optimizer.dist_muon_ns_backend or "titaninfra",
            muon_ns_inductor_deterministic=optimizer.muon_ns_inductor_deterministic,
            muon_adjust_lr_fn="match_rms_adamw",
        )
        if rl_policy:
            # The RL engine freezes vision in _initialize_model before
            # constructing the optimizer. Grain does that in VisionConfig.
            return dist_muon

    if getattr(train_config, "vision_training", None) is not None and stage != "rl":
        from titaninfra.engine.vision_optimizer import vision_optimizer_config

        return vision_optimizer_config(train_config, model_config, model_spec, streams, _optimizers)

    if getattr(train_config, "uses_grain", False) and train_config.freeze_params:
        from dataclasses import dataclass

        import torch

        is_mini = getattr(model_config, "name", None) == "inkling2_loop/Mini"
        model_owner = getattr(model_spec, "_owner", None)
        declared_layout = getattr(model_owner, "vision_parameter_layout", None)
        if is_mini:
            from titaninfra.config import ResolutionPolicy
            from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

            resolve_data_parallel(model_config)
            vision_resolution_profiles = (None, ResolutionPolicy(min_pixels=1, max_pixels=4096**2))
            scope_roots = tuple(declared_layout.roots) if declared_layout is not None else ()
        else:
            vision_resolution_profiles = (None,)
            scope_roots = ("vision_encoder",)
        common_freeze = (
            tuple(train_config.freeze_params or ()) == scope_roots
            and (optimizer.name == "AdamW" or dist_muon is not None)
            and not train_config.val_streams
            and streams
            and model_config is not None
        )
        encoder_fqns = tuple(getattr(model_owner, "multimodal_encoder_fqns", ()))
        mini_profile = (
            is_mini
            and common_freeze
            and scope_roots == ("vision_encoder",)
            and encoder_fqns == scope_roots
            and all(
                s.data_type == "messages" and s.resolution_policy in vision_resolution_profiles for s in streams
            )
        )
        legacy_text_profile = (
            not is_mini
            and common_freeze
            and encoder_fqns == ("vision_encoder",)
            and not param_groups
            and all(s.data_type == "text" and s.resolution_policy is None for s in streams)
            and (model_config.pp, model_config.tp, model_config.cp, model_config.ep) == (1, 1, 1, 1)
        )
        if not (mini_profile or legacy_text_profile):
            raise ValueError("unsupported Grain vision freeze layout")

        if is_mini and any(re.search(config.pattern, "vision_encoder.weight") for config in param_groups):
            raise ValueError("Inkling-2-Mini layer LR groups may not select frozen vision_encoder parameters")

        @dataclass(kw_only=True, slots=True)
        class VisionConfig(OptimizersContainer.Config):
            full_matrix_optimizer: OptimizersContainer.Config | None = None

            def build(self, *, model_parts, **kwargs):
                if len(model_parts) != 1:
                    raise ValueError("expected one model part")
                model = model_parts[0]
                if tuple(getattr(model, "multimodal_encoder_fqns", ())) != encoder_fqns:
                    raise ValueError("model multimodal encoder boundary disagrees with the model spec")
                encoders = [getattr(model, name, None) for name in encoder_fqns]
                if any(not isinstance(module, torch.nn.Module) for module in encoders):
                    raise ValueError("model is missing a declared multimodal encoder module")
                vision = {parameter for module in encoders for parameter in module.parameters()}
                params = list(model.named_parameters(remove_duplicate=False))
                router_names = {
                    name
                    for name, _ in params
                    if re.fullmatch(r"layers\.\d+\.feed_forward\.router\.gate\.weight", name)
                }
                frozen_names = {name for name, parameter in params if not parameter.requires_grad}
                frozen_routers = frozen_names & router_names
                encoder_prefixes = tuple(f"{name}." for name in encoder_fqns)
                if (
                    not vision
                    or len(vision) >= len(params)
                    or (is_mini and len(router_names) != 24)
                    or len(set(model.parameters())) != len(params)
                    or any((p in vision) != n.startswith(encoder_prefixes) or p.grad is not None for n, p in params)
                    or any(not p.requires_grad for n, p in params if n.startswith(encoder_prefixes))
                    or frozen_names - (router_names if is_mini else set())
                    or (is_mini and frozen_routers and frozen_routers != router_names)
                ):
                    raise ValueError("invalid multimodal encoder parameters, aliases, or router freeze ownership")
                for module in encoders:
                    module.requires_grad_(False)
                try:
                    if self.full_matrix_optimizer is not None:
                        return self.full_matrix_optimizer.build(model_parts=model_parts, **kwargs)
                    return OptimizersContainer(config=self, model_parts=model_parts, **kwargs)
                except Exception:
                    for module in encoders:
                        module.requires_grad_(True)
                    raise

        return VisionConfig(optimizers=_optimizers, full_matrix_optimizer=dist_muon)

    if optimizer.name == "DistMuon":
        return _build_dist_muon_config(
            train_config,
            _optimizers,
            model_config,
            model_spec,
        )

    if optimizer.name == "MuonAdamW":
        from titaninfra.config._dist_muon import validate_muon_layout
        from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

        overrides = optimizer.layer_lr_overrides
        if overrides:
            validate_muon_layout(train_config, model_config)
            if param_groups:
                raise ValueError("MuonAdamW layer_lr_overrides cannot combine with specific optimizer groups")

        return MixedOptimizersContainer.Config(
            optimizers=_optimizers,
            **({"layer_lr_overrides": dict(overrides)} if overrides else {}),
            muon_lr=optimizer.muon_lr,
            muon_momentum=optimizer.muon_momentum,
            muon_nesterov=optimizer.muon_nesterov,
            muon_ns_steps=optimizer.muon_ns_steps,
            muon_ns_inductor_deterministic=optimizer.muon_ns_inductor_deterministic,
            muon_weight_decay=optimizer.muon_weight_decay,
            muon_min_ndim_size=optimizer.muon_min_ndim_size,
            muon_ns_dtype=optimizer.muon_ns_dtype,
            muon_scale_factor=optimizer.muon_scale_factor,
            muon_include_router=optimizer.muon_include_router,
            muon_gather_mode=optimizer.muon_gather_mode,
        )

    return OptimizersContainer.Config(
        optimizers=_optimizers,
    )


def _build_dist_muon_config(train_config: "TrainConfig", optimizers, model_config, model_spec):
    """Build DistMuon with architecture-specific compute layouts."""
    from torchtitan.components.optim import AdamW

    from titaninfra.config._dist_muon import resolve_dist_muon_ctas, validate_muon_layout
    from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout
    from titaninfra.optimizers.dist_muon_comms import DistMuonCommsConfig
    from titaninfra.optimizers.resume import OptimizersContainer

    optimizer = train_config.optimizer
    if optimizer.name != "DistMuon":
        raise ValueError("Kimi K3 DistMuon requires train.optimizer.name='DistMuon'")
    validate_muon_layout(train_config, model_config)
    muon_pattern, compute_sharding_by_fqn, bucket_configs = build_kimi_k3_dist_muon_layout(
        model_spec,
        model_config.to_torchtitan_parallelism_config(),
    )
    adamw_catchall = next(
        (o for o in optimizers if isinstance(o, AdamW.Config) and o.pattern == r".*"),
        None,
    )
    other = [o for o in optimizers if o is not adamw_catchall]
    # DistMuon claims these FQNs before AdamW. Reject a partially shadowed
    # rule as well as one entirely shadowed by DistMuon.
    for opt in other:
        pattern = re.compile(opt.pattern)
        overlap = next((name for name in compute_sharding_by_fqn if pattern.search(name)), None)
        if overlap is not None:
            raise ValueError(
                f"Optimizer pattern {opt.pattern!r} overlaps DistMuon parameter {overlap!r}; "
                "DistMuon layer or freeze overrides require an explicit native group plan"
            )

    dist_muon = DistMuonCommsConfig(
        pattern=muon_pattern,
        compute_sharding_by_fqn=compute_sharding_by_fqn,
        bucket_configs=bucket_configs,
        lr=optimizer.muon_lr,
        weight_decay=optimizer.muon_weight_decay,
        momentum=optimizer.muon_momentum,
        nesterov=optimizer.muon_nesterov,
        ns_steps=optimizer.muon_ns_steps,
        adjust_lr_fn="match_rms_adamw",
        ns_device="accelerator",
        max_nccl_ctas_for_comms=resolve_dist_muon_ctas(train_config, model_config),
    )

    entries = [dist_muon] + other
    if adamw_catchall is not None:
        entries.append(adamw_catchall)
    return OptimizersContainer.Config(optimizers=entries)


def build_torchtitan_trainer_config(
    *,
    model_spec,
    hf_assets_path: str,
    dump_folder: str,
    dataloader_cfg,
    validator_cfg,
    train_config: "TrainConfig",
    model_config,
    ckpt_setup,
    ckpt_dir: str,  # ckpt_subdir from caller, named ckpt_dir for TorchTitan compat
    build_quantization_config_fn,
    run_paths=None,
):
    """Build and return the configured objects."""
    from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
    from torchtitan.components.optim import AdamW
    from torchtitan.components.optim.optim import Optim
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.config import OverrideConfig
    from torchtitan.config.configs import CommConfig, DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.trainer import Trainer as TorchTitanTrainer

    from titaninfra.checkpointing import TitanInfraCheckpointManager
    from titaninfra.config.train import compile_freeze_patterns, resolve_lr_schedule
    from titaninfra.optimizers.resume import LRSchedulersContainer
    from titaninfra.profiling import build_profiler_config
    from titaninfra.utils.wandb import build_metrics_config

    execution = _resolve_training_execution(model_config, train_config, model_spec)
    master_dtype = model_config.torchtitan_param_dtype()
    compute_dtype = model_config.torchtitan_dtype()

    optimizer = train_config.optimizer
    schedule_settings = resolve_lr_schedule(
        train_config, main_steps=None if getattr(train_config, "uses_grain", False) else train_config.steps
    )
    _adamw_shared = _adamw_shared_kwargs(train_config)
    override_groups = _layer_lr_adamw_groups(train_config, _adamw_shared)
    freeze_groups: list[AdamW.Config] = []
    grain_freeze = getattr(train_config, "uses_grain", False) and train_config.freeze_params
    for regex in compile_freeze_patterns([] if grain_freeze else train_config.freeze_params or []):
        freeze_groups.append(
            AdamW.Config(
                pattern=_adamw_search_pattern(regex.pattern),
                lr=0.0,
                **_adamw_shared,
            )
        )
    # Freeze takes precedence for the Inkling path. Preserve the group
    # ordering of existing recipes in other families for checkpoint loading.
    param_groups = (
        freeze_groups + override_groups if model_config.family == "inkling2_loop" else override_groups + freeze_groups
    )
    if param_groups or optimizer.layer_lr_overrides:
        frozen = [p for p in (train_config.freeze_params or [])]
        scaled = list((optimizer.layer_lr_overrides or {}).keys())
        logger.info(f"参数组配置：lr_scale={scaled or '无'}, freeze={frozen or '无'}")

    tokenizer_cfg = HuggingFaceTokenizer.Config()
    if model_config.family == "inkling2_loop":
        from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer

        tokenizer_cfg = Inkling2Tokenizer.Config()
    elif model_config.family in {"kimi_vl", "kimi_k2_7"}:
        from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer

        tokenizer_cfg = AutoFallbackTokenizer.Config()

    allow_block_offload = getattr(train_config, "uses_grain", False) and not getattr(
        train_config, "use_torchtitan_npu", False
    )
    return TorchTitanTrainer.Config(
        model=model_spec,
        override=OverrideConfig(imports=list(train_config.torchtitan_overrides)),
        hf_assets_path=hf_assets_path,
        dump_folder=dump_folder,
        dataloader=dataloader_cfg,
        validator=validator_cfg,
        tokenizer=tokenizer_cfg,
        #                          （model_config.to_torchtitan_parallelism_config()
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=train_config.local_batch_size * train_config.seq_len,
            num_tokens_per_train_step=(
                train_config.global_batch_size * train_config.seq_len
                if train_config.global_batch_size > 0 and not getattr(train_config, "uses_grain", False)
                else -1
            ),
            steps=train_config.steps,
            disable_accelerator_graphs=execution.disable_accelerator_graphs,
            accelerator_graph_per_microbatch_group=execution.accelerator_graph_per_microbatch_group,
            preprocess_microbatch_groups_lazily=execution.preprocess_microbatch_groups_lazily,
        ),
        precision=PrecisionConfig(
            dtype=master_dtype,
            param_dtype=compute_dtype,
            reduce_dtype=model_config.torchtitan_reduce_dtype(),
        ),
        parallelism=model_config.to_torchtitan_parallelism_config(),
        loss=_build_loss_config(
            train_config,
            ChunkedLossWrapper,
            CrossEntropyLoss,
            global_vocab_size=_loss_vocab_size(model_spec),
        ),
        # （optim.optimizer / optim.lr_scheduler / optim.max_norm / optim.ema /
        optim=Optim.Config(
            optimizer=_build_optimizer_config(
                train_config,
                param_groups,
                model_config,
                model_spec=model_spec,
                streams=getattr(dataloader_cfg, "streams", None) if validator_cfg is None else None,
            ),
            lr_scheduler=LRSchedulersContainer.Config(**schedule_settings),
            max_norm=train_config.max_grad_norm,
        ),
        checkpointer=TitanInfraCheckpointManager.Config(
            folder=ckpt_dir,
            load_only=not train_config.logging.save_weights,
            interval=train_config.ckpt_interval,
            keep_latest_k=train_config.keep_latest_k,
            initial_load_path=ckpt_setup.initial_load_path,
            initial_load_in_hf=ckpt_setup.initial_load_in_hf,
            initial_load_model_only=(
                ckpt_setup.initial_load_in_hf
                if train_config.initial_load_model_only is None
                else train_config.initial_load_model_only
            ),
            load_step=-1,
            exclude_from_loading=train_config.exclude_from_loading,
            async_mode=train_config.async_checkpoint,
            last_save_model_only=train_config.last_save_model_only,
            last_save_in_hf=train_config.last_save_in_hf,
            export_dtype=train_config.export_dtype,
            enable_first_step_checkpoint=train_config.enable_first_step_checkpoint,
            model_param_checkpoint_type_map=_build_lora_checkpoint_type_map(model_config),
        ),
        debug=DebugConfig(
            seed=train_config.seed, deterministic=train_config.deterministic_training,
            distinct_seed_mesh_axes=model_config.torchtitan_seed_axes(),
        ),
        activation_remat=model_config.to_torchtitan_activation_checkpoint_config(
            allow_block_input_offload=allow_block_offload
        ),
        metrics=build_metrics_config(
            train_config, run_paths=run_paths, model_config=model_config, defer_wandb=run_paths is not None
        ),
        profiler=build_profiler_config(train_config, run_paths=run_paths),
        comm=CommConfig(
            init_timeout_seconds=train_config.comm_init_timeout_seconds,
            train_timeout_seconds=train_config.comm_train_timeout_seconds,
        ),
    )


def _build_lora_checkpoint_type_map(model_config):
    """Build model_param_checkpoint_type_map for LoRA, else None.

    When LoRA is enabled, maps each parameter FQN to BASE/CHECKPOINT/NEW
    so that step checkpoints contain adapters and explicitly trainable modules
    while excluding frozen base weights.
    """
    if model_config.lora_rank is None:
        return None
    from torchtitan.config.function import CallableFunction
    from torchtitan.config.transform.lora import LoRATransform

    transform = LoRATransform(
        rank=model_config.lora_rank,
        alpha=model_config.lora_alpha,
        target_modules=model_config.lora_target_modules,
        trainable_modules=model_config.lora_trainable_modules,
        expert_adapter_layout=model_config.lora_expert_adapter_layout,
    )
    return CallableFunction.Config(fn=transform.param_checkpoint_type)
