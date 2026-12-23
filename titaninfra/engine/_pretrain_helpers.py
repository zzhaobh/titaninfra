"""Builders for TorchTitan training configuration and runtime components.

Helpers map TitanInfra configs to model, parallelism, optimizer, LR scheduler,
checkpoint, metric, and data-loader settings while preserving explicit
precision and algorithm semantics."""

import logging
import os
import re

logger = logging.getLogger(__name__)


def _should_disable_accelerator_graphs(model_spec, ep_degree: int) -> bool:
    """Whether the model cannot be captured safely by accelerator graphs."""
    encoder_fqns = getattr(model_spec, "multimodal_encoder_fqns", None)
    if encoder_fqns is None:
        encoder_fqns = getattr(model_spec._owner, "multimodal_encoder_fqns", ())
    return ep_degree > 1 or bool(encoder_fqns)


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
    train_config,
    streams: list | None = None,
    model_config=None,
) -> None:
    """Build and inject configured metrics plugins into the trainer."""
    from titaninfra.utils.metrics_plugin import DataMetricsPlugin, inject_metrics_plugins

    stream_proportions: dict[str, float] = {}
    if streams:
        for s in streams:
            if getattr(s, "proportion", None) and s.proportion > 0:
                stream_proportions[s.resolve_stream_id()] = s.proportion
        if len(streams) == 1 and not stream_proportions:
            stream_proportions[streams[0].resolve_stream_id()] = 1.0
    tokens_per_step = max(0, int(train_config.global_batch_size)) * train_config.seq_len
    logging_config = getattr(train_config, "logging", None)
    plugins: list = [
        DataMetricsPlugin(
            tokens_per_step=tokens_per_step,
            stream_proportions=stream_proportions,
            enable_wandb_chart=(
                getattr(train_config, "enable_wandb", False)
                and not getattr(logging_config, "scheduled", False)
                and getattr(logging_config, "archive_project", None) is None
            ),
        )
    ]

    policy = None
    if any(getattr(logging_config, key, None) is not None for key in ("metrics", "diagnostics")):
        from titaninfra.monitoring.schedule import resolve_schedule

        policy = resolve_schedule(train_config)
    moe_plugin = sv_plugin = None
    enable_moe = policy.diagnostics.moe_health.enabled if policy else getattr(
        train_config, "enable_moe_health_monitor", False
    )
    if enable_moe and model_config is not None:
        from titaninfra.monitoring.moe_health import MoEHealthPlugin

        moe_plugin = MoEHealthPlugin(
            model_parts=trainer.engine.model_parts,
            has_ac=model_config.ac_mode != "none",
            ep_reduce_interval=(
                policy.diagnostics.moe_health.ep_reduce_interval
                if policy else train_config.moe_health_ep_reduce_interval
            ),
            **({"mode": policy.diagnostics.moe_health.mode} if policy else {}),
            parallel_dims=getattr(trainer.engine, "parallelism_context", None),
        )
        if moe_plugin.has_moe and policy is None:
            plugins.append(moe_plugin)

    if model_config is not None and hasattr(trainer.engine, "loss_fn"):
        from titaninfra.models.moe_balance import resolve_balance

        family, _ = model_config.parse_name()
        balance_spec = resolve_balance(family, model_config)
        if balance_spec is not None and balance_spec.aux_coeff is not None:
            from titaninfra.monitoring.moe_aux_loss import MoEAuxLossPlugin

            aux_plugin = MoEAuxLossPlugin(
                model_parts=trainer.engine.model_parts,
                coeff=balance_spec.aux_coeff,
                has_ac=model_config.ac_mode != "none",
                parallel_dims=getattr(trainer.engine, "parallelism_context", None),
                aux_scope=balance_spec.aux_scope,
            )
            if aux_plugin.has_moe and hasattr(trainer.engine.loss_fn, "set_aux_loss_source"):
                trainer.engine.loss_fn.set_aux_loss_source(aux_plugin)
                trainer.engine._moe_aux_plugin = aux_plugin
                plugins.append(aux_plugin)

    sv = policy.diagnostics.sv_entropy if policy else None
    enable_sv = sv.enabled if sv is not None else getattr(train_config, "enable_sv_entropy_monitor", False)
    if enable_sv:
        from titaninfra.monitoring.sv_entropy import SVEntropyPlugin

        sv_plugin = SVEntropyPlugin(
            model_parts=trainer.engine.model_parts,
            interval=sv.interval if sv else train_config.sv_entropy_interval,
            max_layers=sv.max_layers if sv else train_config.sv_entropy_max_layers,
            **(dict(offset=sv.offset, asynchronous=sv.asynchronous, max_pending=sv.max_pending,
                    max_snapshot_bytes=sv.max_snapshot_bytes, on_busy=sv.on_busy) if sv else {}),
            min_ndim_size=train_config.muon_min_ndim_size,
        )
        if policy is None and (sv_plugin._params or sv_plugin._router_params):
            plugins.append(sv_plugin)

    if getattr(train_config, "muon_qk_clip_tau", None) is not None and hasattr(trainer.engine, "optim"):
        from titaninfra.utils.metrics_plugin import QKClipMetricsPlugin

        plugins.append(QKClipMetricsPlugin(trainer.engine.optim.optimizers))

    inject_metrics_plugins(trainer, plugins)
    if policy is not None:
        from titaninfra.monitoring.update_dispatch import install_dispatch

        install_dispatch(trainer, train_config, moe=moe_plugin, sv=sv_plugin)

    checkpoint = getattr(logging_config, "checkpoint", None)
    if checkpoint is not None and not checkpoint.save_last:
        # Both Grain and ordinary engines forward last_step to the manager.
        # Preserve first/periodic saves and suppress only the final override.
        save = trainer.engine.save_checkpoint

        def save_without_final_override(*, last_step=False):
            return save(last_step=False)

        trainer.engine.save_checkpoint = save_without_final_override


def setup_training_hooks(trainer, train_config, model_config=None) -> None:
    """Setup training hooks."""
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

        from titaninfra.kernels.wiring import wire_custom_kernels
        wire_custom_kernels(trainer.engine.model_parts, model_config)

    if (
        train_config.muon_qk_clip_tau is not None
        and train_config.optimizer_name == "MuonAdamW"
    ):
        from titaninfra.optimizers.qk_clip import register_qk_clip_hook

        register_qk_clip_hook(
            trainer.engine.optim.optimizers,
            trainer.engine.model_parts,
            tau=train_config.muon_qk_clip_tau,
            head_dim=128,
        )


def _setup_moe_bias_schedule(trainer, train_config, model_config) -> None:
    """Resolve the same family defaults used when constructing the MoE layers."""
    from titaninfra.models.moe_balance import resolve_balance, resolve_gamma_at

    sched = train_config.moe_bias_schedule
    if sched is None:
        return
    if model_config.freeze_expert_bias:
        logger.warning("freeze_expert_bias overrides moe_bias_schedule")
        return
    base_gamma = resolve_balance(model_config.family, model_config).bias_gamma
    if base_gamma is None:
        logger.warning("Ignoring moe_bias_schedule: %s has no expert bias", model_config.family)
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


def _adamw_shared_kwargs(train_config) -> dict:
    """Keep moment precision and placement identical across all AdamW groups."""
    if train_config.optimizer_state_dtype == "bf16":
        fused, moment_dtype = True, "bfloat16"
    else:
        fused = train_config.optimizer_implementation in ("fused", "fused_opt_states_bf16")
        moment_dtype = "parameter"
    foreach = train_config.optimizer_implementation == "foreach" and not fused
    kwargs = {
        "betas": (train_config.beta1, train_config.beta2),
        "eps": train_config.eps,
        "weight_decay": train_config.weight_decay,
        "fused": fused,
        "foreach": foreach,
        "moment_dtype": moment_dtype,
    }
    if fraction := getattr(train_config, "adamw_moment_cpu_offload_fraction", 0.0):
        kwargs["moment_cpu_offload_fraction"] = fraction
    return kwargs


def _layer_lr_adamw_groups(train_config, adamw_shared):
    """Build legacy AdamW override entries, leaving Muon multipliers to its container."""
    if train_config.optimizer_name == "MuonAdamW" or getattr(train_config, "dist_muon_compile_ns", None) is not None:
        return []
    from torchtitan.components.optim import AdamW

    return [
        AdamW.Config(pattern=f".*{pattern}.*", lr=train_config.lr * multiplier, **adamw_shared)
        for pattern, multiplier in (train_config.layer_lr_overrides or {}).items()
    ]


def _build_optimizer_config(
    train_config,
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
    from torchtitan.components.optim import AdamW, OptimizersContainer

    if getattr(train_config, "adamw_moment_cpu_offload_fraction", 0.0):
        if stage == "rl" or getattr(model_config, "cpu_offload", False):
            raise ValueError("adamw_moment_cpu_offload_fraction requires Grain training without FSDP CPU offload")

    _catch_all = AdamW.Config(
        pattern=r".*",
        lr=train_config.lr,
        **_adamw_shared_kwargs(train_config),
    )
    _optimizers = list(param_groups) + [_catch_all] if param_groups else [_catch_all]
    dist_muon = None
    if getattr(train_config, "dist_muon_compile_ns", None) is not None:
        if (
            stage == "rl" or train_config.data_backend != "grain"
            or train_config.optimizer_name != "DistMuon"
            or getattr(model_config, "name", None) != "inkling2_loop/Mini"
            or tuple(train_config.freeze_params or ()) != ("vision_encoder",)
            or param_groups or not streams or len(streams) != 1
            or streams[0].data_type != "messages" or streams[0].resolution_policy is not None
        ):
            raise ValueError("Mini DistMuon requires text-only Grain SFT with frozen vision")
        from titaninfra.models.inkling2_loop.sharding import validate_dist_muon_mesh
        from titaninfra.optimizers.inkling2_dist_muon_container import Inkling2DistMuonContainer

        dist_muon = Inkling2DistMuonContainer.Config(
            ep=validate_dist_muon_mesh(model_config, train_config),
            adamw=_catch_all,
            layer_lr_overrides=train_config.layer_lr_overrides,
            muon_lr=train_config.muon_lr,
            muon_weight_decay=train_config.muon_weight_decay,
            muon_momentum=train_config.muon_momentum,
            muon_nesterov=train_config.muon_nesterov,
            muon_ns_steps=train_config.muon_ns_steps,
            muon_ns_dtype=train_config.muon_ns_dtype,
            muon_compile_ns=train_config.dist_muon_compile_ns,
            muon_ns_backend=getattr(train_config, "dist_muon_ns_backend", None) or "titaninfra",
            muon_ns_inductor_deterministic=train_config.muon_ns_inductor_deterministic,
            muon_adjust_lr_fn="match_rms_adamw",
        )

    if getattr(train_config, "vision_training", None) is not None and stage != "rl":
        from titaninfra.engine.vision_optimizer import vision_optimizer_config

        return vision_optimizer_config(train_config, model_config, model_spec, streams, _optimizers)

    if getattr(train_config, "data_backend", None) == "grain" and train_config.freeze_params:
        from dataclasses import dataclass

        import torch

        is_mini = getattr(model_config, "name", None) == "inkling2_loop/Mini"
        model_owner = getattr(model_spec, "_owner", None)
        declared_layout = getattr(model_owner, "vision_parameter_layout", None)
        if is_mini:
            from titaninfra.config.data import ResolutionPolicy
            from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

            resolve_data_parallel(model_config)
            vision_resolution_profiles = (None, ResolutionPolicy(min_pixels=1, max_pixels=4096**2))
            scope_roots = tuple(declared_layout.roots) if declared_layout is not None else ()
        else:
            vision_resolution_profiles = (None,)
            scope_roots = ("vision_encoder",)
        common_freeze = (
            tuple(train_config.freeze_params or ()) == scope_roots
            and (train_config.optimizer_name == "AdamW" or dist_muon is not None)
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

    if train_config.optimizer_name == "DistMuon":
        return _build_dist_muon_config(
            train_config,
            _optimizers,
            model_config,
            model_spec,
        )

    if train_config.optimizer_name == "MuonAdamW":
        from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

        overrides = getattr(train_config, "layer_lr_overrides", None)
        if overrides:
            if getattr(model_config, "name", None) != "inkling2_loop/Mini":
                raise ValueError("MuonAdamW layer_lr_overrides currently require Inkling-2-Mini")
            if param_groups:
                raise ValueError("MuonAdamW layer_lr_overrides cannot combine with specific optimizer groups")

        return MixedOptimizersContainer.Config(
            optimizers=_optimizers,
            **({"layer_lr_overrides": dict(overrides)} if overrides else {}),
            muon_lr=train_config.muon_lr,
            muon_momentum=train_config.muon_momentum,
            muon_nesterov=train_config.muon_nesterov,
            muon_ns_steps=train_config.muon_ns_steps,
            muon_ns_inductor_deterministic=getattr(train_config, "muon_ns_inductor_deterministic", None),
            muon_weight_decay=train_config.muon_weight_decay,
            muon_min_ndim_size=train_config.muon_min_ndim_size,
            muon_ns_dtype=train_config.muon_ns_dtype,
            muon_scale_factor=train_config.muon_scale_factor,
            muon_include_router=train_config.muon_include_router,
            muon_gather_mode=train_config.muon_gather_mode,
        )

    return OptimizersContainer.Config(
        optimizers=_optimizers,
    )


def _build_dist_muon_config(train_config, optimizers, model_config, model_spec):
    """Build DistMuon with architecture-specific compute layouts."""
    from torchtitan.components.optim import AdamW, DistMuon, OptimizersContainer

    if model_config.family != "kimi_k3":
        raise ValueError(
            "DistMuon currently supports kimi_k3 only; other model families "
            "need an explicit per-projection compute layout."
        )
    if model_config.tp != 1:
        raise ValueError(
            "kimi_k3 DistMuon requires tensor_parallel_degree=1 because TP "
            "produces unsupported _StridedShard parameter layouts."
        )
    from torchtitan.distributed.process_group_options import NCCLProcessGroupOptions

    from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout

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

    dist_muon = DistMuon.Config(
        pattern=muon_pattern,
        compute_sharding_by_fqn=compute_sharding_by_fqn,
        bucket_configs=bucket_configs,
        lr=train_config.muon_lr,
        weight_decay=train_config.muon_weight_decay,
        momentum=train_config.muon_momentum,
        nesterov=train_config.muon_nesterov,
        ns_steps=train_config.muon_ns_steps,
        adjust_lr_fn="match_rms_adamw",
        ns_device="accelerator",
        redistribution_process_group_options=NCCLProcessGroupOptions(
            max_ctas=8, split_share=False
        ),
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
    train_config,
    model_config,
    ckpt_setup,
    ckpt_dir: str,  # ckpt_subdir from caller, named ckpt_dir for TorchTitan compat
    build_quantization_config_fn,
    run_paths=None,
):
    """Build and return the configured objects."""
    from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
    from torchtitan.components.optim import AdamW
    from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
    from torchtitan.components.optim.optim import Optim
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.config import OverrideConfig
    from torchtitan.config.configs import CommConfig, DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.trainer import Trainer as TorchTitanTrainer

    from titaninfra.checkpointing import TitanInfraCheckpointManager
    from titaninfra.config.train import resolve_warmup_steps
    from titaninfra.profiling import build_profiler_config
    from titaninfra.utils.wandb import build_metrics_config

    tt_dtype = model_config.torchtitan_dtype()
    #
    master_dtype = model_config.torchtitan_param_dtype()
    compute_dtype = tt_dtype

    _adamw_shared = _adamw_shared_kwargs(train_config)
    override_groups = _layer_lr_adamw_groups(train_config, _adamw_shared)
    freeze_groups: list[AdamW.Config] = []
    grain_freeze = getattr(train_config, "data_backend", None) == "grain" and train_config.freeze_params
    for pattern in [] if grain_freeze else train_config.freeze_params or []:
        freeze_groups.append(
            AdamW.Config(
                pattern=f".*{pattern}.*",
                lr=0.0,
                **_adamw_shared,
            )
        )
    # Freeze takes precedence for the Inkling path. Preserve the group
    # ordering of existing recipes in other families for checkpoint loading.
    param_groups = (
        freeze_groups + override_groups if model_config.family == "inkling2_loop" else override_groups + freeze_groups
    )
    if param_groups or train_config.layer_lr_overrides:
        frozen = [p for p in (train_config.freeze_params or [])]
        scaled = list((train_config.layer_lr_overrides or {}).keys())
        logger.info(f"参数组配置：lr_scale={scaled or '无'}, freeze={frozen or '无'}")

    tokenizer_cfg = HuggingFaceTokenizer.Config()
    if model_config.family == "inkling2_loop":
        from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer

        tokenizer_cfg = Inkling2Tokenizer.Config()
    elif model_config.family in {"kimi_vl", "kimi_k2_7"}:
        from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer

        tokenizer_cfg = AutoFallbackTokenizer.Config()

    allow_block_offload = getattr(train_config, "data_backend", None) == "grain" and not getattr(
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
                if train_config.global_batch_size > 0 and getattr(train_config, "data_backend", None) != "grain"
                else -1
            ),
            steps=train_config.steps,
            disable_accelerator_graphs=getattr(train_config, "data_backend", None) == "grain"
            or _should_disable_accelerator_graphs(
                model_spec,
                model_config.ep,
            ),
        ),
        precision=PrecisionConfig(
            dtype=master_dtype,
            param_dtype=compute_dtype,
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
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=(
                    0
                    if getattr(train_config, "data_backend", None) == "grain"
                    else resolve_warmup_steps(train_config, train_config.steps)
                ),
                decay_type="cosine" if train_config.lr_decay_type == "constant" else train_config.lr_decay_type,
                min_lr_factor=1.0 if train_config.lr_decay_type == "constant" else train_config.min_lr_ratio,
                decay_ratio=train_config.decay_ratio,
            ),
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
        debug=DebugConfig(seed=train_config.seed, deterministic=train_config.deterministic_training),
        activation_remat=model_config.to_torchtitan_activation_checkpoint_config(
            allow_block_input_offload=allow_block_offload
        ),
        metrics=build_metrics_config(train_config, run_paths=run_paths, model_config=model_config),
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
