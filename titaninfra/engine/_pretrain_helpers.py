"""Builders for TorchTitan training configuration and runtime components.

Helpers map TitanInfra configs to model, parallelism, optimizer, LR scheduler,
checkpoint, metric, and data-loader settings while preserving explicit
precision and algorithm semantics."""

import logging
import os
import warnings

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
    """Adamw shared kwargs."""
    if train_config.optimizer_state_dtype == "bf16":
        fused, moment_dtype = True, "bfloat16"
    else:
        fused = train_config.optimizer_implementation in ("fused", "fused_opt_states_bf16")
        moment_dtype = "parameter"
    foreach = train_config.optimizer_implementation == "foreach" and not fused
    return {
        "betas": (train_config.beta1, train_config.beta2),
        "eps": train_config.eps,
        "weight_decay": train_config.weight_decay,
        "fused": fused,
        "foreach": foreach,
        "moment_dtype": moment_dtype,
    }


def _build_optimizer_config(
    train_config,
    param_groups: list,
    model_config=None,
    model_spec=None,
    *,
    streams=None,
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

    _catch_all = AdamW.Config(
        pattern=r".*",
        lr=train_config.lr,
        **_adamw_shared_kwargs(train_config),
    )
    _optimizers = list(param_groups) + [_catch_all] if param_groups else [_catch_all]

    if getattr(train_config, "data_backend", None) == "grain" and train_config.freeze_params:
        from dataclasses import dataclass

        import torch

        if not (
            train_config.freeze_params == ["vision_encoder"]
            and train_config.optimizer_name == "AdamW"
            and not param_groups
            and not train_config.val_streams
            and streams
            and all(s.data_type == "text" and s.resolution_policy is None for s in streams)
            and model_config is not None
            and (model_config.pp, model_config.tp, model_config.cp, model_config.ep) == (1, 1, 1, 1)
            and getattr(getattr(model_spec, "_owner", None), "multimodal_encoder_fqns", ()) == ("vision_encoder",)
        ):
            raise ValueError("unsupported Grain vision freeze layout")

        @dataclass(kw_only=True, slots=True)
        class VisionConfig(OptimizersContainer.Config):
            def build(self, *, model_parts, **kwargs):
                if len(model_parts) != 1:
                    raise ValueError("expected one model part")
                model = model_parts[0]
                if getattr(model, "multimodal_encoder_fqns", ()) != ("vision_encoder",):
                    raise ValueError("expected a declared vision_encoder")
                vision = (
                    set(model.vision_encoder.parameters())
                    if isinstance(getattr(model, "vision_encoder", None), torch.nn.Module)
                    else set()
                )
                params = list(model.named_parameters(remove_duplicate=False))
                if (
                    not vision
                    or len(vision) >= len(params)
                    or len(set(model.parameters())) != len(params)
                    or any(
                        (p in vision) != n.startswith("vision_encoder.") or p.grad is not None or not p.requires_grad
                        for n, p in params
                    )
                ):
                    raise ValueError("invalid vision_encoder parameters or aliases")
                model.vision_encoder.requires_grad_(False)
                try:
                    return OptimizersContainer(config=self, model_parts=model_parts, **kwargs)
                except Exception:
                    model.vision_encoder.requires_grad_(True)
                    raise

        return VisionConfig(optimizers=_optimizers)

    if train_config.optimizer_name == "DistMuon":
        return _build_dist_muon_config(
            train_config,
            _optimizers,
            model_config,
            model_spec,
        )

    if train_config.optimizer_name == "MuonAdamW":
        from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

        return MixedOptimizersContainer.Config(
            optimizers=_optimizers,
            muon_lr=train_config.muon_lr,
            muon_momentum=train_config.muon_momentum,
            muon_nesterov=train_config.muon_nesterov,
            muon_ns_steps=train_config.muon_ns_steps,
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
    from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout

    muon_pattern, compute_sharding_by_fqn, bucket_configs = (
        build_kimi_k3_dist_muon_layout(
            model_spec,
            model_config.to_torchtitan_parallelism_config(),
        )
    )
    adamw_catchall = next(
        (o for o in optimizers if isinstance(o, AdamW.Config) and o.pattern == r".*"),
        None,
    )
    other = [o for o in optimizers if o is not adamw_catchall]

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
        max_nccl_ctas_for_comms=8,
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
    param_groups: list[AdamW.Config] = []
    for pattern, multiplier in (train_config.layer_lr_overrides or {}).items():
        param_groups.append(AdamW.Config(
            pattern=f".*{pattern}.*", lr=train_config.lr * multiplier, **_adamw_shared,
        ))
    grain_freeze = getattr(train_config, "data_backend", None) == "grain" and train_config.freeze_params
    for pattern in ([] if grain_freeze else train_config.freeze_params or []):
        param_groups.append(AdamW.Config(
            pattern=f".*{pattern}.*", lr=0.0, **_adamw_shared,
        ))
    if param_groups:
        frozen = [p for p in (train_config.freeze_params or [])]
        scaled = list((train_config.layer_lr_overrides or {}).keys())
        logger.info(
            f"参数组配置：lr_scale={scaled or '无'}, freeze={frozen or '无'}"
        )

    tokenizer_cfg = HuggingFaceTokenizer.Config()
    if model_config.family == "inkling2_loop":
        from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer

        tokenizer_cfg = Inkling2Tokenizer.Config()
    elif model_config.family in {"kimi_vl", "kimi_k2_7"}:
        from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer

        tokenizer_cfg = AutoFallbackTokenizer.Config()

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
            train_config, ChunkedLossWrapper, CrossEntropyLoss,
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
                warmup_steps=(0 if getattr(train_config, "data_backend", None) == "grain"
                              else resolve_warmup_steps(train_config, train_config.steps)),
                decay_type="cosine" if train_config.lr_decay_type == "constant" else train_config.lr_decay_type,
                min_lr_factor=1.0 if train_config.lr_decay_type == "constant" else train_config.min_lr_ratio,
                decay_ratio=train_config.decay_ratio,
            ),
            max_norm=train_config.max_grad_norm,
        ),

        checkpointer=TitanInfraCheckpointManager.Config(
            folder=ckpt_dir,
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

        debug=DebugConfig(seed=train_config.seed),

        activation_remat=model_config.to_torchtitan_activation_checkpoint_config(),

        metrics=build_metrics_config(train_config, run_paths=run_paths),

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
