"""Unified TorchTitan training entry point for Pretrain, SFT, and CPT.

run_train resolves model configuration, data loaders, optimizer/scheduler,
checkpoint setup, metrics, and optional hooks, then executes the training loop.
Text streams select Pretrain, messages select SFT, and mixed streams select CPT."""

import dataclasses
import importlib
import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from titaninfra.config.schedule import resolve_schedule, validate_model_schedule
from titaninfra.engine._pretrain_helpers import (
    apply_calibration_schedule,
    build_and_inject_data_metrics,
    build_torchtitan_trainer_config,
    setup_training_hooks,
    validate_initial_checkpoint,
)
from titaninfra.utils.distributed import worker_world_size
from titaninfra.utils.resume import CheckpointSetup, log_random_initialization, resolve_checkpoint_config
from titaninfra.utils.wandb import setup_wandb_env

if TYPE_CHECKING:
    from titaninfra.config import TrainConfig
    from titaninfra.trainer import TrainResult

logger = logging.getLogger(__name__)

# FlexInnerAttention's Triton flash template stages Q/K/V tiles of width head_dim in
# per-SM shared memory. At head_dim > 256 (bf16) none of inductor's default
# autotune block sizes fit SRAM, so every candidate kernel is pruned ->
# NoValidChoicesError at compile time. For such layers we constrain autotune to
# small blocks that DO fit, while keeping max_autotune on so inductor still picks
# the best within that space. Layers at/below the threshold keep default autotune.
# Gemma4 26B-A4B triggers this: full_attention layers use head_dim=512.
_LARGE_HEAD_DIM_THRESHOLD = 256
_LARGE_HEAD_DIM_KERNEL_OPTIONS = {"BLOCK_M": 32, "BLOCK_N": 32}


def _log_worker_stats(trainer) -> None:
    """Print the data pipeline efficiency snapshot once, at rank 0.

    The snapshot carries the per-pool CPU domains and worker counts, the
    in-flight peaks, the per-task timings and the budget consumption, so a run
    can be checked for core oversubscription or an unbalanced pipeline.
    """
    loader = getattr(trainer, "dataloader", None)
    stats = getattr(loader, "worker_stats", None)
    if not callable(stats):
        return
    snapshot = stats()
    if not snapshot:
        return
    import os

    if os.environ.get("RANK", "0") != "0":
        return
    try:
        logger.info("DATA_PIPELINE_STATS=%s", json.dumps(snapshot, sort_keys=True))
    except TypeError:
        logger.info("DATA_PIPELINE_STATS=%s", snapshot)


def _infer_stage(streams) -> str:
    """Infer pretrain, sft, or cpt from the stream data types."""
    data_types = {stream.data_type for stream in streams}
    if data_types == {"text", "messages"}:
        return "cpt"
    if "messages" in data_types:
        return "sft"
    return "pretrain"


def check_grain_runtime():
    from importlib import metadata

    for name, expected in (("grain", "0.2.19"), ("torchtitan", "0.5.0+titaninfra.grain019")):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "missing"
        if installed != expected:
            raise RuntimeError(
                f"Expected {name}=={expected}, found {installed}. Install .[train] with the engine wheel "
                "from scripts/build_grain_engine.sh (see README)."
            )
        spec = importlib.util.find_spec(name)
        origin = spec.origin if spec else None
        path = metadata.distribution(name).locate_file(f"{name}/__init__.py")
        if not origin or Path(origin).resolve() != Path(path).resolve():
            raise RuntimeError(f"Missing or shadowed {name}: found {origin}, expected {path}. Check PYTHONPATH.")


def _wire_grain_loss(trainer, train_weighted: bool, eval_weighted: bool | None) -> None:
    """Keep TorchTitan's bound head on the outer chunked loss."""
    from torchtitan.components.loss import ChunkedLossWrapper

    from titaninfra.data.loss import WeightedCELoss

    loss = trainer.engine.loss_fn
    if isinstance(loss, ChunkedLossWrapper):
        if (train_weighted or eval_weighted) and not isinstance(loss.loss_fn, WeightedCELoss):
            loss.loss_fn = WeightedCELoss(loss.loss_fn)
    elif train_weighted and not isinstance(loss, WeightedCELoss):
        trainer.engine.loss_fn = loss = WeightedCELoss(loss)
    if eval_weighted is not None:
        if eval_weighted and not isinstance(loss, (WeightedCELoss, ChunkedLossWrapper)):
            loss = WeightedCELoss(loss)
        trainer.validator.loss_fn = loss


def run_train(
    model_config, train_config, streams: list, hf_ckpt_path: str | None = None,
    task_name: str | None = None, _batch_validator=None, *, _binding=None,
) -> "TrainResult":
    return _launch(model_config, train_config, streams, hf_ckpt_path, task_name, _batch_validator,
                   _binding=_binding)


def _launch(model_config, train_config: "TrainConfig", streams, hf_ckpt_path=None, task_name=None,
            _batch_validator=None, *, mini_mode=None, _binding=None):
    if sys.version_info < (3, 12):  # noqa: UP036 - source checkouts can bypass pip
        raise RuntimeError("TitanInfra requires Python >=3.12")
    from titaninfra.config._dist_muon import resolve_dist_muon_ctas, validate_muon_layout
    from titaninfra.config._execution import resolve_execution
    from titaninfra.config._kernels import validate_kernel_selection
    from titaninfra.config._moe_balance import validate_bias_schedule
    from titaninfra.config._pipeline import validate_pipeline_batch
    from titaninfra.config._regions import validate_activation_offload_device, validate_region_training
    from titaninfra.planning.admission import bind_report

    if train_config.receives_rollouts:
        raise ValueError("Ordinary training cannot consume an RL rollout configuration")
    validate_muon_layout(train_config, model_config)
    world = worker_world_size()
    if _binding is None:
        _binding = bind_report(model=model_config, train=train_config, world_size=world)
    _admitted, plan_sha256 = _binding or (None, None)
    resolve_dist_muon_ctas(train_config, model_config)
    optimizer = train_config.optimizer
    if optimizer.name == "MuonAdamW" and optimizer.muon_qk_clip_tau is not None:
        train_config.validate_qk_clip(model_config)
    validate_bias_schedule(model_config, train_config)
    resolve_execution(train_config, model_config)
    validate_pipeline_batch(model_config, train_config, world_size=world)
    validate_region_training(model_config, train_config)
    validate_kernel_selection(model_config, train_config)
    validate_activation_offload_device(model_config)
    if optimizer.name == "AdamW" and optimizer.adamw_moment_cpu_offload_fraction:
        import torch

        if model_config.cpu_offload or torch.version.hip is not None or not torch.cuda.is_available():
            raise ValueError(
                "Positive train.optimizer.adamw_moment_cpu_offload_fraction requires CUDA and model.cpu_offload=False. "
                "Set train.optimizer.adamw_moment_cpu_offload_fraction=0.0 to disable it."
            )
    if getattr(model_config, "fsdp_symm_mem_scope", None) is not None:
        # Run the pinned engine's device check before opening any run output.
        model_config.to_torchtitan_parallelism_config()
    if getattr(model_config, "kernel_impls", None):
        from titaninfra.kernels.wiring import preflight_custom_kernels

        preflight_custom_kernels(model_config)

    validate_model_schedule(model_config, train_config)
    if mini_mode is not None:
        _validate_mini(model_config, train_config, streams, hf_ckpt_path, mini_mode)
    if train_config.uses_grain:
        from titaninfra.config._grain import validate_grain_decoder

        validate_grain_decoder(model_config, train_config, world_size=world)
        check_grain_runtime()
    elif train_config.data_loading != "full_preload":
        raise ValueError(f"unknown data_loading: {train_config.data_loading!r}")
    if train_config.use_torchtitan_npu:
        # Activate the optional plugin before importing the training engine.
        import torch_npu  # noqa: F401
        import torchtitan_npu  # noqa: F401

    if train_config.accelerator_graph in ("all_groups", "per_group"):
        # Device support depends on the registered accelerator plugin. Keep
        # auto resolution in the engine, where the model spec is available.
        from torchtitan.distributed.accelerator_graph import accelerator_graphs_supported

        resolve_execution(train_config, model_config, graphs_supported=accelerator_graphs_supported())

    from torchtitan.observability.logging import init_logger

    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    init_logger()
    # Resolve every requested dispatcher before opening the run. The worker
    # reuses this spec, including the routed widths and the per-rank bound.
    model_spec = build_model_spec(model_config, train_config) if model_config.ep_backend != "standard" else None
    with OrdinaryRunOutput(model_config, train_config, streams, stage=_infer_stage(streams),
                           hf_ckpt_path=hf_ckpt_path, task_name=task_name, plan_sha256=plan_sha256) as output:
        if _admitted is not None:
            from titaninfra.monitoring.preflight import plan_record

            output.state["preflight"] = plan_record(_admitted, model_config, train_config)
            output.persist()
        return _run_train(model_config, train_config, streams, hf_ckpt_path, task_name,
                          _batch_validator=_batch_validator, _run_output=output, mini_mode=mini_mode,
                          model_spec=model_spec, _admitted=_admitted)


def _verify_admitted_mesh(output, engine, candidate):
    import torch.distributed as dist

    from titaninfra.monitoring.preflight import observed_mesh
    from titaninfra.planning.verification import verify_engine_mesh

    output.state["planned_mesh"] = dataclasses.asdict(candidate.mesh)
    output.state["observed_groups"] = verify_engine_mesh(
        candidate.mesh, engine.parallelism_context, rank=dist.get_rank()
    )
    output.state["preflight"]["observed"] = observed_mesh(output.state["observed_groups"], verified_ranks=1)
    if candidate.shapes is not None and candidate.shapes.layouts:
        from titaninfra.planning.layouts import verify_parameter_layouts

        layout = verify_parameter_layouts(candidate.shapes, candidate.mesh, engine.model_parts, rank=dist.get_rank())
        output.state["observed_layouts"] = layout
        output.state["preflight"]["observed"]["parameter_layout"] = layout["status"]


def _verify_kernel_overrides(trainer, model_config, output):
    """Record only the actual components owned by this pipeline rank."""
    if getattr(model_config, "kernels", None) and model_config.kernels.overrides:
        from titaninfra.engine.kernel_binding import observe_kernel_overrides

        receipt = observe_kernel_overrides(trainer.engine, rank=output.rank)
        trainer.engine.kernel_override_receipt = receipt
        output.state["kernel_overrides"] = receipt
        output.persist()


def _wire_custom_kernels(trainer, model_config):
    """Verify actual rank-local targets before starting experiment loggers."""
    if not getattr(model_config, "kernel_impls", None):
        return
    from titaninfra.kernels.wiring import wire_custom_kernels

    engine = trainer.engine
    wire_custom_kernels(
        engine.model_parts,
        model_config,
        pp_has_first_stage=engine.pp_has_first_stage,
        device=engine.device,
    )


def _validate_mini(m, t: "TrainConfig", streams, hf_ckpt_path, mode):
    from titaninfra.config import ResolutionPolicy
    from titaninfra.config.data import validate_scheduling_combination, validate_streams_mixing_mode
    from titaninfra.models.inkling2_loop.sharding import resolve_data_parallel

    world, _ = resolve_data_parallel(m, world_size=worker_world_size())
    optimizer = t.optimizer
    scratch = mode == "scratch"
    pretrain = mode == "pretrain"
    sft = mode in ("sft", "vision-sft")
    if not (scratch or pretrain or sft) or len(streams) != 1:
        raise ValueError("expected a Mini Grain mode with one stream")
    stream = streams[0]
    policy = ResolutionPolicy(min_pixels=1, max_pixels=4096**2) if mode == "vision-sft" else None
    if not (
        m.name == "inkling2_loop/Mini" and m.freeze_expert_bias is (not scratch)
        and (m.attn_backend, m.attn_mask_type) == ("flex", "block_causal")
        and (m.dtype, m.param_dtype, m.ac_mode) == ("bf16", "fp32", "full")
        and not (m.compile or t.moe_bias_schedule or t.use_torchtitan_npu or m.use_mxfp8)
        and m.moe_top_k is None and m.lora_rank is None
        and t.uses_grain and not t.val_streams and stream.remote is None
        and stream.family == stream.tokenizer_name == m.family
        and stream.data_type == ("messages" if sft else "text")
        and stream.pack_strategy.value == ("full_sample" if sft else "hard_truncate")
        and stream.add_bos_eos is (not sft) and stream.resolution_policy == policy
        and (t.local_batch_size, t.seq_len) == (1, 2048) and t.global_batch_size in (-1, world)
        and (t.steps, t.scheduler.warmup_steps) == ((15, 3) if sft else (20, 5))
        and t.chunked_loss and t.loss_num_chunks == 8
        and (optimizer.name, optimizer.state_dtype) == ("AdamW", "bf16")
        and optimizer.lr == (5e-6 if sft else 1e-5 if pretrain else 1e-4)
        and (optimizer.beta1, optimizer.beta2, optimizer.eps, optimizer.weight_decay) == (0.9, 0.95, 1e-8, 0.1)
        and t.max_grad_norm == 1.0
        and (t.scheduler.min_lr_ratio, t.scheduler.name) == (0.1, "cosine")
        and (t.seed, t.shuffle_seed, t.shuffle, t.num_workers) == (42, 42, True, 1)
        and t.ckpt_interval == (10 if pretrain else 100) and t.keep_latest_k == 2
        and t.enable_first_step_checkpoint is (not pretrain) and t.async_checkpoint == "disabled"
        and not (t.last_save_model_only or t.last_save_in_hf)
        and hf_ckpt_path is None and t.resume_from is None and t.initial_load_model_only is None
        and t.tokenizer_path and t.initial_load_path == (None if scratch else t.tokenizer_path)
        and t.initial_load_in_hf is (not scratch)
    ):
        raise ValueError(f"expected the Mini Grain {mode} recipe with one local batch per data rank")
    validate_streams_mixing_mode(streams)
    validate_scheduling_combination(streams, t)


def _log_training_start(model_config, train_config):
    auto = getattr(train_config, "uses_grain", False) and "steps" not in train_config.model_fields_set
    steps = "待规划" if auto else train_config.steps
    logger.info(
        f"开始训练：模型={model_config.name}，步数={steps}，"
        f"local_batch_size={train_config.local_batch_size}，seq_len={train_config.seq_len}"
    )


def _resume_metrics(train, setup, *, selection=None):
    """Continue an archived run only when training state follows the weights."""
    initial_dcp = setup.initial_load_path is not None and not setup.initial_load_in_hf
    if getattr(train.logging, "archive_project", None) is None:
        return bool(train.resume_from) or initial_dcp
    if selection is not None:
        # Automatic Grain recovery clears initial_load_path after resolving a folder.
        return selection.info is not None and not selection.model_only
    if {"optimizer", "train_state"}.intersection(train.exclude_from_loading):
        return False
    return bool(train.resume_from) or (initial_dcp and not train.initial_load_model_only)


def _run_train(
    model_config,
    train_config,
    streams: list,
    hf_ckpt_path: str | None = None,
    task_name: str | None = None,
    _batch_validator=None,
    *,
    _run_output,
    mini_mode=None,
    model_spec=None,
    _admitted=None,
) -> "TrainResult":
    """Run train."""
    for stream in (*streams, *(getattr(train_config, "val_streams", None) or ())):
        local = getattr(stream, "local", None)
        if local and (Path(local) / "index.json").is_file() and not (Path(local) / "manifest.json").is_file():
            raise ValueError(f"legacy MDS directory is not supported: convert {local} to a Grain bundle")

    try:
        import torchtitan.trainer  # noqa: F401  # gate: verify torchtitan importable

        from titaninfra.engine.train_step import (
            install_torch_dist_set_timeout_compat,
        )
        from titaninfra.utils.optim_load_compat import (
            install_preserve_state_dtype_on_load_compat,
        )

        install_torch_dist_set_timeout_compat()
        install_preserve_state_dtype_on_load_compat()
    except ImportError as e:
        raise ImportError(
            f"训练需要 torchtitan 包：{e}\n"
            "请参考 torchtitan 文档安装：https://github.com/pytorch/torchtitan"
        ) from e

    from titaninfra.config._pipeline import validate_pipeline_stages

    if model_spec is None:
        model_spec = build_model_spec(model_config, train_config)
    validate_pipeline_stages(model_config, model_spec)
    family = model_config.family

    tokenizer_path = train_config.tokenizer_path or hf_ckpt_path or ""
    hf_assets_path = tokenizer_path or "./assets"
    from titaninfra.recipes.action.assets import bind_override

    bind_override(model_spec, family, hf_assets_path)

    stage = _infer_stage(streams)
    if train_config.data_loading == "full_preload":
        return _run_torchtitan_token_backend(
            model_config, train_config, streams, hf_ckpt_path, task_name, _batch_validator,
            _run_output, model_spec, hf_assets_path, stage, _admitted=_admitted,
        )
    # Grain resolves seeds, automatic resumes and source migrations in select().
    # Do not scan the output or infer random initialization before rank agreement.
    ckpt_setup = CheckpointSetup.for_output(
        ckpt_subdir=train_config.ckpt_subdir,
        dump_folder=train_config.dump_folder,
        task_name=task_name,
    )
    from dataclasses import replace

    from titaninfra.checkpointing.grain import discover, select

    def choose():
        initial = train_config.initial_load_path or hf_ckpt_path
        choice = select(train_config, replace(
            ckpt_setup, initial_load_path=initial,
            initial_load_in_hf=(train_config.initial_load_in_hf if train_config.initial_load_path
                                else bool(initial and _is_hf_path(initial))),
        ))
        if mini_mode and choice.path is not None and not choice.info:
            if not (choice.hf and train_config.initial_load_in_hf):
                raise ValueError(f"Mini {mini_mode} requires a full Grain checkpoint")
        validate_initial_checkpoint(choice.setup(ckpt_setup))
        return choice

    if train_config.resume_from and not train_config.logging.save_weights:
        from titaninfra.utils.resume import read_only_checkpoint_root

        ckpt_setup = replace(ckpt_setup, ckpt_subdir=read_only_checkpoint_root(train_config.resume_from))
    if _admitted is None:
        selection = discover(choose)
    else:
        from titaninfra.checkpointing._generation import WriterGeneration
        from titaninfra.planning.elastic_agent import worker_membership

        identity = _run_output.identity
        member = worker_membership(identity.plan_sha256)
        writer = None
        if member is not None:
            writer = WriterGeneration(
                member.owner, member.epoch, member.generation, identity.plan_sha256, identity.membership_slot
            )
        selection = discover(choose, writer=writer)
    ckpt_setup = selection.setup(ckpt_setup)
    ckpt_subdir = ckpt_setup.ckpt_subdir
    dump_folder = ckpt_setup.dump_folder
    if selection.path is None:
        log_random_initialization(stage, Path(dump_folder) / ckpt_subdir)
    else:
        logger.info(
            "Grain checkpoint source=%s model_only=%s hf=%s",
            selection.source or selection.path, selection.model_only, selection.hf,
        )

    logger.info(
        f"Checkpoint 配置详情：\n"
        f"  - hf_ckpt_path (输入): {hf_ckpt_path or 'None'}\n"
        f"  - initial_load_path: {ckpt_setup.initial_load_path or 'None'}\n"
        f"  - initial_load_in_hf: {ckpt_setup.initial_load_in_hf}\n"
        f"  - checkpoint 目录: {ckpt_subdir}\n"
        f"  - dump_folder: {dump_folder}"
    )
    policy = getattr(_run_output, "schedule", None) or resolve_schedule(train_config)
    if policy.has_metrics:
        is_resume = _resume_metrics(train_config, ckpt_setup, selection=selection)
        setup_wandb_env(train_config, dump_folder=dump_folder, is_resume=is_resume,
                        resume_folders=tuple(path for path in (
                            ckpt_setup.initial_load_path, ckpt_subdir, train_config.resume_from,
                            str(Path(train_config.resume_from).parent) if train_config.resume_from else None,
                        ) if path) + _run_output.resume_folders)
    _run_output.checkpoint(ckpt_setup)

    from titaninfra.engine import grain

    load = grain.data_loaders if mini_mode else grain.loaders
    options = grain.resume_options(selection.data, train_config)
    if _admitted is not None:
        from titaninfra.planning.admission import bind_grain_target

        options["saved_target"] = bind_grain_target(_admitted, model_config, train_config, selection)
        if _admitted.recovery is not None and _admitted.recovery.step is not None:
            selection = replace(selection, approved_receipt=_admitted.recovery.receipt)
    dataloader_cfg, validator_cfg = load(
        streams, train_config, model_config, spec=model_spec, path=hf_assets_path,
        dump_folder=dump_folder,
        **options,
    )

    trainer_cfg = build_torchtitan_trainer_config(
        model_spec=model_spec,
        hf_assets_path=hf_assets_path,
        dump_folder=dump_folder,
        dataloader_cfg=dataloader_cfg,
        validator_cfg=validator_cfg,
        train_config=train_config,
        model_config=model_config,
        ckpt_setup=ckpt_setup,
        ckpt_dir=ckpt_subdir,
        build_quantization_config_fn=_build_quantization_config,
        run_paths=_run_output.paths,
    )

    _log_training_start(model_config, train_config)

    trainer_cfg.checkpointer.initial_load_model_only = selection.model_only
    trainer = grain.build(trainer_cfg, train_config, _run_output, selection)
    _run_output.trainer = trainer
    if _admitted is not None:
        _verify_admitted_mesh(_run_output, trainer.engine, _admitted)
    _wire_custom_kernels(trainer, model_config)
    if hasattr(_run_output, "initialize_experiment"):
        _run_output.initialize_experiment(train_config)
    trainer._monitoring_attempt = getattr(getattr(_run_output, "identity", None), "attempt", 1)
    trainer.engine.checkpointer.event_observer = _run_output.observe_checkpoint
    if hasattr(trainer.engine, 'model_parts'):
        from titaninfra.monitoring.evidence import bind_engine_evidence

        bind_engine_evidence(_run_output, trainer.engine, grain=True)
        _run_output.stack.callback(_run_output.checkpoint_evidence.deactivate)
    if policy.has_metrics and hasattr(trainer, "metrics_processor"):
        _run_output.connect_metrics()

    if _batch_validator is not None:
        trainer._batch_validator = _batch_validator

    _wire_grain_loss(
        trainer, dataloader_cfg.weighted,
        validator_cfg.dataloader.weighted if validator_cfg is not None else None,
    )

    if train_config.chunked_loss:
        logger.info(
            f"已启用分块 CE loss（upstream ChunkedLossWrapper，num_chunks={train_config.loss_num_chunks}）"
        )

    setup_training_hooks(trainer, train_config, model_config=model_config)
    build_and_inject_data_metrics(trainer, train_config, streams, model_config=model_config)
    logger.info("Grain target=%s main_steps=%s", trainer.dataloader.target, trainer.dataloader.main_steps)

    if policy.wandb:
        _run_output.record_wandb()

    if policy.profiling.kineto:
        from titaninfra.profiling import install_op_region_hooks

        install_op_region_hooks(trainer.engine.model_parts)

    import torch.distributed
    torch.distributed.barrier()
    logger.info("Phase 1 barrier: all ranks finished model/dataloader construction")

    _original_ckpt_load = trainer.engine.checkpointer.load

    def _load_then_barrier(*args, **kwargs):
        result = trainer.transaction.load(_original_ckpt_load, *args, **kwargs)
        from titaninfra.checkpointing.grain import peek, require

        trainer.dataloader.group.agree(lambda: trainer.transaction.validate(result))
        if selection.info:
            require(peek(trainer) == selection.info["next"])
            if _admitted is not None and _admitted.recovery is not None:
                from titaninfra.planning.admission import verify_grain_step

                trainer.dataloader.group.agree(lambda: verify_grain_step(_admitted, selection, trainer.dataloader))
        trainer.dataloader.group.agree(lambda: grain.check(trainer))
        torch.distributed.barrier()
        if result:
            _run_output.checkpoint_loaded()
        logger.info("Phase 2 barrier: all ranks finished checkpoint load")
        return result

    trainer.engine.checkpointer.load = _load_then_barrier

    trainer.train()
    trainer.dataloader.group.agree(lambda: grain.check(trainer, finish=True))
    if policy.metrics.enabled:
        _log_worker_stats(trainer)

    from titaninfra.trainer import TrainResult
    return TrainResult(
        stage=stage,
        ckpt_dir=ckpt_subdir if train_config.logging.save_weights else None,
        steps=trainer.config.training.steps,
        model_name=model_config.name,
    )


def _run_torchtitan_token_backend(
    model_config,
    train_config,
    streams,
    hf_ckpt_path,
    task_name,
    _batch_validator,
    _run_output,
    model_spec,
    hf_assets_path,
    stage,
    *,
    _admitted=None,
):
    """Run general pipeline training through TitanInfraTrainer and TokenTextDataLoader."""
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.components.validator import Validator

    from titaninfra.config._pipeline import resolve_dp_degree, validate_pipeline_batch
    from titaninfra.data.sft_utils import load_hf_tokenizer
    from titaninfra.data.token_dataloader import (
        TokenTextDataLoader,
        compute_repeat_plan,
        load_stream_rows,
    )
    from titaninfra.engine._pretrain_helpers import _loss_vocab_size
    from titaninfra.engine.train_step import TitanInfraTrainer
    from titaninfra.trainer import TrainResult

    world_size = worker_world_size()
    dp_degree = resolve_dp_degree(model_config, 1 if world_size is None else world_size)
    validate_pipeline_batch(model_config, train_config, dp_degree=dp_degree)
    local_bs = train_config.local_batch_size
    group_samples = local_bs * dp_degree * model_config.num_pp_microbatches
    global_bs = train_config.global_batch_size if train_config.global_batch_size > 0 else group_samples
    accumulation_groups = global_bs // group_samples
    # Both stream consumers count individual local batches, including all pipeline microbatches.
    microbatches_per_step = accumulation_groups * model_config.num_pp_microbatches

    if streams and all(s.repeat is not None for s in streams):
        family = model_config.family
        if family == "inkling2_loop":
            from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer

            text_tok = Inkling2Tokenizer.Config().build(tokenizer_path=hf_assets_path)
        elif family in ("kimi_vl", "kimi_k2_7"):
            from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer

            text_tok = AutoFallbackTokenizer.Config().build(tokenizer_path=hf_assets_path)
        else:
            text_tok = HuggingFaceTokenizer.Config().build(tokenizer_path=hf_assets_path)
        rows_per_stream = [load_stream_rows(s) for s in streams]
        has_msg = any(s.data_type == "messages" for s in streams)
        msg_tok = load_hf_tokenizer(hf_assets_path) if has_msg else None
        derived_steps, _ = compute_repeat_plan(
            rows_per_stream,
            streams,
            text_tok,
            msg_tok,
            seq_len=train_config.seq_len,
            local_batch_size=local_bs,
            gas=microbatches_per_step,
            dp_world_size=dp_degree,
            shuffle=train_config.shuffle,
            shuffle_seed=train_config.shuffle_seed,
        )
        if derived_steps > 0:
            logger.info(f"repeat 配额推导 total_steps: {train_config.steps} -> {derived_steps}")
            train_config = train_config.model_copy(update={"steps": derived_steps})

    ckpt_setup = resolve_checkpoint_config(
        resume_from=train_config.resume_from,
        save_weights=train_config.logging.save_weights,
        ckpt_subdir=train_config.ckpt_subdir,
        dump_folder=train_config.dump_folder,
        hf_ckpt_path=hf_ckpt_path,
        task_name=task_name,
        stage=stage,
        is_hf_path_fn=_is_hf_path,
        initial_load_path=train_config.initial_load_path,
        initial_load_in_hf=train_config.initial_load_in_hf,
    )
    validate_initial_checkpoint(ckpt_setup)
    ckpt_subdir = ckpt_setup.ckpt_subdir
    dump_folder = ckpt_setup.dump_folder

    policy = getattr(_run_output, "schedule", None) or resolve_schedule(train_config)
    if policy.has_metrics:
        is_resume = _resume_metrics(train_config, ckpt_setup)
        setup_wandb_env(
            train_config,
            dump_folder=dump_folder,
            is_resume=is_resume,
            resume_folders=tuple(
                path
                for path in (
                    ckpt_setup.initial_load_path,
                    ckpt_subdir,
                    train_config.resume_from,
                    str(Path(train_config.resume_from).parent) if train_config.resume_from else None,
                )
                if path
            ) + tuple(getattr(_run_output, "resume_folders", ())),
        )
    if hasattr(_run_output, "checkpoint"):
        _run_output.checkpoint(ckpt_setup)

    label_vocab_size = _loss_vocab_size(model_spec)
    dataloader_cfg = TokenTextDataLoader.Config(
        streams=list(streams),
        hf_tokenizer_path=hf_assets_path,
        label_vocab_size=label_vocab_size,
        repeat=True,
        shuffle=train_config.shuffle,
        shuffle_seed=train_config.shuffle_seed,
        training_steps=train_config.steps,
        gas=microbatches_per_step,
        num_workers=train_config.num_workers,
    )
    validator_cfg = None
    if train_config.val_streams:
        val_dl_cfg = TokenTextDataLoader.Config(
            streams=list(train_config.val_streams),
            hf_tokenizer_path=hf_assets_path,
            label_vocab_size=label_vocab_size,
            repeat=False,
            shuffle=False,
            shuffle_seed=train_config.shuffle_seed,
            training_steps=train_config.eval_steps,
            gas=1,
            num_workers=0,
        )
        validator_cfg = Validator.Config(
            freq=train_config.eval_freq,
            steps=train_config.eval_steps,
            dataloader=val_dl_cfg,
        )

    trainer_cfg = build_torchtitan_trainer_config(
        model_spec=model_spec,
        hf_assets_path=hf_assets_path,
        dump_folder=dump_folder,
        dataloader_cfg=dataloader_cfg,
        validator_cfg=validator_cfg,
        train_config=train_config,
        model_config=model_config,
        ckpt_setup=ckpt_setup,
        ckpt_dir=ckpt_subdir,
        build_quantization_config_fn=_build_quantization_config,
        run_paths=_run_output.paths,
    )

    from titaninfra.checkpointing.execution import bind_execution
    from titaninfra.monitoring.compiler import bind_compiler_seed

    trainer = TitanInfraTrainer(trainer_cfg)
    _run_output.trainer = trainer
    bind_compiler_seed(_run_output, trainer.engine)
    _verify_kernel_overrides(trainer, model_config, _run_output)
    if _admitted is not None:
        _verify_admitted_mesh(_run_output, trainer.engine, _admitted)
    _wire_custom_kernels(trainer, model_config)
    if hasattr(_run_output, "initialize_experiment"):
        _run_output.initialize_experiment(train_config, resolved_global_batch_size=global_bs)
    if hasattr(trainer.engine, "checkpointer") and hasattr(_run_output, "observe_checkpoint"):
        trainer.engine.checkpointer.event_observer = _run_output.observe_checkpoint
    if policy.diagnostics.resources.training_memory:
        from titaninfra.monitoring.evidence import bind_training_memory

        bind_training_memory(_run_output, trainer.engine)
    if _batch_validator is not None:
        trainer._batch_validator = _batch_validator
    trainer._monitoring_attempt = getattr(getattr(_run_output, "identity", None), "attempt", 1)
    setup_training_hooks(trainer, train_config, model_config=model_config)
    apply_calibration_schedule(trainer, train_config)
    build_and_inject_data_metrics(trainer, train_config, streams, model_config=model_config)
    bind_execution(trainer.engine, model_config)
    if getattr(model_config, "moe_aux_loss_coeff", None):
        _run_output.record_loss_execution()

    builtin_mtp = False
    if policy.metrics.enabled:
        from titaninfra.monitoring.mtp_builtin import bind_builtin_mtp_metrics

        builtin_mtp = bind_builtin_mtp_metrics(trainer)
    archived = getattr(getattr(_run_output, "paths", None), "project", None) is not None
    scheduled = getattr(getattr(train_config, "logging", None), "scheduled", False)
    if policy.has_metrics and (builtin_mtp or archived or scheduled) and hasattr(_run_output, "connect_metrics"):
        if archived or scheduled:
            _run_output.connect_metrics(effective_train=train_config)
        else:
            _run_output.connect_metrics()

    # Upstream Trainer.train() closes metrics processors and finishes the W&B run
    # on return, so persist run identity BEFORE training (same as Grain branch).
    if policy.wandb:
        _run_output.record_wandb()

    # RunOutput.__exit__ closes _run_output.trainer (self.resource) exactly once
    # on both success and failure; do not close it a second time here.
    trainer.train()

    return TrainResult(
        stage=stage,
        ckpt_dir=ckpt_subdir if train_config.logging.save_weights else None,
        steps=trainer.config.training.steps,
        model_name=model_config.name,
    )


def build_model_spec(model_config, train_config):
    """Resolve and validate the training spec without constructing model weights."""
    family, flavor = model_config.parse_name()
    _parallelism_for_build = model_config.to_torchtitan_parallelism_config()
    model_spec = _load_model_spec(
        family,
        flavor,
        parallelism=_parallelism_for_build,
        seq_len=train_config.seq_len,
        attn_backend=model_config.attn_backend,
        enable_compile=model_config.compile,
    )
    logger.info(
        "加载模型 spec：%s/%s，parallelism=%s，dtype=%s，param_dtype=%s，compile=%s",
        family, flavor, _parallelism_for_build, model_config.dtype, model_config.param_dtype, model_config.compile,
    )

    model_spec.max_context_length = train_config.seq_len
    if family == "qwen2_5":
        # CosSinRoPE allocates its cache from the layer config, not the decoder limit.
        for layer in model_spec.layers:
            rope = layer.attention.rope
            rope.max_context_length = max(rope.max_context_length, train_config.seq_len)

    _transforms = _build_quantization_config(model_config)
    if _transforms:
        model_spec = _apply_converters(model_spec, _transforms)
        logger.info(f"已应用 {len(_transforms)} 个量化 transform 到 model config")

    model_spec = _apply_attn_backend(model_spec, model_config.attn_backend)
    logger.info(
        "Selected attn_backend=%r with requested attn_mask_type=%r. "
        "The full_preload packer preserves document boundaries in token positions.",
        model_config.attn_backend, model_config.attn_mask_type,
    )

    # "layers.0.attention.inner_attention must use CPInnerAttention, such as
    # AllGatherKVFlexInnerAttention, when the context parallel degree is larger
    if model_config.cp > 1:
        model_spec = _apply_context_parallel_transform(model_spec)
        logger.info(
            f"已应用上游 ContextParallelTransform（cp={model_config.cp}）："
            f"inner_attention -> CPInnerAttention 子类"
        )

    from titaninfra.models.moe_balance import resolve_balance

    balance_spec = resolve_balance(family, model_config)
    if (
        balance_spec.bias_gamma is not None or model_config.moe_top_k is not None
        or model_config.freeze_expert_bias or model_config.freeze_router
    ):
        logger.info("MoE bias_gamma=%s freeze_expert_bias=%s", balance_spec.bias_gamma, model_config.freeze_expert_bias)
        model_spec = _apply_moe_config(
            model_spec,
            balance_spec.bias_gamma,
            model_config.moe_top_k,
            freeze_expert_bias=model_config.freeze_expert_bias,
            freeze_router=model_config.freeze_router,
        )

    if model_config.ep > 1:
        model_spec = _apply_moe_comm_backend(
            model_spec,
            model_config.ep_backend,
            ep=model_config.ep,
            local_batch_size=train_config.local_batch_size,
            seq_len=train_config.seq_len,
            cp=model_config.cp,
            tp=model_config.tp,
        )
        logger.info(f"已覆盖 MoE token_dispatcher → ep_backend={model_config.ep_backend!r}")

    if model_config.lora_rank is not None:
        model_spec = _apply_lora_transform(model_spec, model_config)
        logger.info(
            f"已应用 LoRATransform（rank={model_config.lora_rank}, "
            f"alpha={model_config.lora_alpha}, "
            f"target={model_config.lora_target_modules}）"
        )

    from titaninfra.config._regions import apply_model_regions

    apply_model_regions(model_config, model_spec)
    if getattr(model_config, "kernels", None) and model_config.kernels.overrides:
        from titaninfra.config._kernels import validate_kernel_selection
        from titaninfra.kernels.overrides import apply_kernel_overrides

        validate_kernel_selection(model_config, train_config)
        model_spec = apply_kernel_overrides(model_config, model_spec)
    return model_spec


def _build_quantization_config(model_config) -> list:
    """Build and return the configured objects."""
    transforms = []

    if model_config.use_mxfp8:
        from torchtitan.config.transform.quantization import MXFP8LinearTransform

        transforms.append(MXFP8LinearTransform())
        logger.info("MXFP8 requires SM100 or later and compatible torchao kernels")

    return transforms


def _apply_converters(model_spec, transforms: list):
    """Apply the requested transformation."""
    if not transforms:
        return model_spec
    from torchtitan.config.transform.apply import transform_model_config_
    return transform_model_config_(model_spec, transforms)


def _load_model_spec(
    family: str,
    flavor: str,
    *,
    parallelism=None,
    seq_len: int | None = None,
    attn_backend: str = "flex",
    enable_compile: bool = True,
):
    """Load and return the requested data."""
    try:
        from titaninfra.models import is_supported as _titaninfra_is_supported

        _in_titaninfra = _titaninfra_is_supported(family)
    except ImportError:
        _in_titaninfra = False
    _in_torchtitan = importlib.util.find_spec(f"torchtitan.models.{family}") is not None

    if not (_in_titaninfra or _in_torchtitan):
        raise ValueError(
            f"不支持的模型系列 '{family}'（titaninfra.models 未注册且 torchtitan.models 无此模块）\n"
            f"model name 格式：'<family>/<flavor>'，如 'qwen3/8B'"
        )

    import inspect

    from titaninfra.models import is_supported, load_model_spec

    if is_supported(family):
        logger.info(f"从 titaninfra.models.{family} 加载模型：{flavor}")
        model_spec = load_model_spec(
            family, flavor, parallelism=parallelism, attn_backend=attn_backend, seq_len=seq_len
        )
        validate = getattr(model_spec, "validate_training_config", None)
        if validate is not None:
            validate(seq_len=seq_len, attn_backend=attn_backend, enable_compile=enable_compile)
        return model_spec

    module = importlib.import_module(f"torchtitan.models.{family}")

    try:
        if hasattr(module, "build_model_config"):
            factory = module.build_model_config
            if parallelism is None:
                from torchtitan.config.parallelism import ParallelismConfig

                parallelism = ParallelismConfig()
            requested = {
                "parallelism": parallelism,
                "seq_len": seq_len,
                "attn_backend": attn_backend,
            }
            parameters = inspect.signature(factory).parameters
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
            )
            factory_kwargs = {
                k: v for k, v in requested.items() if accepts_kwargs or k in parameters
            }
            if "attn_backend" not in parameters and not accepts_kwargs and attn_backend != "flex":
                raise ValueError(
                    f"模型家族 {family} 的 build_model_config 不接受 attn_backend 参数，"
                    f"不支持请求的 attn_backend={attn_backend!r}。"
                )
            model_spec = factory(flavor, **factory_kwargs)
        elif hasattr(module, "model_registry"):
            model_spec = module.model_registry(flavor)
        else:
            raise AttributeError(
                f"torchtitan.models.{family} exposes neither build_model_config "
                "nor model_registry"
            )
        logger.info(f"从 torchtitan.models.{family} 加载模型：{flavor}")
    except KeyError as e:
        configs_dict = getattr(module, f"{family}_configs", {})
        available = sorted(configs_dict.keys())

        titaninfra_hint = ""
        if flavor.endswith("_titaninfra"):
            titaninfra_hint = (
                f"\n提示：'{flavor}' 是 TitanInfra 维护版本，"
                f"请使用 'qwen3/{flavor.replace('_titaninfra', '')}' 加载 TorchTitan 版本。"
            )

        raise KeyError(
            f"'{family}' 系列不支持 flavor '{flavor}'，"
            f"可用的 flavor：{available}"
            f"{titaninfra_hint}"
        ) from e

    return model_spec


def _apply_attn_backend(model_spec, attn_backend: str):
    """Apply the requested transformation."""

    from torchtitan.models.common import FlexInnerAttention
    from torchtitan.models.common.attention import (
        MLAAttention,
        SlidingWindowFlexInnerAttention,
        SlidingWindowVarlenInnerAttention,
    )

    if attn_backend == "varlen":
        # Model was already built with varlen attention (e.g. kimi_k3 KDA
        # layers, or gpt_oss explicitly opting into varlen for eval).
        # No override needed.
        return model_spec

    if attn_backend != "flex":
        raise ValueError(
            f"Unknown attn_backend: {attn_backend!r} (supported: 'flex', "
            "'varlen' — sdpa was removed with the torchtitan upstream-tip "
            "migration, see config/model.py)"
        )

    def _build_plain_inner_attention(current, layer):
        """Pick a replacement for a directly-swappable backend config.

        Sliding-window specialization is architecture, not backend choice,
        and must survive this override under BOTH cases:
        1. Already a FlexInnerAttention SUBCLASS (not the bare class) —
           left untouched entirely (e.g. gemma4-style hybrid sliding+full
           attention already on flex).
        2. A SlidingWindowVarlenInnerAttention (e.g. gpt_oss's own
           internal default attn_backend='varlen' constructs sliding
           layers this way) — CONVERTED to the equivalent
           SlidingWindowFlexInnerAttention, carrying sliding_window_size
           forward. Without this, switching a varlen-default family to
           flex would silently turn every sliding-window layer into a
           full-attention layer (caught by testing gpt_oss end-to-end,
           not a hypothetical).

        Layers with head_dim > _LARGE_HEAD_DIM_THRESHOLD get a small-block
        kernel_options hint so inductor can find a SRAM-fitting Triton kernel;
        others keep default autotune.
        """
        from torchtitan.models.common.attention import VarlenInnerAttention

        swappable_types = (
            FlexInnerAttention.Config,
            VarlenInnerAttention.Config,
            SlidingWindowFlexInnerAttention.Config,
            SlidingWindowVarlenInnerAttention.Config,
        )
        # Only plain full/sliding Flex or Varlen inner backends are swappable;
        # architecture-specific inner kernels (InnerKDA, InnerGDN, etc.) and
        # pre-configured Flex subclasses (e.g. QK-Clip) stay untouched.
        if type(current) not in swappable_types:
            return current
        if isinstance(current, SlidingWindowFlexInnerAttention.Config):
            return current
        if isinstance(current, SlidingWindowVarlenInnerAttention.Config):
            return SlidingWindowFlexInnerAttention.Config(
                sliding_window_size=current.sliding_window_size
            )
        head_dim = getattr(layer.attention, "head_dim", None) or 0
        if head_dim > _LARGE_HEAD_DIM_THRESHOLD:
            return FlexInnerAttention.Config(
                kernel_options=dict(_LARGE_HEAD_DIM_KERNEL_OPTIONS)
            )
        return FlexInnerAttention.Config()

    def _build_inner_attention(layer):
        """Per-layer inner_attention config.

        MLA families (deepseek_v3 and architecturally alike families) wrap
        the real backend one level deeper: attention.inner_attention is an
        MLAAttention.Config carrying wkv_b/packed_kv_head_dim plus its OWN
        nested .inner_attention field holding the actual swappable backend.
        Rebuild the wrapper with only its nested backend swapped — replacing
        the wrapper itself would silently drop wkv_b and build an
        architecturally wrong attention module (DeepSeekMLAAttention.Config
        .__post_init__ raises ValueError if its inner_attention isn't an
        MLAAttention.Config, which is how this was caught — not assumed).
        """
        current = layer.attention.inner_attention
        if isinstance(current, MLAAttention.Config):
            return dataclasses.replace(
                current,
                inner_attention=_build_plain_inner_attention(
                    current.inner_attention, layer
                ),
            )
        return _build_plain_inner_attention(current, layer)

    def _replace_layer_attention(layer):
        """Replace layer attention."""
        from torchtitan.models.common.attention.gdn import GDN

        if isinstance(layer.attention, GDN.Config):
            return layer
        return dataclasses.replace(
            layer,
            attention=dataclasses.replace(
                layer.attention,
                inner_attention=_build_inner_attention(layer),
            ),
        )

    new_layers = [_replace_layer_attention(layer) for layer in model_spec.layers]
    return dataclasses.replace(model_spec, layers=new_layers)


def _apply_context_parallel_transform(model_spec):
    """Apply the upstream ContextParallelTransform to decoder inner attention configs."""
    import copy

    from torchtitan.config.transform.context_parallel import ContextParallelTransform
    from torchtitan.models.common.attention import (
        FlexInnerAttention,
        SlidingWindowFlexInnerAttention,
    )
    from torchtitan.models.common.attention.cp_attention import (
        AllGatherKVFlexInnerAttention,
        AllGatherKVSlidingWindowFlexInnerAttention,
    )
    from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
    from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
    from torchtitan.models.common.attention.cp_mla import AllGatherKVMLAFlexAttention
    from torchtitan.models.common.attention.gdn import InnerGDN
    from torchtitan.models.common.attention.kda import InnerKDA
    from torchtitan.models.common.attention.mla import MLAAttention

    transform = ContextParallelTransform(
        inner_attention_map={
            MLAAttention: AllGatherKVMLAFlexAttention,
            FlexInnerAttention: AllGatherKVFlexInnerAttention,
            SlidingWindowFlexInnerAttention: AllGatherKVSlidingWindowFlexInnerAttention,
            InnerKDA: ContextParallelInnerKDA,
            InnerGDN: ContextParallelInnerGDN,
        }
    )
    return transform.transform(copy.deepcopy(model_spec))


def _apply_moe_config(
    model_spec, load_balance_coeff: float | None, top_k: int | None, *,
    freeze_expert_bias: bool = False, freeze_router: bool = False,
):
    """Apply the requested transformation."""

    from torchtitan.models.common.moe import MoE

    if load_balance_coeff is None and top_k is None and not (freeze_expert_bias or freeze_router):
        return model_spec
    new_layers = []
    changed = False
    for layer in model_spec.layers:
        # Gemma4 runs a dense MLP alongside its routed branch. Preserve the
        # dense branch when updating the router and its matching dispatcher.
        if isinstance(layer.feed_forward, MoE.Config):
            original_moe = layer.feed_forward
            separate_branch = False
        elif isinstance(getattr(layer, "moe", None), MoE.Config):
            original_moe = layer.moe
            separate_branch = True
        else:
            new_layers.append(layer)
            continue
        changed = True
        moe_kwargs = {}
        if freeze_expert_bias:
            moe_kwargs["freeze_expert_bias"] = True
        if load_balance_coeff is not None:
            moe_kwargs["load_balance_coeff"] = load_balance_coeff
        if top_k is not None:
            if top_k > original_moe.num_experts:
                raise ValueError(f"top_k={top_k} exceeds num_experts={original_moe.num_experts}")
            experts = original_moe.routed_experts
            dispatcher = dataclasses.replace(experts.token_dispatcher, top_k=top_k)
            moe_kwargs["router"] = dataclasses.replace(original_moe.router, top_k=top_k)
            moe_kwargs["routed_experts"] = dataclasses.replace(experts, token_dispatcher=dispatcher)
        if freeze_router:
            from titaninfra.models.inkling2_loop.moe import Inkling2RouterGate

            router = moe_kwargs.get("router", original_moe.router)
            if not isinstance(router.gate, Inkling2RouterGate.Config):
                raise ValueError("freeze_router requires an Inkling-2 MoE router gate")
            frozen_gate = dataclasses.replace(router.gate, freeze_router=True)
            moe_kwargs["router"] = dataclasses.replace(router, gate=frozen_gate)

        new_moe = dataclasses.replace(original_moe, **moe_kwargs)
        new_layers.append(
            dataclasses.replace(layer, moe=new_moe)
            if separate_branch
            else dataclasses.replace(layer, feed_forward=new_moe)
        )

    if not changed:
        if freeze_router:
            raise ValueError("freeze_router requires a model with MoE layers")
        if freeze_expert_bias:
            raise ValueError("freeze_expert_bias requires a model with MoE layers")
        if top_k is not None:
            raise ValueError("model.moe_top_k requires a model with MoE layers. Set model.moe_top_k=None.")
        return model_spec
    return dataclasses.replace(model_spec, layers=new_layers)


def _apply_lora_transform(model_spec, model_config):
    """Apply LoRATransform for PEFT (Parameter-Efficient Fine-Tuning).

    Freezes non-target base weights and trains LoRA adapters plus any explicitly
    trainable modules. The caller must also set
    checkpointer.model_param_checkpoint_type_map = lora.param_checkpoint_type
    so that step checkpoints exclude frozen base weights.
    """
    from torchtitan.config.transform import transform_model_config_
    from torchtitan.config.transform.lora import LoRATransform

    transform = LoRATransform(
        rank=model_config.lora_rank,
        alpha=model_config.lora_alpha,
        target_modules=model_config.lora_target_modules,
        trainable_modules=model_config.lora_trainable_modules,
        expert_adapter_layout=model_config.lora_expert_adapter_layout,
    )
    return transform_model_config_(model_spec, [transform])


def _apply_moe_comm_backend(
    model_spec,
    comm_backend: str,
    *,
    local_batch_size: int,
    seq_len: int,
    cp: int,
    tp: int,
    ep: int | None = None,
):
    """Bind the requested expert dispatcher for ordinary training and RL."""

    from torchtitan.models.common.moe import MoE, RoutedExperts

    from titaninfra.config._pipeline import routed_tokens_per_rank
    from titaninfra.models._tt_compat import make_token_dispatcher_config, validate_expert_dispatchers

    has_moe = any(isinstance(getattr(layer, "feed_forward", None), MoE.Config) for layer in model_spec.layers)
    if not has_moe:
        if comm_backend != "standard":
            raise ValueError(
                f"model.ep_backend={comm_backend!r} requires a supported feed_forward MoE layer. "
                "Use model.ep_backend='standard' for this layout."
            )
        return model_spec

    num_max_tokens_per_rank = routed_tokens_per_rank(local_batch_size * seq_len, cp=cp, tp=tp)

    new_layers = []
    for index, layer in enumerate(model_spec.layers):
        if not isinstance(getattr(layer, "feed_forward", None), MoE.Config):
            new_layers.append(layer)
            continue

        if comm_backend != "standard" and not isinstance(layer.feed_forward.routed_experts, RoutedExperts.Config):
            raise ValueError(
                f"model.ep_backend={comm_backend!r} requires replaceable routed experts at "
                f"layers.{index}.feed_forward. Select a model with a TorchTitan token dispatcher."
            )
        old_dispatcher = layer.feed_forward.routed_experts.token_dispatcher
        new_dispatcher = make_token_dispatcher_config(
            num_experts=old_dispatcher.num_experts,
            top_k=old_dispatcher.top_k,
            comm_backend=comm_backend,
            # Dispatch and combine transfer the expert input width. The
            # intermediate between w13 and w2 stays local (1152 on Mini).
            hidden_dim=layer.feed_forward.routed_experts.w13.in_features,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
        )
        new_experts = dataclasses.replace(
            layer.feed_forward.routed_experts, token_dispatcher=new_dispatcher
        )
        new_moe = dataclasses.replace(layer.feed_forward, routed_experts=new_experts)
        new_layers.append(dataclasses.replace(layer, feed_forward=new_moe))

    updated = dataclasses.replace(model_spec, layers=new_layers)
    if comm_backend != "standard":
        validate_expert_dispatchers(updated, comm_backend, ep=ep, tp=tp, capacity=num_max_tokens_per_rank)
    return updated


def _is_hf_path(path: str | None) -> bool:
    """Is hf path."""
    if not path:
        return False

    p = Path(path)
    if not p.exists():
        return not path.endswith(".distcp")

    if p.is_dir():
        files = list(p.iterdir())
        file_names = {f.name for f in files}
        if "model.safetensors" in file_names:
            return True
        if "model.safetensors.index.json" in file_names:
            return True
        if "config.json" in file_names:
            return True
        if any(f.suffix == ".distcp" for f in files):
            return False

    return False
