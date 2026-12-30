"""Workload identity for native compiler caches, independent of run and checkpoint identity."""

import hashlib
import json
from importlib import metadata
from pathlib import Path

from titaninfra.config import ColocatedGPUConfig, ModelConfig, MTPConfig, RLConfig, TrainConfig
from titaninfra.config._decoder import decoder_shape, rl_worker
from titaninfra.config._execution import resolve_execution
from titaninfra.config._regions import planned_compile_regions
from titaninfra.config.gpu import resolve_generator_slots
from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN

_PACKAGE = Path(__file__).resolve().parents[1]
_TRAINER_SOURCE = (
    "models",
    "kernels",
    "distributed",
    "optimizers",
    "engine",
    "trainer.py",
    "utils/neftune.py",
    "utils/optimizer_utils.py",
    "config/model.py",
    "config/_decoder.py",
    "config/_execution.py",
    "config/_inkling2.py",
    "config/_kernels.py",
    "config/_regions.py",
)
_RL_SOURCE = (
    "config/_rl_numerics.py",
    "rl/algorithms",
    "rl/backends",
    "rl/expert_replay",
    "rl/services",
    "rl/weights",
    "rl/runtime/monarch.py",
    "rl/training.py",
    "rl/trainer.py",
    "rl/numerics.py",
    "rl/vision.py",
    "rl/vision_batcher.py",
)
# Both Qwen3 chat arms use the text exporter. Only a replacement needs the worker bindings.
_QWEN3_EXPORT = "rl/backends/qwen3_weights.py"
_RL_OVERRIDE_FILES = frozenset(
    {
        "rl/backends/vllm/qwen3_swiglu.py",
        "rl/services/generator_kernels.py",
        "rl/services/kernel_binding.py",
    }
)
_MTP_SOURCE = ("speculative/targets.py", "speculative/objective.py")
_DRAFT_SOURCE = ("speculative/anchors.py", "speculative/draft.py", "speculative/dspark.py")


def _revision(
    *, reinforcement: bool, mtp: MTPConfig | None = None, generator_override: bool = False, qwen3_chat: bool = False
) -> str:
    """Fingerprint shipped graph builders and kernels under relocatable package paths.

    Include all local model adapters because they share implementations. External
    factories, third-party binaries and device capabilities need worker checks.
    """
    digest = hashlib.sha256()
    sources = _TRAINER_SOURCE
    if reinforcement:
        sources += _RL_SOURCE
    if mtp is not None:
        sources += _MTP_SOURCE
        if mtp.detached:
            sources += _DRAFT_SOURCE
    for name in sources:
        source = _PACKAGE / name
        files = sorted(source.rglob("*.py")) if source.is_dir() else [source]
        for path in files:
            relative = path.relative_to(_PACKAGE).as_posix()
            if not generator_override and relative in _RL_OVERRIDE_FILES:
                continue
            if relative == _QWEN3_EXPORT and not (qwen3_chat or generator_override):
                continue
            digest.update(relative.encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _encode(values: dict[str, object]) -> str:
    return json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)


_TOPOLOGY = {"dp_shard", "dp_replicate", "tp", "pp", "cp", "ep", "ep_backend", "num_pp_microbatches"}
_TOPOLOGY.update({"enable_sequence_parallel", "context_parallel_load_balancer"})
_TOPOLOGY.update(key for key in ModelConfig.model_fields if key.startswith(("fsdp_", "pp_", "pipeline_parallel_")))
_POLICY = {"compile", "local_compile_regions", "cpu_offload"}
_POLICY.update(key for key in ModelConfig.model_fields if key.startswith("ac_"))
_OPTIMIZER_SCALARS = {
    "lr",
    "muon_lr",
    "layer_lr_overrides",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "muon_weight_decay",
}


def _operators(model: ModelConfig, train: TrainConfig, rl: RLConfig | None) -> dict[str, object]:
    excluded = _TOPOLOGY | _POLICY | {"kernels"}
    if rl is not None:
        # RL records the resolved precision policy below, including quantized compute modes.
        excluded.update({"dtype", "param_dtype", "reduce_dtype"})
    operators: dict[str, object] = {
        "model": model.model_dump(mode="json", exclude=excluded),
        "optimizer": train.optimizer.model_dump(mode="json", exclude=_OPTIMIZER_SCALARS),
        "freeze_params": train.freeze_params,
        "neftune": train.neftune_noise_alpha is not None,
        "chunked_loss": train.chunked_loss,
    }
    mtp = rl.mtp if rl is not None else train.mtp
    if mtp is not None and not mtp.detached:
        operators["mtp"] = {"mtp_scale": mtp.mtp_scale}
    bindings = ()
    if model.kernels.overrides:
        from titaninfra.planning.kernel_overrides import resolve_kernel_overrides

        bindings = resolve_kernel_overrides(model)
        try:
            operators["torchtitan"] = metadata.version("torchtitan")
        except metadata.PackageNotFoundError:
            operators["torchtitan"] = "unavailable"
        operators["kernel_overrides"] = [
            {"role": item.role, "implementation": item.resolved, "paths": item.paths} for item in bindings
        ]
    vision = train.vision_training
    if vision is not None:
        operators["vision"] = {
            "backbone": vision.lr_multiplier_for("backbone", frozen_by_default=rl is not None) is not None,
            "connector": vision.lr_multiplier_for("connector", frozen_by_default=rl is not None) is not None,
        }
    if rl is not None:
        from titaninfra.config._rl_numerics import resolve_numerics

        # Bind graph choices, not per-request sampling inputs or later worker observations.
        resolved = resolve_numerics(rl)
        if model.kernels.overrides or resolved.kernel_overrides:
            # The private pair's provider is a cache input, never proof of worker admission.
            from titaninfra.config._kernels import FUSED_SWIGLU_IMPLEMENTATION
            from titaninfra.rl.backends.vllm.qwen3_swiglu import IMPLEMENTATION, WORKER_CLS
            from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

            generator = GeneratorKernelBinding.from_config(rl)
            if (
                len(bindings) != 1
                or bindings[0].resolved != FUSED_SWIGLU_IMPLEMENTATION
                or resolved.kernel_overrides != (bindings[0].requested,)
                or len(bindings[0].paths) != generator.depth
            ):
                raise ValueError("RL compiler cache requires matching trainer and generator kernels")
            operators["generator_kernel"] = {"worker": WORKER_CLS, "implementation": IMPLEMENTATION}
        operators.update(
            numerics={
                "compute_mode": resolved.compute_mode,
                "compute_dtype": resolved.compute_dtype,
                "master_dtype": resolved.master_dtype,
                "reduction_dtype": resolved.reduction_dtype,
                "residual_dtype": resolved.residual_dtype,
                "residual_add_dtype": resolved.residual_add_dtype,
                "norm_accumulation_dtype": resolved.norm_accumulation_dtype,
                "logits_dtype": resolved.logits_dtype,
                "logprob_dtype": resolved.logprob_dtype,
                "generator_dtype": resolved.generator_dtype,
            },
            algorithm=rl.algorithm.model_dump(
                mode="json",
                exclude={
                    "expert_replay": {"record_artifacts"},
                    "critic": {"lr_multiplier"},
                },
            ),
            renderer=resolved.renderer_family,
            inkling2_pre_w2=rl.inkling2_pre_w2,
            weights={
                "backend": resolved.transfer_backend,
                "transfer_dtype": resolved.transfer_dtype,
                "match_inkling2_hf_export_dtypes": resolved.match_inkling2_hf_export_dtypes,
            },
        )
    return operators


def _shapes(model: ModelConfig, train: TrainConfig, rl: RLConfig | None) -> str:
    geometry = decoder_shape(model)
    shapes: dict[str, object] = {
        "decoder": geometry._asdict() if geometry else None,
        "local_batch_size": train.local_batch_size,
        "global_batch_size": train.global_batch_size,
        "seq_len": train.seq_len,
        "trim_alignment": rl.packed_trim_alignment if rl else train.grain_trim_alignment,
        "loss_chunks": rl.algorithm.num_loss_chunks if rl else train.loss_num_chunks,
    }
    mtp = rl.mtp if rl is not None else train.mtp
    if mtp is not None and mtp.detached:
        shapes["mtp"] = mtp.model_dump(include={"anchors_per_microbatch", "anchors_per_document", "anchor_chunk_size"})
    elif rl is not None:
        shapes["mtp"] = None
    if rl is not None:
        shapes.update(
            max_num_documents=rl.max_num_documents,
            max_turns=rl.environment.max_turns,
            max_context_tokens=getattr(rl.environment, "max_context_tokens", None),
            rollout=rl.rollout.model_dump(include={"max_prompt_tokens", "max_response_tokens"}),
            generator={
                "max_model_len": rl.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN,
                "max_num_seqs": resolve_generator_slots(
                    rl.resources, rl.generator, replicas=rl.resources.generator_gpus
                ),
                "max_num_batched_tokens": rl.generator.max_num_batched_tokens,
            },
            image_budget=rl.renderer.image_budget.model_dump() if rl.renderer.image_budget else None,
            stream_training=rl.stream_training.model_dump() if rl.stream_training else None,
        )
    return _encode(shapes)


def _parallelism(model: ModelConfig, rl: RLConfig | None, world_size: int, role: str) -> str:
    parallelism: dict[str, object] = {
        "world_size": world_size,
        "role": role,
        "trainer": model.model_dump(mode="json", include=_TOPOLOGY),
    }
    if rl is not None:
        resources = rl.resources
        parallelism.update(
            roles=("trainer", "generator"),
            placement=resources.placement,
            explicit_placement=rl.placement.model_dump() if rl.placement is not None else None,
            trainer_gpus=resources.trainer_gpus,
            generator_gpus=resources.generator_gpus,
            allocated_gpus=resources.allocated_gpu_count,
            device_ids=resources.device_ids,
        )
    return _encode(parallelism)


def _compiler(model: ModelConfig, train: TrainConfig, rl: RLConfig | None) -> str:
    execution = resolve_execution(train, model, rl=rl)
    compiler: dict[str, object] = {
        **model.model_dump(mode="json", include=_POLICY),
        "planned_regions": planned_compile_regions(model),
        "accelerator_graph": train.accelerator_graph,
        "planned_graph": "pending" if execution.pending else execution.mode,
        "lazy_preprocessing": execution.preprocess_microbatch_groups_lazily,
        "deterministic_training": train.deterministic_training,
        "use_torchtitan_npu": train.use_torchtitan_npu,
        "torchtitan_overrides": train.torchtitan_overrides,
        "input": "rollout" if rl else train.data_loading,
    }
    if rl is not None:
        compiler.update(
            rl_deterministic_training=rl.deterministic_training,
            deterministic_flex_dynamic=rl.deterministic_flex_dynamic,
            flex_attention_autotune=rl.flex_attention_autotune,
            sleep_mode_offload_cudagraph=(
                rl.resources.sleep_mode_offload_cudagraph if isinstance(rl.resources, ColocatedGPUConfig) else False
            ),
            generator=rl.generator.model_dump(
                include={
                    "enforce_eager",
                    "enable_flashinfer_autotune",
                    "async_scheduling",
                    "image_inputs",
                    "enable_prefix_caching",
                    "inkling2_dspark",
                    "inkling2_single_decode_split",
                    "inkling2_dspark_verify_cap",
                    "inkling2_joint_verification",
                    "inkling2_r3_cache_isolation",
                }
            ),
        )
    return _encode(compiler)


def recipe_profile(
    model: ModelConfig,
    train: TrainConfig,
    *,
    rl: RLConfig | None = None,
    world_size: int,
    role: str,
) -> dict[str, str]:
    """Group compatible restart candidates. Native keys and shape guards still decide every hit.

    A single trusted RL controller owns both trainer and generator workloads.
    Exclude run metadata, data and checkpoint paths, and learning rates.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if role != ("trainer" if rl is None else "rl"):
        raise ValueError("role must be 'trainer' for ordinary training or 'rl' with an RLConfig")
    if rl is not None and (model != rl.model or train != rl.train):
        raise ValueError("model and train must match the bound RLConfig")

    mtp = rl.mtp if rl is not None else train.mtp
    operators = _operators(model, train, rl)
    return {
        "revision": _revision(
            reinforcement=rl is not None,
            mtp=mtp,
            generator_override="generator_kernel" in operators,
            qwen3_chat=rl is not None and rl_worker(model).qwen3_chat,
        ),
        "operators": _encode(operators),
        "shapes": _shapes(model, train, rl),
        "parallelism": _parallelism(model, rl, world_size, role),
        "compiler": _compiler(model, train, rl),
    }
