"""Unified training entry point for Pretrain, SFT, and RL."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from titaninfra.config import ModelConfig, StreamConfig, TrainConfig

if TYPE_CHECKING:
    from titaninfra.planning.plan import Candidate


@dataclass
class TrainResult:
    """Result returned after a training run finishes."""

    stage: str
    ckpt_dir: str | None
    steps: int
    model_name: str

    def __repr__(self) -> str:
        return (
            f"TrainResult(stage={self.stage!r}, "
            f"model={self.model_name!r}, "
            f"steps={self.steps}, "
            f"ckpt_dir={self.ckpt_dir!r})"
        )


def _validate_training_request(model: ModelConfig, train: TrainConfig) -> None:
    """Reject invalid requests before looking up the allocation or opening any bundle."""
    if not isinstance(train, TrainConfig):
        raise TypeError(
            f"无法从 train 类型 {type(train).__name__} 推断引擎，"
            "请使用 TrainConfig（pretrain/SFT/CPT）"
        )

    if train.receives_rollouts:
        raise ValueError("Trainer needs an ordinary TrainConfig. Pass the full RLConfig to RLTrainer.")
    # Nested assignments can change loader/optimizer compatibility after construction.
    TrainConfig.model_validate(train.model_copy(deep=True))
    from titaninfra.config._dist_muon import validate_muon_layout

    validate_muon_layout(train, model)


def _bind_training_plan(model: ModelConfig, train: TrainConfig) -> "tuple[Candidate, str] | None":
    """Bind the requested recipe before any stream metadata is replaced."""
    from titaninfra.planning.admission import bind_report
    from titaninfra.utils.distributed import worker_world_size

    return bind_report(model=model, train=train, world_size=worker_world_size())


def _build_training_inputs(
    train: TrainConfig, streams: list[StreamConfig]
) -> tuple[TrainConfig, list[StreamConfig]]:
    """Resolve training and validation bundles without editing the caller's recipe."""
    from titaninfra.engine.grain import bind_bundle

    bound = [bind_bundle(stream) for stream in streams]
    if train.val_streams:
        train = train.model_copy(update={"val_streams": [bind_bundle(stream) for stream in train.val_streams]})
    return train, bound


def _validate_training_inputs(model: ModelConfig, train: TrainConfig, streams: list[StreamConfig]) -> None:
    """Validate the actual stream mix and the requested optimizer precision."""
    from titaninfra.config.data import validate_scheduling_combination, validate_streams_mixing_mode

    validate_streams_mixing_mode(streams)
    validate_scheduling_combination(streams, train)
    train.validate_optimizer_precision(model.param_dtype)


def Trainer(
    model: ModelConfig,
    train: TrainConfig,
    streams: list[StreamConfig],
    *,
    hf_ckpt_path: str | None = None,
    task_name: str | None = None,
    _batch_validator: Callable | None = None,
) -> TrainResult:
    """Run Pretrain, SFT, or CPT using the TorchTitan-backed engine.

    Args:
        model: Model architecture and parallel strategy.
        train: Optimizer, scheduler, checkpoint, and runtime configuration.
        streams: Text and/or message streams for the loader selected by train.data_loading.
        hf_ckpt_path: Optional Hugging Face or DCP checkpoint path.
        task_name: Optional output-directory suffix.

    Returns:
        TrainResult describing the completed run.
    """
    _validate_training_request(model, train)
    resolved_task_name = task_name or train.task_name
    binding = _bind_training_plan(model, train)

    from titaninfra.compile_cache.launch import training_cache

    with training_cache(model, train):
        train, streams = _build_training_inputs(train, streams)
        _validate_training_inputs(model, train, streams)

        from titaninfra.engine.pretrain import run_train

        return run_train(
            model,
            train,
            streams,
            hf_ckpt_path,
            resolved_task_name,
            _batch_validator=_batch_validator,
            **({"_binding": binding} if binding is not None else {}),
        )
