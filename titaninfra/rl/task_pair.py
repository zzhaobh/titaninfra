"""Validate supported RL task pairings and fingerprint their ordered inputs."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from titaninfra.rl.config import RLConfig


class ToolTaskPair(BaseModel):
    """Binding published by a trusted two-turn dataset module and verified at resolution."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset: str
    factory: str
    rubric: str
    tool: Literal["calculator", "search"]
    dataset_seed: int


_GEOMETRY = "titaninfra.rl.datasets.geometry3k:tasks"
_GRID = "titaninfra.rl.gym:image_qa_dataset"
_IMAGE_FACTORY = "titaninfra.rl.gym:make_image_qa_environment"
_IMAGE_REWARDS = {
    _GEOMETRY: "titaninfra.rl.rubrics.geometry3k:geometry3k_reward",
    _GRID: "titaninfra.rl.gym:image_qa_reward",
}


def _validate_geometry(config: RLConfig) -> None:
    env = config.environment
    kwargs = env.dataset_kwargs
    path = kwargs.get("path")
    limit = kwargs.get("max_samples")
    if (
        not isinstance(path, str)
        or not path.strip()
        or kwargs.get("split") != "train"
        or kwargs.keys() - {"path", "split", "max_samples"}
        or ("max_samples" in kwargs and (type(limit) is not int or limit < 1))
    ):
        raise ValueError("Geometry3K task pair requires a local path, train split and optional positive max_samples")
    evaluation = config.evaluation
    if evaluation and (
        evaluation.dataset != _GEOMETRY or evaluation.dataset_kwargs != {"path": path, "split": "validation"}
    ):
        raise ValueError("Geometry3K task pair requires validation from the training snapshot")


def validate_task_pair(config: RLConfig) -> None:
    """Check config-only constraints before importing a dataset or opening its files."""
    env = config.environment
    factory = getattr(env, "factory", None)
    reward = getattr(config.rubric, "fn", None)
    pair = config.task_pair
    if env.dataset in _IMAGE_REWARDS:
        if (
            pair
            or factory != _IMAGE_FACTORY
            or reward != _IMAGE_REWARDS[env.dataset]
            or (env.dataset == _GEOMETRY and env.max_turns != 1)
            or not config.generator.image_inputs
        ):
            raise ValueError("image task pair requires the matching factory, turn budget, input mode and rubric")
        if env.dataset == _GEOMETRY:
            _validate_geometry(config)
        else:
            count = env.dataset_kwargs.get("count", 64)
            if env.dataset_kwargs.keys() - {"count"} or type(count) is not int or count < 1:
                raise ValueError("grid task pair accepts only a positive integer count")
    elif pair is not None:
        if (
            (env.dataset, factory, reward) != (pair.dataset, pair.factory, pair.rubric)
            or env.dataset_kwargs
            or env.max_turns != 2
            or env.dataset_mode != "fixed_batch"
            or config.generator.image_inputs
        ):
            raise ValueError(
                "tool task pair requires its declared dataset, factory and rubric in two-turn fixed_batch mode"
            )
    elif (
        isinstance(env.dataset, str)
        and env.dataset.startswith("examples.rl.")
        and env.dataset.endswith((":gsm8k_tool_dataset", ":search_qa_dataset"))
    ):
        # A serialized example must not become an unchecked custom recipe by dropping its binding.
        raise ValueError("missing task pair declaration for the tool dataset")
    elif reward == _IMAGE_REWARDS[_GEOMETRY]:
        raise ValueError("image task pair rubric does not match the dataset")


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class TaskPairManifest:
    """Content identity excludes snapshot mounts, endpoints and output locations."""

    content: dict[str, Any]

    @property
    def digest(self) -> str:
        return _digest(self.content)


def _geometry_content(config: RLConfig) -> dict:
    from titaninfra.rl.datasets.geometry3k import audit

    kwargs = config.environment.dataset_kwargs
    manifest = audit(kwargs["path"])
    ids = manifest.pop("sample_ids")
    limit = kwargs.get("max_samples")
    if limit and limit > len(ids["train"]):
        raise ValueError("Geometry3K task pair exceeds available training samples")
    manifest.update(split="train", sample_ids=ids["train"][:limit])
    if config.evaluation:
        evaluation = config.evaluation.model_dump(mode="json", exclude={"dataset_kwargs"})
        evaluation.update(split="validation", sample_ids=ids["validation"][: config.evaluation.sample_count])
        manifest["evaluation"] = evaluation
    return manifest


def _sample_content(config: RLConfig) -> dict:
    from titaninfra.rl.trainer import _resolve_dataset_iterator

    env = config.environment
    samples = list(_resolve_dataset_iterator(env.dataset, env.dataset_kwargs))
    ids = [s.sample_id for s in samples]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("task pair requires nonempty, unique sample IDs")
    content = {
        "sample_ids": ids,
        "exclusions": [],
        "samples_sha256": _digest([(s.sample_id, s.messages, s.metadata) for s in samples]),
    }
    if config.task_pair:
        first = samples[0].metadata
        content.update({key: first[key] for key in ("source", "revision", "split")})
        content["dataset_seed"] = config.task_pair.dataset_seed
        name = config.task_pair.tool
        key = "expression" if name == "calculator" else "query"
        content["tool"] = {"name": name, "arguments": {key: "string"}}
    else:
        content.update(split="generated", revision=content["samples_sha256"])
    return content


def _versions() -> dict:
    versions = {}
    for name in ("torch", "torchtitan", "torchmonarch", "vllm", "transformers", "math-verify"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def uses_task_pair_binding(config: RLConfig) -> bool:
    return config.environment.dataset in _IMAGE_REWARDS or config.task_pair is not None


def resolve_task_pair(
    config: RLConfig, *, runtime_identity: Mapping[str, Any] | None = None
) -> TaskPairManifest | None:
    """Resolve the same trusted callables and inputs on each participant, once at startup."""
    validate_task_pair(config)
    env = config.environment
    if not uses_task_pair_binding(config):
        return None

    from titaninfra.rl.runtime.monarch import _resolve_trusted_path
    from titaninfra.rl.vision import SPECS

    paths = {"dataset": env.dataset, "factory": env.factory, "rubric": config.rubric.fn}
    sources = {}
    for role, path in paths.items():
        target = _resolve_trusted_path(path, what=role)
        if not callable(target):
            raise ValueError(f"task pair {role} must be callable")
        module = inspect.getmodule(target)
        if role == "dataset" and config.task_pair and getattr(module, "TASK_PAIR", None) != config.task_pair:
            raise ValueError("task pair differs from trusted dataset declaration")
        sources[role] = hashlib.sha256(inspect.getsource(module).encode()).hexdigest()
    content = _geometry_content(config) if env.dataset == _GEOMETRY else _sample_content(config)
    content.update(
        **paths,
        source_sha256=sources,
        dataset_mode=env.dataset_mode,
        max_turns=env.max_turns,
        prompts_per_step=config.algorithm.num_prompts_per_step,
        rollout=config.rollout.model_dump(mode="json"),
        model=config.model.name,
        renderer=config.renderer.model_dump(mode="json"),
        processor=asdict(SPECS[config.renderer.family]) if config.generator.image_inputs else None,
        versions=_versions(),
        runtime_identity=dict(runtime_identity or {}),
    )
    return TaskPairManifest(content)


def verify_task_pair(
    config: RLConfig, expected_digest: str | None, *, runtime_identity: Mapping[str, Any] | None = None
) -> None:
    """Fail before use if local task resolution differs from the controller."""
    pair = resolve_task_pair(config, runtime_identity=runtime_identity)
    actual = pair.digest if pair else None
    if actual != expected_digest:
        raise ValueError(f"task pair digest mismatch: expected {expected_digest}, got {actual}")


@dataclass(frozen=True)
class _Asset:
    name: str
    stamp: tuple[int, ...]
    sha256: str


def _assets(root: Path, cached: tuple[_Asset, ...] = ()) -> tuple[_Asset, ...]:
    """Reuse a controller hash only for the very same, unchanged local file."""
    previous = {asset.name: asset for asset in cached}
    paths = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix in {".json", ".model", ".safetensors", ".py", ".jinja", ".txt", ".tiktoken"}
    )
    names = {path.name for path in paths}
    if "config.json" not in names or not any(name.endswith(".safetensors") for name in names):
        raise ValueError("task pair requires a local model config and weight snapshot")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or not shards <= names:
            raise ValueError("task pair model index contains missing or invalid shards")

    def stamp(path: Path) -> tuple[int, ...]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def inspect_asset(path: Path) -> _Asset:
        before = stamp(path)
        old = previous.get(path.name)
        if old and old.stamp == before:
            return old
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if before != stamp(path):
            raise ValueError(f"task pair asset changed while hashing {path.name}")
        return _Asset(path.name, before, digest)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(pool.map(inspect_asset, paths))


def _runtime_identity(config: RLConfig, assets: tuple[_Asset, ...]) -> dict:
    resources = {"trainer_gpus", "generator_gpus", "colocate_generators", "rollout_workers"}
    if config.resources.global_rollout_pool:
        resources.update({"global_rollout_pool", "max_concurrent_rollouts", "max_concurrent_rollout_groups"})
    return {
        "asset_sha256": {asset.name: asset.sha256 for asset in assets},
        "model": config.model.model_dump(mode="json"),
        **({"balance_packed_rows": True} if config.balance_packed_rows else {}),
        **({"deterministic_training": True} if config.deterministic_training else {}),
        "algorithm": config.algorithm.model_dump(mode="json"),
        "optimization": config.train.model_dump(
            mode="json",
            include={
                "seed",
                "lr",
                "optimizer_name",
                "optimizer_implementation",
                "optimizer_state_dtype",
                "muon_ns_inductor_deterministic",
                "beta1",
                "beta2",
                "eps",
                "weight_decay",
                "freeze_params",
                "vision_training",
                "seq_len",
                "warmup_steps",
                "global_batch_size",
                "local_batch_size",
                "max_grad_norm",
                "min_lr_ratio",
                "shuffle_seed",
                "decay_ratio",
                "layer_lr_overrides",
                "lr_decay_type",
            },
        ),
        "resources": config.resources.model_dump(mode="json", include=resources),
        "generator": config.generator.model_dump(
            mode="json",
            exclude={
                "base_url",
                "policy_version",
                "expected_weight_version",
                "request_timeout_seconds",
                "weight_request_timeout_seconds",
            },
        ),
        "schedule": config.schedule.mode,
        "transfer_dtype": config.weights.transfer_dtype,
        **config.weights.model_dump(mode="json", include={"match_inkling2_hf_export_dtypes"}),
        **config.model_dump(mode="json", include={"max_num_documents"}, exclude_none=True),
    }


@dataclass(frozen=True)
class TaskPairBinding:
    """A portable digest and a local stat cache, carried through actor spawn."""

    config: RLConfig
    path: str
    digest: str
    assets: tuple[_Asset, ...]

    def verify(self, config: RLConfig | None = None, path: str | None = None) -> str:
        recipe = self.config if config is None else config
        identity = _runtime_identity(recipe, _assets(Path(path or self.path), self.assets))
        verify_task_pair(recipe, self.digest, runtime_identity=identity)
        return self.digest


def bind_task_pair(config: RLConfig, hf_path: str, attempt_root: Path | None = None) -> TaskPairBinding | None:
    """Resolve known inputs before allocating actors. Custom recipes retain their existing contract."""
    validate_task_pair(config)
    if not uses_task_pair_binding(config):
        return None
    assets = _assets(Path(hf_path))
    manifest = resolve_task_pair(config, runtime_identity=_runtime_identity(config, assets))
    if manifest is None:
        raise ValueError("task pair resolution returned no identity")
    if attempt_root is not None:
        record = {"digest": manifest.digest, "content": manifest.content}
        (attempt_root / "task_pair.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return TaskPairBinding(config, hf_path, manifest.digest, assets)
