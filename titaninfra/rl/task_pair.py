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
from typing import TYPE_CHECKING, Any

import titaninfra.config.task_pair as task_pair
from titaninfra.config import DistMuonConfig, MuonAdamWConfig
from titaninfra.config._dist_muon import muon_recipe, resolve_dist_muon
from titaninfra.config._gpu_manifest import _LEGACY_DEDICATED_MEMORY
from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, RLConfig, TrainConfig
    from titaninfra.config._dist_muon import ResolvedDistMuon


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
    from titaninfra.rl.datasets.geometry3k import audit, split_audit

    kwargs = config.environment.dataset_kwargs
    if config.environment.dataset in (task_pair.GEOMETRY_SPLIT_DATASET_PATH, task_pair.GEOMETRY_BASE_DATASET_PATH):
        manifest = split_audit(path=kwargs["path"], train_ids=kwargs.get("train_ids"))
    else:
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


def resolve_task_pair(
    config: RLConfig, *, runtime_identity: Mapping[str, Any] | None = None
) -> TaskPairManifest | None:
    """Resolve the same trusted callables and inputs on each participant, once at startup."""
    task_pair.validate_task_pair(config)
    env = config.environment
    if not task_pair.uses_task_pair_binding(config):
        return None

    if config.mtp is not None and not config.mtp.detached:
        # A function environment can stream an unbounded dataset. Bind its
        # declaration without constructing it or advancing its input cursor.
        return TaskPairManifest({
            "model": config.model.name,
            "mtp": config.mtp.model_dump(mode="json"),
            "renderer": config.renderer.model_dump(mode="json"),
            "rollout": config.rollout.model_dump(mode="json"),
            "function_recipe_sha256": _digest(config.model_dump(mode="json", include={"environment", "rubric"})),
            "versions": _versions(),
            "runtime_identity": dict(runtime_identity or {}),
        })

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
    if env.dataset == task_pair.GEOMETRY_BASE_DATASET_PATH:
        from titaninfra.rl.datasets import geometry3k
        from titaninfra.rl.environments import inkling_base

        for role, module in (("split_reader", geometry3k), ("base_renderer", inkling_base)):
            sources[role] = hashlib.sha256(inspect.getsource(module).encode()).hexdigest()
    content = _geometry_content(config) if env.dataset in task_pair.GEOMETRY_READERS else _sample_content(config)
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


def _assets(root: Path, cached: tuple[_Asset, ...] = (), *, mini_base: bool = False) -> tuple[_Asset, ...]:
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

    if mini_base:
        from titaninfra.rl.weights.inkling_base import verified_assets, verified_fixed_actions, verified_receipt_sha256

        before = {path.name: stamp(path) for path in paths}
        verified = verified_assets(root)
        if not names <= verified.keys() or any(stamp(path) != before[path.name] for path in paths):
            raise ValueError("Mini Base assets changed during task binding")
        # Include the verified export receipt, even when the underlying HF shards are identical.
        origin = (_Asset("../receipt.json", (), verified_receipt_sha256(root)),)
        if (fixed := verified_fixed_actions(root)) is not None:
            origin += (_Asset("../fixed-actions", (), fixed.sha256),)
        return tuple(_Asset(name, before[name], verified[name]) for name in sorted(names)) + origin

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


def _require_legacy_k3(train: TrainConfig) -> None:
    """Only the old standalone K3 reader lacks a model and a resolved layout."""
    optimizer = train.optimizer
    if (
        not isinstance(optimizer, DistMuonConfig) or train.receives_rollouts or train.uses_grain
        or optimizer.has_matrix_threshold or optimizer.dist_muon_ns_backend != "torchtitan"
    ):
        raise ValueError("DistMuon identity requires the model to resolve its layout and backend")


def _optimization_identity(train: TrainConfig, model: ModelConfig | None = None) -> dict:
    resolved = None
    if isinstance(train.optimizer, DistMuonConfig):
        if model is not None:
            resolved = resolve_dist_muon(train, model)
        else:
            _require_legacy_k3(train)
    return _optimization_fields(train, resolved)


def _optimization_fields(train: TrainConfig, resolved: ResolvedDistMuon | None) -> dict:
    """Bind active optimizer choices while preserving fixed-warmup AdamW digests.

    Older checkpoints cannot attest a warmup ratio, Muon recipe or rule order.
    Resume those runs with their original revision or use a fresh checkpoint root.
    """
    from titaninfra.config.optimizer import _MUON_REQUIRED_FIELDS
    from titaninfra.config.train import resolve_warmup_steps

    optimizer = train.optimizer
    scheduler = train.scheduler
    # The task-pair digest is over the existing flat wire format, even for
    # newly typed recipes. Preserve omissions and the original field names.
    optimization = train.model_dump(
        mode="json",
        include={
            "seed", "freeze_params", "vision_training", "seq_len", "global_batch_size",
            "local_batch_size", "max_grad_norm", "shuffle_seed",
        },
    )
    optimization.update(
        optimizer_name=optimizer.name,
        optimizer_implementation=optimizer.implementation,
        optimizer_state_dtype=optimizer.state_dtype,
        **optimizer.model_dump(
            mode="json", include={"lr", "beta1", "beta2", "eps", "weight_decay", "layer_lr_overrides"}
        ),
        lr_decay_type=scheduler.name,
        min_lr_ratio=scheduler.min_lr_ratio,
        decay_ratio=scheduler.decay_ratio,
        warmup_steps=resolve_warmup_steps(train, train.steps),
    )
    if isinstance(optimizer, (MuonAdamWConfig, DistMuonConfig)):
        if optimizer.muon_ns_inductor_deterministic is not None:
            optimization["muon_ns_inductor_deterministic"] = optimizer.muon_ns_inductor_deterministic
        if isinstance(optimizer, DistMuonConfig) and (resolved is None or resolved.layout == "mla_kda"):
            # Native K3 fixed the router, precision and RMS policy. Keep its
            # historical digest even when eager execution is now explicit.
            fields = {"muon_lr", "muon_weight_decay", "muon_momentum", "muon_nesterov", "muon_ns_steps"}
            optimization.update(optimizer.model_dump(mode="json", include=fields))
            if resolved is not None and resolved.ns_backend != "torchtitan":
                optimization.update(
                    dist_muon_layout=resolved.layout,
                    dist_muon_ns_backend=resolved.ns_backend,
                    dist_muon_compile_ns=resolved.compile_ns,
                    muon_ns_dtype=optimizer.muon_ns_dtype,
                    steps=train.steps,
                )
        else:
            recipe = muon_recipe(train)
            optimization.update({field: recipe[field] for field in _MUON_REQUIRED_FIELDS})
            if resolved is not None:
                # Loop and Kimi-VL already bind their layout in the outer digest.
                # A general matrix recipe must never inherit either sidecar identity.
                if resolved.layout in MATRIX_DIST_MUON_KEYS:
                    optimization["dist_muon_layout"] = resolved.layout
                optimization.update(
                    steps=train.steps,
                    muon_include_router=resolved.include_router,
                    dist_muon_compile_ns=resolved.compile_ns,
                    dist_muon_ns_backend=resolved.ns_backend,
                )
            elif isinstance(optimizer, MuonAdamWConfig) and optimizer.muon_qk_clip_tau is not None:
                optimization["muon_qk_clip_tau"] = optimizer.muon_qk_clip_tau
    if optimizer.layer_lr_overrides and len(optimizer.layer_lr_overrides) > 1:
        # Canonical JSON sorts mapping keys, but the first matching pattern wins.
        optimization["layer_lr_order"] = list(optimizer.layer_lr_overrides)
    if scheduler.warmup_ratio is not None:
        optimization["warmup_ratio"] = scheduler.warmup_ratio
    return optimization


DIST_MUON_KEYS = ("mini_dist_muon_sha256", "kimi_vl_dist_muon_sha256")


def mini_dist_muon_digest(config: RLConfig) -> str | None:
    """Preserve the existing Mini checkpoint interface."""
    return dist_muon_binding(config).get("mini_dist_muon_sha256")


def dist_muon_binding(config: RLConfig) -> dict[str, str]:
    """Bind the layout, backend and optimization recipe before loading any shards."""
    train = getattr(config, "train", None)
    optimizer = getattr(train, "optimizer", None)
    if not isinstance(optimizer, DistMuonConfig):
        return {}
    if getattr(config, "model", None) is None:
        _require_legacy_k3(train)
        return {}
    from titaninfra.config._dist_muon import KIMI_VL_DIST_MUON_LAYOUT, mini_dist_muon_layout
    from titaninfra.config._pipeline import validate_rl_mesh

    mesh = validate_rl_mesh(config) if train.receives_rollouts else None
    resolved = resolve_dist_muon(train, config.model, dp_shard=mesh["dp_shard"] if mesh else None)
    if resolved.layout == "mla_kda":
        # K3 has no independent RL checkpoint sidecar key.
        return {}
    if resolved.layout in MATRIX_DIST_MUON_KEYS:
        raise ValueError(f"The {resolved.layout} DistMuon layout is Grain-only and cannot restore RL optimizer state.")
    if mesh is None:
        raise ValueError("DistMuon RL checkpoint requires a resolved trainer mesh")
    if resolved.layout == "kimi_vl":
        key = "kimi_vl_dist_muon_sha256"
        layout = KIMI_VL_DIST_MUON_LAYOUT
    elif resolved.layout == "loop":
        key = "mini_dist_muon_sha256"
        layout = mini_dist_muon_layout(mesh["dp_replicate"], mesh["dp_shard"], mesh["ep"])
        if layout is None:
            raise ValueError("Mini DistMuon checkpoint requires a supported full-matrix trainer layout")
    else:
        raise ValueError(f"Missing DistMuon checkpoint binding for layout={resolved.layout!r}")
    digest = _digest(
        {
            "layout": layout,
            "trainer_gpus": config.resources.trainer_gpus,
            "ep_backend": config.model.ep_backend,
            "freeze_router": config.model.freeze_router,
            "param_dtype": config.model.param_dtype,
            "dtype": config.model.dtype,
            "reduce_dtype": config.model.reduce_dtype,
            "optimization": _optimization_fields(train, resolved),
        }
    )
    return {key: digest}


def _runtime_identity(config: RLConfig, assets: tuple[_Asset, ...]) -> dict:
    from titaninfra.config import AsyncConfig, PipelinedConfig

    # Preserve the task-pair wire format across the placement migration.
    # The resolved recipe checksum covers the shared-card budget and device IDs.
    placement = config.resources
    resources = {
        "trainer_gpus": placement.trainer_gpus,
        "generator_gpus": placement.generator_gpus,
        "colocate_generators": placement.is_colocated,
        "rollout_workers": placement.rollout_workers,
    }
    if placement.global_rollout_pool:
        resources.update(
            global_rollout_pool=True,
            max_concurrent_rollouts=placement.max_concurrent_rollouts,
            max_concurrent_rollout_groups=placement.max_concurrent_rollout_groups,
        )

    # The historical generator section contained the dedicated-card budget.
    # On partial overlap the final replica is dedicated. Fully shared runs
    # carried the unused generator default, even with a custom shared budget.
    generator = config.generator_for_replica(placement.generator_gpus - 1).model_dump(
        mode="json",
        exclude={
            "base_url",
            "policy_version",
            "expected_weight_version",
            "request_timeout_seconds",
            "weight_request_timeout_seconds",
        },
    )
    if placement.is_colocated and placement.trainer_gpus == placement.generator_gpus:
        generator["gpu_memory_utilization"] = _LEGACY_DEDICATED_MEMORY
    schedule = config.schedule
    if isinstance(schedule, AsyncConfig):
        schedule_identity = schedule.model_dump(mode="json")
    elif isinstance(schedule, PipelinedConfig):
        schedule_identity = schedule.mode
    else:
        schedule_identity = config.physical_schedule
    model_identity = config.model.model_dump(mode="json")
    if config.model.lora is None:
        # Keep the checkpoint digest of an existing full-training job stable.
        # New manifests and config validation only use the nested schema.
        model_identity.pop("lora", None)
        model_identity.update(
            lora_rank=None,
            lora_alpha=16.0,
            lora_target_modules=None,
            lora_trainable_modules=[],
            lora_expert_adapter_layout="per_expert",
        )
    return {
        "asset_sha256": {asset.name: asset.sha256 for asset in assets},
        "model": model_identity,
        **(
            {"packed_trim_alignment": config.packed_trim_alignment}
            if config.environment.dataset == task_pair.GEOMETRY_BASE_DATASET_PATH
            and config.packed_trim_alignment is not None
            else {}
        ),
        **({"balance_packed_rows": True} if config.balance_packed_rows else {}),
        **({"deterministic_training": True} if config.deterministic_training else {}),
        "algorithm": config.algorithm.model_dump(mode="json"),
        "optimization": _optimization_identity(config.train, config.model),
        "resources": resources,
        "generator": generator,
        "schedule": schedule_identity,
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
        mini_base = recipe.environment.dataset == task_pair.GEOMETRY_BASE_DATASET_PATH
        identity = _runtime_identity(recipe, _assets(Path(path or self.path), self.assets, mini_base=mini_base))
        verify_task_pair(recipe, self.digest, runtime_identity=identity)
        return self.digest


def bind_task_pair(config: RLConfig, hf_path: str, attempt_root: Path | None = None) -> TaskPairBinding | None:
    """Resolve known inputs before allocating actors. Custom recipes retain their existing contract."""
    task_pair.validate_task_pair(config)
    if not task_pair.uses_task_pair_binding(config):
        return None
    assets = _assets(Path(hf_path), mini_base=config.environment.dataset == task_pair.GEOMETRY_BASE_DATASET_PATH)
    manifest = resolve_task_pair(config, runtime_identity=_runtime_identity(config, assets))
    if manifest is None:
        raise ValueError("task pair resolution returned no identity")
    if attempt_root is not None:
        record = {"digest": manifest.digest, "content": manifest.content}
        (attempt_root / "task_pair.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return TaskPairBinding(config, hf_path, manifest.digest, assets)
