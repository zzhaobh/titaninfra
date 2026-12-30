"""Convert between TorchTitan DCP and Hugging Face safetensors checkpoints.

to_hf exports DCP to HF; from_hf imports HF weights into DCP. Model registry
and state-dict adapters define weight mappings, while DCP storage readers and
writers handle serialization."""

import json
import logging
import tempfile
from pathlib import Path

from titaninfra.recipes.action.assets import bind_override, copy_override, read_override

logger = logging.getLogger(__name__)


def _check_output(output: Path, *inputs: Path) -> Path:
    dest = output.resolve()
    for path in inputs:
        source = path.resolve()
        if dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError(f"Checkpoint output overlaps input: {output} and {path}")
    if output.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError(f"Checkpoint output must be a new or empty directory: {output}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _verify_hf(path: Path, expected: dict) -> None:
    from safetensors import safe_open

    index = path / "model.safetensors.index.json"
    files = (
        json.loads(index.read_bytes())["weight_map"] if index.exists() else dict.fromkeys(expected, "model.safetensors")
    )
    if files.keys() != expected.keys() or set(files.values()) != {p.name for p in path.glob("*.safetensors")}:
        raise ValueError("HF index coverage mismatch")
    missing = set(expected)
    for filename in set(files.values()):
        with safe_open(path / filename, framework="pt") as shard:
            for key in shard.keys():
                if files.get(key) != filename:
                    raise ValueError(f"Unexpected tensor or wrong shard: {key}")
                tensor = shard.get_tensor(key)
                if tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype:
                    raise ValueError(f"Wrong shape or dtype for {key}")
                missing.remove(key)
    if missing:
        raise ValueError(f"Missing tensor in HF storage: {min(missing)}")


def _conversion_model(family: str, flavor: str, assets_path: str, *, dcp_path: str | None = None):
    import torch
    import torch.distributed.checkpoint as dcp
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models import load_family_module, load_model_spec

    module = load_family_module(family)
    spec = load_model_spec(family, flavor, parallelism=ParallelismConfig())
    config = getattr(spec, "model", spec)
    bind_override(config, family, assets_path)
    # DCP selects only requested keys. Inspect the source before building that
    # selection so conversion cannot silently discard trained prediction layers.
    hf = dcp_path is None
    mtp_enabled = False
    source_adapter = None
    if detect := getattr(module, "has_mtp_weights", None):
        if hf:
            # Inspect the logical keys that DCP will load. Physical shards can
            # include packing and scale tensors consumed by the family reader.
            owner = getattr(config, "_owner", None)
            adapter_cls = getattr(owner, "state_dict_adapter_cls", None) or getattr(spec, "state_dict_adapter", None)
            if adapter_cls is None:
                raise RuntimeError(f"模型 {family}/{flavor} 无法在加载前验证预测层权重。")
            source_adapter = adapter_cls(config, assets_path)
            reader = source_adapter.get_hf_storage_reader(assets_path, from_quantized=False)
        else:
            reader = dcp.FileSystemReader(dcp_path)
        source_keys = reader.read_metadata().state_dict_metadata.keys()
        mtp_enabled = detect(config, source_keys, hf=hf)
        if mtp_enabled:
            config = module.enable_mtp(config, flavor=flavor)
            source_adapter = None
    adapter = getattr(getattr(config, "_owner", None), "state_dict_adapter_cls", None)
    if validate := getattr(adapter, "validate_hf_assets", None):
        validate(config, Path(assets_path))
    with torch.device("cpu"):
        model = config.build()
    adapter_cls = getattr(model, "state_dict_adapter_cls", None) or getattr(spec, "state_dict_adapter", None)
    if adapter_cls is None:
        raise RuntimeError(f"模型 {family}/{flavor} 的 state_dict_adapter 为 None，无法转换。")
    adapter = source_adapter if source_adapter is not None else adapter_cls(config, assets_path)
    state = model.state_dict()
    if hf:
        state = adapter.to_hf(state)
    if mtp_enabled:
        if detect(config, source_keys - state.keys(), hf=hf):
            raise ValueError("Unexpected MTP tensors in checkpoint")
        if detect(config, state.keys() - source_keys, hf=hf):
            raise ValueError("Missing MTP tensors in checkpoint")
    return model, adapter, state


def to_hf(
    dcp_path: str,
    output_path: str,
    model_name: str,
    hf_assets_path: str | None = None,
    export_dtype: str = "float16",
    max_shard_size: str | int | None = "5GB",
) -> str:
    """Convert a DCP checkpoint to Hugging Face safetensors on CPU.

    A checkpoint with a vocabulary override carries its own tokenizer and config.
    For other checkpoints hf_assets_path supplies those assets and index mapping.
    export_dtype and max_shard_size control output precision and sharding.
    Returns output_path."""
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import HuggingFaceStorageWriter
    from torchtitan.components.checkpointer import export_state_dict
    from torchtitan.config import TORCH_DTYPE_MAP

    family, flavor = _parse_model_name(model_name)

    # The committed tokenizer is authoritative even if the base model has the same size.
    plan = read_override(dcp_path, family)
    if plan is not None:
        if (Path(dcp_path) / "READY").is_file():
            from titaninfra.checkpointing.grain import verify

            verify(Path(dcp_path))
        if hf_assets_path and read_override(hf_assets_path, family) != plan:
            raise ValueError("HF assets conflict with the checkpoint vocabulary override")
        hf_assets_path = dcp_path
    elif read_override(hf_assets_path, family):
        raise ValueError("cannot attach a vocabulary override to an unversioned checkpoint")

    # Validate required HF assets before conversion.
    if hf_assets_path is None:
        raise ValueError(
            "hf_assets_path 必须提供，用于获取 tokenizer、config.json 和 "
            "model.safetensors.index.json 映射文件。\n"
            "示例：hf_assets_path='/path/to/Qwen3-30B-A3B-Base'"
        )

    hf_assets_path_obj = Path(hf_assets_path)
    if not hf_assets_path_obj.exists():
        raise FileNotFoundError(f"hf_assets_path 不存在: {hf_assets_path}")

    output_path_obj = Path(output_path)
    dest = _check_output(output_path_obj, Path(dcp_path), hf_assets_path_obj)

    logger.info(
        f"转换 DCP → HF：{dcp_path} → {output_path_obj}\n"
        f"  模型：{model_name}\n"
        f"  精度：{export_dtype}\n"
        f"  HF assets：{hf_assets_path}"
    )

    model, sd_adapter, state_dict = _conversion_model(family, flavor, str(hf_assets_path_obj), dcp_path=dcp_path)
    logger.info(f"加载 DCP checkpoint: {dcp_path}")
    try:
        dcp.load(state_dict, checkpoint_id=str(dcp_path))
    except Exception as e:
        raise RuntimeError(
            f"加载 DCP checkpoint 失败: {dcp_path}\n"
            f"请检查 checkpoint 路径是否存在且格式完整（.distcp 目录应包含 __0_0.distcp 等文件）。\n"
            f"原始错误: {e}"
        ) from e

    logger.info("转换 state dict 格式 (TT → HF)...")
    target_dtype = TORCH_DTYPE_MAP[export_dtype]
    if target_dtype != torch.float32:
        # Preserve native FP32 parameters and persistent buffers such as router corrections.
        exported = export_state_dict(state_dict, dtype=target_dtype, model_parts=[model])
        for name, _ in model.named_buffers():
            if name in state_dict:
                exported[name] = state_dict[name]
        state_dict = exported
    hf_state_dict = sd_adapter.to_hf(state_dict)
    adapter_mapping = sd_adapter.fqn_to_index_mapping
    fqn_mapping = None
    if adapter_mapping and all(key in adapter_mapping for key in hf_state_dict):
        used = sorted({int(adapter_mapping[key]) for key in hf_state_dict})
        remap = {old: new for new, old in enumerate(used, start=1)}
        fqn_mapping = {key: remap[int(adapter_mapping[key])] for key in hf_state_dict}
    if fqn_mapping is None and max_shard_size is not None:
        shard_bytes = _parse_size(max_shard_size)
        fqn_mapping = _auto_shard_mapping(hf_state_dict, max_shard_bytes=shard_bytes)
        n_shards = max(fqn_mapping.values())
        logger.info(f"自动分片：{n_shards} 个 shard（每个 ≤{max_shard_size}）")

    logger.info(f"保存 HF checkpoint: {output_path_obj}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        work = Path(staging) / "work"
        work.mkdir()
        storage_writer = HuggingFaceStorageWriter(
            path=str(work),
            save_distributed=True,
            fqn_to_index_mapping=fqn_mapping,
            enable_consolidation=True,
            thread_count_consolidation=5,
        )
        dcp.save(hf_state_dict, storage_writer=storage_writer)
        ready = Path(staging) / "model"
        ready.mkdir()
        for file in work.glob("*.safetensors*"):
            if file.is_file():
                file.rename(ready / file.name)
        if plan is not None:
            from titaninfra.recipes.action.portable import export_encoder

            copy_override(hf_assets_path_obj, ready, plan)
            export_encoder(ready, plan)
        else:
            _copy_hf_assets(hf_assets_path_obj, ready)
        if finalize := getattr(sd_adapter, "finalize_hf_export", None):
            finalize(ready)
        _verify_hf(ready, hf_state_dict)
        ready.rename(dest)

    logger.info(f"✅ 转换完成：{output_path_obj}")
    return str(output_path_obj)


def from_hf(
    hf_path: str,
    output_path: str,
    model_name: str,
) -> str:
    """Convert Hugging Face safetensors into a DCP checkpoint.

    The model is built on CPU, its adapter maps weights to TorchTitan layout,
    and the result is saved to output_path."""
    import torch.distributed.checkpoint as dcp

    family, flavor = _parse_model_name(model_name)
    output_path_obj = Path(output_path)
    dest = _check_output(output_path_obj, Path(hf_path))
    logger.info(f"转换 HF → DCP：{hf_path} → {output_path_obj}（模型：{model_name}）")
    model, sd_adapter, hf_state_dict = _conversion_model(family, flavor, str(hf_path))
    reader = sd_adapter.get_hf_storage_reader(str(hf_path), from_quantized=False)
    logger.info(f"加载 HF checkpoint: {hf_path}")
    try:
        dcp.load(hf_state_dict, storage_reader=reader)
    except Exception as e:
        raise RuntimeError(
            f"加载 HF checkpoint 失败: {hf_path}\n"
            f"请检查路径是否包含 model.safetensors 或 model-*.safetensors 文件。\n"
            f"原始错误: {e}"
        ) from e

    logger.info("转换 state dict 格式 (HF → TT)...")
    state_dict = sd_adapter.from_hf(hf_state_dict)
    logger.info(f"保存 DCP checkpoint: {output_path_obj}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        ready = Path(staging) / "model"
        dcp.save(state_dict, checkpoint_id=str(ready))
        copy_override(hf_path, ready, read_override(hf_path, family))
        metadata = dcp.FileSystemReader(ready).read_metadata()
        stored_keys = {index.fqn for index in metadata.storage_data}
        if metadata.state_dict_metadata.keys() != state_dict.keys() or stored_keys != state_dict.keys():
            raise ValueError("DCP checkpoint coverage mismatch")
        for key, tensor in state_dict.items():
            entry = metadata.state_dict_metadata[key]
            if entry.size != tensor.shape or entry.properties.dtype != tensor.dtype:
                raise ValueError(f"Wrong shape or dtype for {key}")
        for item in metadata.storage_data.values():
            if (ready / item.relative_path).stat().st_size < item.offset + item.length:
                raise ValueError(f"Truncated DCP shard: {item.relative_path}")
        ready.rename(dest)

    logger.info(f"✅ 转换完成：{output_path_obj}")
    return str(output_path_obj)


def _parse_model_name(model_name: str) -> tuple[str, str]:
    """Split a model name into (family, flavor), requiring family/flavor form."""
    if "/" not in model_name:
        raise ValueError(
            f"model_name 格式错误：{model_name!r}。应为 'family/flavor' 格式，如 'qwen3/8B' 或 'qwen3/30B-A3B'"
        )
    family, flavor = model_name.split("/", 1)
    return family, flavor


def _parse_size(size: str | int) -> int:
    """Parse human-readable size string ("5GB", "500MB") to bytes."""
    if isinstance(size, int):
        return size
    s = size.strip().upper()
    if s.endswith("GB"):
        return int(float(s[:-2]) * 1024**3)
    if s.endswith("MB"):
        return int(float(s[:-2]) * 1024**2)
    if s.endswith("KB"):
        return int(float(s[:-2]) * 1024)
    return int(s)


def _auto_shard_mapping(state_dict: dict, max_shard_bytes: int = 5 * 1024**3) -> dict[str, int]:
    """Assign each weight to a shard index based on cumulative size (≤max_shard_bytes per shard)."""
    mapping: dict[str, int] = {}
    current_shard = 1
    current_bytes = 0
    for key, tensor in state_dict.items():
        nbytes = tensor.numel() * tensor.element_size()
        if current_bytes > 0 and current_bytes + nbytes > max_shard_bytes:
            current_shard += 1
            current_bytes = 0
        mapping[key] = current_shard
        current_bytes += nbytes
    return mapping


def _copy_hf_assets(hf_assets_path: Path, output_path: Path) -> None:
    """Copy available tokenizer and config assets to the export directory."""
    import shutil

    asset_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "tiktoken/tokenizer.model",
    ]

    copied = []
    for filename in asset_files:
        src = hf_assets_path / filename
        if src.exists():
            dst = output_path / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(filename)

    if copied:
        logger.info(f"复制 HF assets 文件: {', '.join(copied)}")
    else:
        logger.warning(f"未找到任何 HF assets 文件在 {hf_assets_path}。输出目录可能缺少 tokenizer 配置。")
