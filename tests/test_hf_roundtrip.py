"""Validate DCP reloads and independently read back exported Hugging Face shards."""

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)


def _read_hf(root: str) -> dict:
    """Read actual safetensors independently of the adapter and DCP load path."""
    from safetensors import safe_open

    path = Path(root)
    index = path / "model.safetensors.index.json"
    mapping = json.loads(index.read_bytes())["weight_map"] if index.is_file() else None
    files = set(mapping.values()) if mapping is not None else {"model.safetensors"}
    if not files or files != {file.name for file in path.glob("*.safetensors")}:
        raise ValueError("HF shard inventory differs from the index")
    state = {}
    for name in sorted(files):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid HF shard name: {name}")
        with safe_open(path / name, framework="pt", device="cpu") as shard:
            for key in sorted(shard.keys()):
                if key in state or (mapping is not None and mapping.get(key) != name):
                    raise ValueError(f"Duplicate or misplaced HF tensor: {key}")
                state[key] = shard.get_tensor(key)
    if not state or (mapping is not None and state.keys() != mapping.keys()):
        raise ValueError("Empty or incomplete HF checkpoint")
    return state


def run_roundtrip(
    hf_path: str,
    model_name: str,
    work_dir: str | None = None,
    export_dtype: str = "float32",
    check_numerical: bool = True,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict:
    """Run roundtrip."""
    import torch

    errors = []
    result = {
        "success": False,
        "max_abs_diff": float("nan"),
        "num_params": 0,
        "num_mismatched": 0,
        "errors": errors,
    }

    try:
        import torch.distributed.checkpoint as dcp
        from torchtitan.config import TORCH_DTYPE_MAP

        from titaninfra.convert import from_hf, to_hf

        dtype = TORCH_DTYPE_MAP[export_dtype]
    except (ImportError, KeyError) as e:
        errors.append(f"无法初始化 HF 转换：{e}")
        return result

    tmp_dir = None
    if work_dir is None:
        tmp_dir = tempfile.mkdtemp(prefix="titaninfra_roundtrip_")
        work_dir = tmp_dir
    else:
        Path(work_dir).mkdir(parents=True, exist_ok=True)

    dcp_dir = str(Path(work_dir) / "dcp")
    hf_out_dir = str(Path(work_dir) / "hf_out")

    try:
        logger.info(f"[1/3] 导入 HF 权重：{hf_path}")
        from_hf(hf_path, dcp_dir, model_name)
        metadata = dcp.FileSystemReader(dcp_dir).read_metadata()
        result["num_params"] = sum(entry.size.numel() for entry in metadata.state_dict_metadata.values())

        logger.info(f"[2/3] 按 {export_dtype} 导出 HF 权重：{hf_out_dir}")
        to_hf(dcp_dir, hf_out_dir, model_name, hf_assets_path=hf_path, export_dtype=export_dtype)

        if check_numerical:
            logger.info("[3/3] 回读并比较 HF 权重")
            original, exported = _read_hf(hf_path), _read_hf(hf_out_dir)
            # A tied head may be redundant in the source. Only canonicalize a proven alias.
            if original.keys() - exported.keys() == {"lm_head.weight"} and "model.embed_tokens.weight" in original:
                from titaninfra.engine.pretrain import _load_model_spec

                spec = _load_model_spec(*model_name.split("/", 1))
                if getattr(getattr(spec, "model", spec), "enable_weight_tying", False):
                    torch.testing.assert_close(
                        original["lm_head.weight"], original["model.embed_tokens.weight"], rtol=0, atol=0
                    )
                    del original["lm_head.weight"]
            max_diff, num_mismatched = _compare_state_dicts(
                original, exported, atol=atol, rtol=rtol, export_dtype=dtype
            )
            result["max_abs_diff"] = max_diff
            result["num_mismatched"] = num_mismatched

            if num_mismatched > 0:
                errors.append(
                    f"数值不匹配：{num_mismatched} 个 tensor 超出容忍度 "
                    f"(atol={atol}, rtol={rtol})，最大绝对误差={max_diff:.2e}"
                )
            else:
                logger.info(f"   数值验证通过，最大绝对误差：{max_diff:.2e}")

        result["success"] = len(errors) == 0

    except Exception as e:  # noqa: BLE001 - report conversion failures through the CLI result
        errors.append(f"转换过程中出现异常：{type(e).__name__}: {e}")
        logger.debug("HF conversion failed", exc_info=True)

    finally:
        if tmp_dir and Path(tmp_dir).exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return result


def run_roundtrip_random_init(model_name: str, work_dir: str | None = None) -> dict:
    """Run roundtrip random init."""
    import torch

    errors = []
    result = {
        "success": False,
        "max_abs_diff": float("nan"),
        "num_params": 0,
        "num_mismatched": 0,
        "errors": errors,
    }

    if "/" not in model_name:
        errors.append(f"model_name 格式错误：{model_name!r}")
        return result

    family, flavor = model_name.split("/", 1)

    from titaninfra.engine.pretrain import _load_model_spec

    try:
        model_spec = _load_model_spec(family, flavor)
        model_config = getattr(model_spec, "model", model_spec)
    except (ImportError, KeyError, ValueError) as e:
        errors.append(f"加载模型 spec 失败：{e}")
        return result

    tmp_dir = None
    if work_dir is None:
        tmp_dir = tempfile.mkdtemp(prefix="titaninfra_roundtrip_rand_")
        work_dir = tmp_dir
    else:
        Path(work_dir).mkdir(parents=True, exist_ok=True)

    dcp_dir = str(Path(work_dir) / "dcp")

    try:
        import torch.distributed.checkpoint as dcp

        logger.info(f"[随机初始化] 构建模型 {model_name}...")

        with torch.device("cpu"):
            model = model_config.build()
            model.init_states()
        adapter_cls = getattr(model, "state_dict_adapter_cls", None) or getattr(model_spec, "state_dict_adapter", None)
        state_dict = model.state_dict()

        result["num_params"] = sum(
            t.numel() for t in state_dict.values() if isinstance(t, torch.Tensor)
        )
        logger.info(f"   参数总数：{result['num_params']:,}")

        logger.info(f"[随机初始化] 保存 DCP：{dcp_dir}")
        Path(dcp_dir).mkdir(parents=True, exist_ok=False)
        dcp.save(state_dict, checkpoint_id=dcp_dir)

        # DCP fills the complete destination. Keep its tensors independent from the source.
        with torch.device("cpu"):
            model2 = model_config.build()
            model2.init_states()
        state_dict2 = model2.state_dict()
        dcp.load(state_dict2, checkpoint_id=dcp_dir)
        model2.load_state_dict(state_dict2, strict=True)

        max_diff, num_mismatched = _compare_state_dicts(
            state_dict, model2.state_dict(), atol=1e-6, rtol=1e-6
        )
        result["max_abs_diff"] = max_diff
        result["num_mismatched"] = num_mismatched

        if num_mismatched > 0:
            errors.append(
                f"DCP 保存/加载后数值不一致：{num_mismatched} 个 tensor 不匹配"
            )
        else:
            logger.info("   DCP 保存/加载数值验证通过")

        del state_dict2, model2
        if adapter_cls is not None:
            sd_adapter = adapter_cls(model_config, None)
            logger.info("[随机初始化] 测试 state_dict_adapter HF↔DCP 转换...")
            hf_sd = sd_adapter.to_hf(dict(state_dict))
            tt_sd = sd_adapter.from_hf(hf_sd)

            diff, mismatches = _compare_state_dicts(state_dict, tt_sd, atol=0, rtol=0)
            result["max_abs_diff"] = max(max_diff, diff)
            result["num_mismatched"] += mismatches
            if mismatches:
                errors.append(f"HF 适配器往返后 {mismatches} 个张量不匹配")
        else:
            logger.info("   该模型无 state_dict_adapter，跳过 HF↔DCP 转换测试")

        result["success"] = len(errors) == 0

    except Exception as e:  # noqa: BLE001 - report conversion failures through the CLI result
        errors.append(f"测试过程中出现异常：{type(e).__name__}: {e}")
        logger.debug("DCP reload failed", exc_info=True)

    finally:
        if tmp_dir and Path(tmp_dir).exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return result


def _compare_state_dicts(
    sd1: dict,
    sd2: dict,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    *,
    export_dtype=None,
) -> tuple[float, int]:
    """Require full key coverage, finite values and no implicit broadcasting."""
    import torch

    if not sd1 or not sd2:
        raise ValueError("Cannot compare empty checkpoints")
    max_diff = 0.0
    different = sd1.keys() ^ sd2.keys()
    if different:
        logger.error("Checkpoint key mismatch: %s", sorted(different)[:5])
    num_mismatched = len(different)
    for key in sd1.keys() & sd2.keys():
        t1, t2 = sd1[key], sd2[key]
        if not (isinstance(t1, torch.Tensor) and isinstance(t2, torch.Tensor)) or t1.shape != t2.shape:
            num_mismatched += 1
            continue
        # A lower precision export can preserve FP32 parameters and buffers.
        allowed = (export_dtype, torch.float32) if export_dtype is not None and t1.is_floating_point() else (t1.dtype,)
        if t2.dtype not in allowed:
            num_mismatched += 1
            continue
        if not t1.is_floating_point():
            num_mismatched += int(not torch.equal(t1, t2))
            continue
        # Bound scratch memory even for the Qwen3 vocabulary matrix.
        mismatch = False
        for left, right in zip(t1.reshape(-1).split(1 << 20), t2.reshape(-1).split(1 << 20), strict=True):
            if not left.numel():
                continue
            compare_dtype = torch.promote_types(right.dtype, torch.float32)
            left, right = left.to(right.dtype).to(compare_dtype), right.to(compare_dtype)
            diff = (left - right).abs()
            if not torch.isfinite(diff).all():
                max_diff, mismatch = float("inf"), True
                break
            max_diff = max(max_diff, diff.max().item())
            mismatch |= not torch.allclose(left, right, atol=atol, rtol=rtol)
        if mismatch:
            logger.error("Checkpoint value mismatch: %s", key)
            num_mismatched += 1

    return max_diff, num_mismatched


@pytest.mark.roundtrip
def test_roundtrip_rejects_incomplete_or_invalid_tensors():
    torch = pytest.importorskip("torch")
    state = {"w": torch.ones(2)}
    with pytest.raises(ValueError, match="empty"):
        _compare_state_dicts({}, {})
    for bad in (
        {"other": torch.ones(2)},
        {**state, "extra": torch.ones(1)},
        {"w": torch.ones(1, 2)},
        {"w": torch.ones(2, dtype=torch.int64)},
        {"w": torch.zeros(2)},
    ):
        assert _compare_state_dicts(state, bad)[1] > 0
    infinite = {"w": torch.tensor([float("inf")])}
    assert _compare_state_dicts(infinite, infinite)[1] == 1
    half = {"w": torch.ones(2, dtype=torch.float16)}
    assert _compare_state_dicts(half, half, export_dtype=torch.float32)[1] == 1


@pytest.mark.roundtrip
def test_roundtrip_rejects_incorrect_shard_index(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    index = tmp_path / "model.safetensors.index.json"
    mapping = {"a": "model-1.safetensors", "b": "model-2.safetensors"}
    for key, name in mapping.items():
        save_file({key: torch.ones(1)}, tmp_path / name)
    index.write_text(json.dumps({"weight_map": mapping}))
    assert _read_hf(str(tmp_path)).keys() == mapping.keys()
    index.write_text(json.dumps({"weight_map": {"a": mapping["a"]}}))
    with pytest.raises(ValueError, match="inventory"):
        _read_hf(str(tmp_path))
    index.write_text(json.dumps({"weight_map": {"a": mapping["b"], "b": mapping["a"]}}))
    with pytest.raises(ValueError, match="misplaced"):
        _read_hf(str(tmp_path))


@pytest.mark.roundtrip
def test_roundtrip_debug_hf_files(tmp_path):
    """Exercise the real HF reader, DCP writer, DCP reader and consolidated HF output."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    from safetensors.torch import save_file

    from titaninfra.models import load_model_spec

    cfg = load_model_spec("qwen3", "debugmodel")
    with torch.device("cpu"):
        model = cfg.build()
        model.init_states()
    assert model.tok_embeddings.weight is model.lm_head.weight
    original = model.state_dict_adapter_cls(cfg, None).to_hf(model.state_dict())
    assert "model.embed_tokens.weight" in original and "lm_head.weight" not in original
    source = tmp_path / "source"
    source.mkdir()
    # Safetensors needs independent contiguous storage for the unpacked projections.
    save_file(
        {k: v.clone(memory_format=torch.contiguous_format) for k, v in original.items()},
        source / "model.safetensors",
    )
    result = run_roundtrip(str(source), "qwen3/debugmodel", str(tmp_path), export_dtype="bfloat16", atol=0, rtol=0)
    assert result["success"], result["errors"]
    assert result["num_params"] > 0 and result["max_abs_diff"] == 0
    exported = _read_hf(str(tmp_path / "hf_out"))
    assert exported.keys() == original.keys()
    for key, value in original.items():
        torch.testing.assert_close(exported[key], value.bfloat16(), atol=0, rtol=0, msg=key)


@pytest.mark.roundtrip
def test_random_init_roundtrip(request):
    """Verify random init roundtrip."""
    pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    model_name = request.config.getoption("--model-name", default="qwen3/0.6B")
    work_dir = request.config.getoption("--work-dir", default=None)

    result = run_roundtrip_random_init(
        model_name=model_name, work_dir=str(Path(work_dir) / "random") if work_dir else None
    )

    assert result["success"], (
        "随机初始化 roundtrip 失败：\n" + "\n".join(result["errors"])
    )
    assert result["num_mismatched"] == 0, (
        f"DCP 保存/加载后 {result['num_mismatched']} 个参数数值不一致"
    )


@pytest.mark.roundtrip
def test_hf_roundtrip(request):
    """Verify hf roundtrip."""
    hf_path = request.config.getoption("--hf-path", default=None)
    model_name = request.config.getoption("--model-name", default="qwen3/0.6B")
    work_dir = request.config.getoption("--work-dir", default=None)

    if request.config.getoption("--random-init", default=False):
        pytest.skip("只运行随机初始化验证")
    if hf_path is None:
        pytest.skip("需要通过 --hf-path 指定 HF 权重目录")

    result = run_roundtrip(
        hf_path=hf_path,
        model_name=model_name,
        work_dir=work_dir,
        export_dtype="float32",
        check_numerical=True,
    )

    assert result["success"], (
        "HF roundtrip 失败：\n" + "\n".join(result["errors"])
    )
    assert result["num_mismatched"] == 0, (
        f"转换后 {result['num_mismatched']} 个参数数值不一致，"
        f"最大绝对误差：{result['max_abs_diff']:.2e}"
    )


# ============================================================
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="HuggingFace ↔ DCP Roundtrip 验证工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python tests/test_hf_roundtrip.py --model-name qwen3/0.6B --random-init

  python tests/test_hf_roundtrip.py \\
    --model-name qwen3/8B \\
    --hf-path /path/to/Qwen3-8B \\
    --work-dir /tmp/roundtrip
        """,
    )
    parser.add_argument("--model-name", default="qwen3/0.6B", help="模型名称，如 qwen3/8B")
    parser.add_argument("--hf-path", default=None, help="HF 权重目录路径")
    parser.add_argument("--work-dir", default=None, help="中间文件目录（None=临时目录）")
    parser.add_argument("--random-init", action="store_true", help="使用随机初始化")
    parser.add_argument(
        "--export-dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="导出精度",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.random_init or args.hf_path is None:
        print(f"模式：随机初始化 roundtrip  |  模型：{args.model_name}")
        result = run_roundtrip_random_init(
            model_name=args.model_name,
            work_dir=args.work_dir,
        )
    else:
        print(f"模式：完整 HF roundtrip  |  模型：{args.model_name}  |  权重：{args.hf_path}")
        result = run_roundtrip(
            hf_path=args.hf_path,
            model_name=args.model_name,
            work_dir=args.work_dir,
            export_dtype=args.export_dtype,
        )

    print("\n" + "=" * 60)
    print(f"状态：{'✓ 通过' if result['success'] else '✗ 失败'}")
    print(f"参数总数：{result['num_params']:,}")
    if not result['success']:
        print(f"不匹配参数数：{result['num_mismatched']}")
        print(f"最大绝对误差：{result['max_abs_diff']:.2e}")
        print("\n错误信息：")
        for err in result["errors"]:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print(f"最大绝对误差：{result['max_abs_diff']:.2e}")
        print("=" * 60)
