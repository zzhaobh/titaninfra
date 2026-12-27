"""vLLM worker readback and optional checksum middleware for the private dev-mode server."""

import hashlib
import json
import logging
import os
import socket
import time
from pathlib import Path
from threading import Lock
from uuid import uuid4

from starlette.responses import JSONResponse

logger = logging.getLogger("vllm.titaninfra.digest")


FULL_CHECKSUM_MODE_ENV = "TITANINFRA_FULL_CHECKSUM_MODE"
FULL_CHECKSUM_BUFFER_ENV = "TITANINFRA_FULL_CHECKSUM_BUFFER_MIB"
FULL_CHECKSUM_REPLICA_ENV = "TITANINFRA_FULL_CHECKSUM_REPLICA"

_compiler_log_lock = Lock()
_compiler_log_pid: int | None = None


def _configured_inductor_layout(worker: object, inventory: dict, environment: dict[str, str]) -> str | None:
    """Bind vLLM's process-wide Inductor redirect to its active model before teardown."""
    from titaninfra.compile_cache.observations import vllm_inductor_layout

    layout = vllm_inductor_layout(environment, inventory)
    if layout is None:
        return None
    config = getattr(getattr(worker, "vllm_config", None), "compilation_config", None)
    local = getattr(config, "local_cache_dir", None)
    if not isinstance(local, str) or not local:
        return None
    cache = Path(environment["TORCHINDUCTOR_CACHE_DIR"])
    model = Path(local)
    # The rank adaptor removes an optional model prefix before assigning Inductor.
    if model != cache.parent and not (layout == "rank" and model.parent == cache.parent and model.name != ".."):
        return None
    try:
        if all(p.is_dir() and p.resolve(strict=True) == p for p in (cache, model)):
            return layout
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _configured_numerics(worker: object) -> dict[str, str] | None:
    """Observe resolved vLLM model settings. Individual casts and sampler arithmetic remain unobserved."""
    try:
        config = getattr(worker, "model_config", None)
        dtype = str(getattr(config, "dtype", None)).removeprefix("torch.")
        mode = getattr(config, "logprobs_mode", None)
    except Exception:
        # An unavailable optional field must not suppress the existing compiler record.
        return None
    if dtype not in ("bfloat16", "float16", "float32"):
        return None
    if type(mode) is not str or mode not in ("processed_logprobs", "raw_logprobs", "processed_logits", "raw_logits"):
        return None
    return {"dtype": dtype, "logprobs_mode": mode}


def _log_worker_compiler_cache(worker: object, inventory: dict) -> None:
    """Observe the first pre-NCCL inventory once per worker process, including after fork."""
    global _compiler_log_pid
    try:
        mode = os.environ.get("TITANINFRA_COMPILE_CACHE_MODE")
        if mode not in ("auto", "cold", "warm", "off"):
            return
        with _compiler_log_lock:
            if _compiler_log_pid == inventory["pid"]:
                return
            _compiler_log_pid = inventory["pid"]
        from titaninfra.compile_cache.observations import observed_environment, process_compiler_totals

        environment = observed_environment()
        report = {
            "scope": "vllm_gpu_worker_process_totals",
            "phase": "first_uninitialized_weight_channel",
            "mode": mode,
            "host": inventory["host"],
            "pid": inventory["pid"],
            "device": inventory["device"],
            "gpu_uuid": inventory["gpu_uuid"],
            "environment": environment,
            "events": process_compiler_totals(),
        }
        layout = _configured_inductor_layout(worker, inventory, environment)
        if layout is not None:
            report["inductor_layout"] = layout
        numerics = _configured_numerics(worker)
        if numerics is not None:
            report["numerics"] = numerics
        logger.info("vllm_compiler_cache %s", json.dumps(report, allow_nan=False))
    except Exception:
        # Even a broken log sink must leave the existing collective RPC reply intact.
        return


def action_tokenizer_assets(source: Path) -> dict[str, str]:
    """Select the sealed SFT tokenizer and processor files for vLLM."""
    from titaninfra.recipes.action.assets import read_override

    plan = read_override(source, "inkling2_loop")
    if not plan or plan.get("action") is not True:
        raise ValueError("Native Mini serving requires a sealed Action tokenizer")
    return {
        name: digest for name, digest in plan["files"].items() if name not in {"config.json", "generation_config.json"}
    }


def verify_action_tokenizer_assets(source: Path, tokenizer: Path) -> dict[str, str]:
    """Verify the actual local tokenizer against the original SFT asset manifest."""
    from titaninfra.recipes.action.assets import ASSETS
    from titaninfra.rl.weights.inkling_readback import _sha_file

    expected = action_tokenizer_assets(source)
    copies = {
        name: _sha_file(tokenizer / name)
        for name in ASSETS
        if name not in {"config.json", "generation_config.json"} and (tokenizer / name).is_file()
    }
    if copies != expected:
        raise ValueError("Serving tokenizer and processor assets differ from the Action SFT export")
    return copies


def _inkling_loop_readback(model) -> dict:
    """Read the loop and KV cache layout from the constructed decoder."""
    decoder = model.model
    config = decoder.config
    return {
        "loop_config": dict(config.loop_config),
        "core_start": decoder.loop_core.start,
        "core_end": decoder.loop_core.stop,
        "num_passes": config.num_loop_passes,
        "passes_override": config.loop_num_passes,
        "share_cache": config.loop_share_cache,
        "num_visits": config.num_layer_visits,
        "visit_ids": [[capture.layer_id for capture in layer.mlp.routing_captures] for layer in decoder.layers],
        "extra_kv_caches": [len(layer.attn.pass_caches) for layer in decoder.layers],
    }


class DigestWorker:
    def titaninfra_model_identity(self) -> dict:
        """Read only the resolved Kimi-VL fields requested by the image acceptance harness."""
        import importlib.metadata

        config = self.model_config
        hf = config.hf_config
        text = hf.text_config
        return {
            "architecture": type(self.model_runner.get_model()).__name__,
            "model": str(config.model),
            "tokenizer": str(config.tokenizer),
            "dtype": str(config.dtype),
            "max_model_len": config.max_model_len,
            "logprobs_mode": config.logprobs_mode,
            "version": importlib.metadata.version("vllm"),
            "media_placeholder_token_id": hf.media_placeholder_token_id,
            "vocab_size": text.vocab_size,
            "bos_token_id": text.bos_token_id,
            "eos_token_id": text.eos_token_id,
            "patch_size": hf.vision_config.patch_size,
            "merge_kernel_size": list(hf.vision_config.merge_kernel_size),
        }

    def titaninfra_inkling_startup(self) -> dict:
        """Inspect the exact source stream and resident ActionRecipe weight rows."""
        import torch
        from vllm.tokenizers.registry import cached_tokenizer_from_config

        from titaninfra.rl.weights.inkling_hf import ACTION_ID, ACTION_PARAMETERS, source_identity, tensor_digest
        from titaninfra.rl.weights.inkling_readback import _sha_file

        model = self.model_runner.get_model()
        if model.titaninfra_hf_startup is None:
            raise ValueError("Inkling worker did not load a native Action SFT policy")
        source = Path(self.model_config.model).resolve(strict=True)
        tokenizer = Path(self.model_config.tokenizer).resolve(strict=True)
        config_path = Path(self.model_config.hf_config_path).resolve(strict=True)
        if tokenizer != config_path or tokenizer == source:
            raise ValueError("Action tokenizer registry must use the verified vLLM configuration sidecar")
        tokenizer_assets = verify_action_tokenizer_assets(source, tokenizer)
        loaded_tokenizer = cached_tokenizer_from_config(self.model_config)
        token_ids = {
            token: loaded_tokenizer.encode(token, add_special_tokens=False)
            for token in ("<|content_action|>", "<|content_model_end_sampling|>", "<|unused_200054|>")
        }
        params = dict(model.named_parameters())
        rows = {
            key: {"dtype": str(params[name].dtype), "sha256": tensor_digest(params[name][ACTION_ID])}
            for key, name in ACTION_PARAMETERS.items()
        }
        return {
            **source_identity(source),
            **model.titaninfra_hf_startup,
            "tokenizer": str(tokenizer),
            "server_tokenizer_sha256": tokenizer_assets["tokenizer.json"],
            "server_tokenizer_assets_sha256": tokenizer_assets,
            "token_ids": token_ids,
            "server_config_sha256": _sha_file(config_path / "config.json"),
            "loop_runtime": _inkling_loop_readback(model),
            "architecture": type(model).__name__,
            "dtype": str(self.model_config.dtype),
            "gpu_uuid": str(getattr(torch.cuda.get_device_properties(self.device), "uuid", "")),
            "action_rows": rows,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "policy_version": 0,
        }

    def titaninfra_weight_channel(self) -> dict:
        """Read live worker coordinates and the independent NCCL communicator."""
        import torch

        parallel = self.parallel_config
        engine = self.weight_transfer_engine
        group = engine.model_update_group
        # vLLM resolves local_rank through the platform's visibility mapping.
        # A server process may see just one card even on a multi-GPU host.
        uuid = getattr(torch.cuda.get_device_properties(self.device), "uuid", None)
        inventory = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "device": str(self.device),
            "gpu_uuid": str(uuid) if uuid is not None else None,
            "dp_index": parallel.data_parallel_index,
            "model_world_size": parallel.world_size,
            "rank": parallel.rank,
            "channel_rank": group.rank if group is not None else None,
            "world_size": group.world_size if group is not None else None,
            "rank_offset": engine.rank_offset if group is not None else None,
        }
        if group is None:
            _log_worker_compiler_cache(self, inventory)
        return inventory

    def titaninfra_full_checksum(self, request_id: str) -> dict[str, str]:
        from titaninfra.rl.backends.vllm.full_checksum import _is_readback_mode, full_checksum

        mode = os.environ.get(FULL_CHECKSUM_MODE_ENV)
        if not _is_readback_mode(mode):
            raise RuntimeError("full checksum worker requires the local profile, pinned or paired mode")
        mib = int(os.environ.get(FULL_CHECKSUM_BUFFER_ENV, "16"))
        if not 1 <= mib <= 64 or (mode == "profile" and mib != 16):
            raise ValueError("invalid full checksum worker buffer")
        prefix = self._weight_checksum_prefix()
        checksums, stats = full_checksum(
            self.model_runner.get_model(), prefix=prefix, mode=mode, buffer_bytes=mib << 20
        )
        logger.info(
            "full_checksum_worker %s",
            json.dumps(
                dict(
                    stats,
                    request_id=request_id,
                    replica=os.environ.get(FULL_CHECKSUM_REPLICA_ENV),
                    worker_prefix=prefix,
                    host=socket.gethostname(),
                    pid=os.getpid(),
                ),
                allow_nan=False,
            ),
        )
        return checksums

    def titaninfra_checksums(self, names: list[str] | None) -> dict[str, str]:
        if names is None:
            return self.compute_weight_checksums()

        import torch
        from vllm.model_executor.model_loader.weight_checksum import _weights

        # Use stock enumeration to include partitions and flattened wrapper tensors.
        prefix = self._weight_checksum_prefix()
        wanted = set(names)
        return {
            prefix + name: hashlib.sha256(
                weight.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
            ).hexdigest()
            for name, weight in _weights(self.model_runner.get_model())
            if prefix + name in wanted
        }


async def digest_middleware(request, call_next):
    if request.method != "POST" or request.url.path != "/weight_checker":
        return await call_next(request)
    try:
        body = await request.json()
    except ValueError:
        return await call_next(request)
    if not isinstance(body, dict) or body.get("action") != "checksum":
        return await call_next(request)

    names = body.get("tensor_names")
    if "tensor_names" in body and not (
        isinstance(names, list)
        and 1 <= len(names) <= 64
        and all(isinstance(name, str) and name for name in names)
        and len(set(names)) == len(names)
    ):
        return JSONResponse({"detail": "Expected 1-64 distinct tensor names"}, status_code=400)

    # Route full checks through the same RPC so born verification also probes the hook.
    engine = request.app.state.engine_client
    checksums = {}
    for shard in await engine.collective_rpc("titaninfra_checksums", args=(names,)):
        if checksums.keys() & shard.keys():
            raise RuntimeError("Duplicate vLLM worker checksum keys")
        checksums.update(shard)
    if names is not None and (missing := set(names) - checksums.keys()):
        return JSONResponse({"detail": f"Unknown tensor names: {sorted(missing)}"}, status_code=400)
    if not checksums or (names is not None and checksums.keys() != set(names)):
        raise RuntimeError("Unexpected vLLM checksum result")
    logger.info("weight_checker supports_tensor_names=true tensors=%d", len(checksums))
    return JSONResponse({"checksums": checksums, "supports_tensor_names": True})


async def full_digest_middleware(request, call_next):
    """Route complete checksum requests only to the opt-in worker readback."""
    if request.method != "POST" or request.url.path != "/weight_checker":
        return await call_next(request)
    try:
        body = await request.json()
    except ValueError:
        return await call_next(request)
    if not isinstance(body, dict) or body.get("action") != "checksum" or "tensor_names" in body:
        return await call_next(request)

    request_id = uuid4().hex
    start = time.perf_counter()
    engine = request.app.state.engine_client
    checksums = {}
    shards = await engine.collective_rpc("titaninfra_full_checksum", args=(request_id,))
    for shard in shards:
        if not isinstance(shard, dict) or not shard or checksums.keys() & shard.keys():
            raise RuntimeError("Invalid or duplicate full vLLM worker checksum keys")
        checksums.update(shard)
    if not checksums:
        raise RuntimeError("Missing full vLLM checksum result")

    logger.info(
        "full_checksum_request %s",
        json.dumps(
            {
                "request_id": request_id,
                "replica": os.environ.get(FULL_CHECKSUM_REPLICA_ENV),
                "mode": os.environ.get(FULL_CHECKSUM_MODE_ENV),
                "workers": len(shards),
                "tensors": len(checksums),
                "wall_seconds": time.perf_counter() - start,
            },
            allow_nan=False,
        ),
    )
    return JSONResponse({"checksums": checksums})
