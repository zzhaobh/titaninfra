"""vLLM 0.35 TP1 loader and startup admission for the floating Mini Base image policy."""

from __future__ import annotations

import importlib.metadata
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from titaninfra.config import VLLMConfig
from titaninfra.rl.backends.vllm.digest_extension import DigestWorker, _inkling_loop_readback
from titaninfra.rl.backends.vllm.http import UrllibTransport, decode_json, raise_for_api_error, raise_for_status
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.services.generator import GeneratorService, GeneratorVerificationError
from titaninfra.rl.weights import inkling_base as base
from titaninfra.rl.weights.inkling_hf import VerifiedShardStream, compact_digest

_PREFIX = "dp0:pp0:pcp0:tp0:"
_QUERY = "model.attn_res.attn_queries.0"


def _load(model: Any, cfg: Any) -> None:
    from vllm.distributed import get_tensor_model_parallel_world_size

    plan, inventory = base.verified_export()
    side = Path(plan["sidecar"])
    if (
        type(model).__name__ != "Inkling2LoopForRL"
        or not model.inkling_bf16
        or model.visual is None
        or model._startup_hf is not None
        or model.titaninfra_hf_startup is not None
        or any(
            Path(path).resolve(strict=True) != side
            for path in (cfg.model, cfg.tokenizer, cfg.hf_config_path, cfg.generation_config)
        )
        or str(cfg.dtype) != "torch.bfloat16"
        or get_tensor_model_parallel_world_size() != 1
    ):
        raise ValueError("Mini Base requires a fresh unquantized BF16 TP1 VLM and its verified sidecar")
    # Keep the plugin's complete startup and fused-slice checks. Subsequent NCCL loads use its
    # normal incremental path, with no change to the trainer's publication or restore protocol.
    stream = VerifiedShardStream(Path(plan["source"]), inventory["tensors"])
    model._startup_hf = stream
    try:
        loaded = model.load_weights(stream)
    finally:
        model._startup_hf = None
    receipt = model.titaninfra_hf_startup
    if (
        not receipt
        or not dict(model.named_parameters()).keys() <= loaded
        or receipt["resident_parameters"] != len(loaded)
        or any(receipt.get(k) != v for k, v in plan["input_audit"].items())
        or base.verified_export()[0] != plan
    ):
        raise ValueError("Mini Base vLLM did not load the complete pinned snapshot")
    model.mini_base_load_sha256 = os.environ[base.SHA_ENV]


def register_loader() -> None:
    """vLLM general plugin. The loader is only advertised by the Base image launch."""
    from vllm.model_executor.model_loader import BaseModelLoader, register_model_loader

    @register_model_loader(base.LOADER)
    class MiniBaseLoader(BaseModelLoader):
        def download_model(self, model_config):
            base.verified_export()

        def create_model(self, vllm_config, model_config, prefix=""):
            if vllm_config.quant_config is not None or vllm_config.speculative_config is not None:
                raise ValueError("Mini Base image GRPO does not support quantization or speculative decoding")
            return super().create_model(vllm_config, model_config, prefix)

        def load_weights(self, model, model_config):
            _load(model, model_config)


def _check_loop(runtime: dict) -> None:
    core = list(range(6, 18))
    visits = [*range(6), *(core * 3), *range(18, 24)]
    visit_ids = [[i for i, n in enumerate(visits) if n == layer] for layer in range(24)]
    if (
        (runtime["core_start"], runtime["core_end"], runtime["num_passes"], runtime["num_visits"]) != (6, 18, 3, 48)
        or runtime["passes_override"] is not None
        or runtime["share_cache"] is not False
        or runtime["visit_ids"] != visit_ids
        or runtime["extra_kv_caches"] != [len(indices) - 1 for indices in visit_ids]
    ):
        raise ValueError("Mini Base requires all 48 ordered R3 visits and independent KV caches")


def _check_tokenizer(tokenizer: Any) -> None:
    ids = {
        "unused": 199998,
        "endoftext": 199999,
        "message_user": 200000,
        "message_model": 200001,
        "content_text": 200004,
        "content_image": 200005,
        "content_model_end_sampling": 200006,
        "content_thinking": 200008,
        "end_message": 200010,
        "unused_200054": 200054,
    }
    vocab = tokenizer.get_vocab()
    if (
        (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) != (None, 199999, 199998)
        or getattr(tokenizer, "chat_template", None)
        or getattr(tokenizer, "init_kwargs", {}).get("message_recipe") != base.PROFILE
        or len(tokenizer) != 200058
        or set(vocab.values()) != set(range(200058))
        or "<|content_action|>" in vocab
        or any(tokenizer.encode(f"<|{key}|>", add_special_tokens=False) != [value] for key, value in ids.items())
    ):
        raise ValueError("Mini Base served with the wrong tokenizer, message boundaries or stop policy")


class MiniBaseWorker(DigestWorker):
    """Read the actual postprocessed worker, preserving the native weight channel and checksum methods."""

    def titaninfra_mini_base_startup(self) -> dict:
        import torch
        from vllm.model_executor.model_loader.weight_checksum import _weights
        from vllm.tokenizers.registry import cached_tokenizer_from_config

        cfg, runner = self.model_config, self.model_runner
        model = runner.get_model()
        _check_tokenizer(cached_tokenizer_from_config(cfg))
        loop = _inkling_loop_readback(model)
        _check_loop(loop)
        if (
            importlib.metadata.version("vllm") != "0.35.0"
            or self.vllm_config.quant_config is not None
            or self.vllm_config.speculative_config is not None
            or not self.cache_config.enable_prefix_caching
            or not cfg.enforce_eager
            or cfg.logprobs_mode != "processed_logprobs"
            or getattr(runner, "aux_output_connector", None) is None
            or not type(runner).__module__.startswith("vllm.v1.worker.gpu.")
            or any(
                (c.eos_token_id, c.pad_token_id) != (199999, 199998)
                for c in (cfg.hf_config, cfg.hf_text_config, model.text_config)
            )
        ):
            raise ValueError("Expected the Mini Base TP1 V2 runner and its routed-expert connector")
        params = dict(model.named_parameters())
        expert = [p for name, p in params.items() if ".experts." in name]
        if (
            not expert
            or any(p.dtype != torch.bfloat16 for p in expert)
            or any(not p.is_cuda or p.dtype not in (torch.bfloat16, torch.float32) for p in params.values())
            or params[_QUERY].dtype != torch.float32
        ):
            raise ValueError("Mini Base resident parameters require BF16 experts and FP32 residual queries")
        channel = self.titaninfra_weight_channel()
        return {
            "plan_sha256": model.mini_base_load_sha256,
            "startup": model.titaninfra_hf_startup,
            "worker": channel,
            "loop": loop,
            "resident_dtypes": dict(Counter(str(p.dtype) for p in params.values())),
            "resident_names_sha256": compact_digest(
                sorted(self._weight_checksum_prefix() + n for n, _ in _weights(model))
            ),
            "model_runner": type(runner).__module__ + "." + type(runner).__qualname__,
            "eos": cfg.hf_config.eos_token_id,
            "pad": cfg.hf_config.pad_token_id,
        }


class _MiniBaseWeightClient(VLLMWeightClient):
    """Compare every full readback to the frozen tower before the native publish or restore can resume."""

    _frozen: dict[str, str] | None = None

    async def checksum(self, *, tensor_names: Sequence[str] | None = None) -> dict[str, str]:
        if tensor_names is not None:
            raise GeneratorVerificationError("Mini Base image GRPO requires full weight verification")
        checksums = await super().checksum()
        visual = {k: v for k, v in checksums.items() if k.startswith(_PREFIX + "visual.")}
        if len(visual) != 330 or self._frozen is not None and visual != self._frozen:
            raise GeneratorVerificationError("Missing or changed frozen Mini Base visual parameters")
        if self._frozen is None:
            self._frozen = visual
        return checksums


class MiniBaseGeneratorService(GeneratorService):
    """Reuse the generator's full startup checksum. Never repeat the GPU inventory walk."""

    def __init__(self, config: VLLMConfig, **kwargs: Any) -> None:
        super().__init__(config, weight_client=_MiniBaseWeightClient(config), **kwargs)

    async def start(self, *, bootstrap_draft: dict | None = None, admission_version: int | None = None) -> dict:
        if bootstrap_draft is not None or admission_version is not None:
            raise ValueError("Mini Base image GRPO does not support draft startup")
        await super().start()
        timeout = self._config.control_timeout_seconds
        reply = await UrllibTransport(self._config.base_url, timeout).request(
            "POST", "/collective_rpc", json_body={"method": "titaninfra_mini_base_startup", "timeout": timeout}
        )
        raise_for_status(reply)
        body = decode_json(reply)
        raise_for_api_error(body)
        (row,) = body["results"]
        checksums = self._committed_checksums
        vision = {k: v for k, v in checksums.items() if k.startswith(_PREFIX + "visual.")}
        if (
            len(checksums) != 896
            or len(vision) != 330
            or _PREFIX + _QUERY not in checksums
            or compact_digest(sorted(checksums)) != row["resident_names_sha256"]
            or await self.current_version() != "default"
        ):
            raise ValueError("Incomplete or stale Mini Base version-zero inventory")
        return {
            **row,
            "base_url": self._config.base_url,
            "policy_version": 0,
            "weight_version": "default",
            "inventory_sha256": compact_digest(checksums),
            "vision_sha256": compact_digest(vision),
            "scaled_query_sha256": checksums[_PREFIX + _QUERY],
            "parameter_count": len(checksums),
            "vision_count": len(vision),
        }


def verify_replicas(hf_ckpt_path: str, replicas: list[dict], urls: tuple[str, ...]) -> None:
    plan, _ = base.verified_export(hf_ckpt_path)
    workers = [row["worker"] for row in replicas]
    count = len(urls)
    if (
        count != 8
        or tuple(row["base_url"] for row in replicas) != urls
        or len(set(urls)) != count
        or len({(w["host"], w["pid"]) for w in workers}) != count
        or len({w["gpu_uuid"] for w in workers}) != count
        or any(
            not w["host"]
            or type(w["pid"]) is not int
            or w["pid"] < 1
            or w["gpu_uuid"] in (None, "", "None")
            or (w["rank"], w["dp_index"], w["model_world_size"]) != (0, 0, 1)
            for w in workers
        )
        or any(len({row[k] for row in replicas}) != 1 for k in ("inventory_sha256", "vision_sha256"))
    ):
        raise ValueError("Mini Base startup requires distinct TP1 workers with identical complete policies")
    for row in replicas:
        _check_loop(row["loop"])
        if (
            row["plan_sha256"] != os.environ[base.SHA_ENV]
            or row["scaled_query_sha256"] != plan["scaled_query_sha256"]
            or (row["policy_version"], row["weight_version"]) != (0, "default")
            or any(row["startup"].get(k) != v for k, v in plan["input_audit"].items())
            or (row["parameter_count"], row["vision_count"], row["eos"], row["pad"]) != (896, 330, 199999, 199998)
        ):
            raise ValueError("Mini Base startup does not match the selected B policy")
    base._write(
        Path(plan["sidecar"]).parent / "mini-base-startup.json",
        {
            "policy_sha256": plan["policy_sha256"],
            "receipt_sha256": plan["receipt_sha256"],
            "fixed_actions_sha256": plan["fixed_actions"]["sha256"] if plan["fixed_actions"] else None,
            "replicas": replicas,
        },
    )
