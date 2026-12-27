"""Private CPU-side binding and readback for the dense Qwen3 generator.

This module does not admit an RL recipe or validate the trainer mesh.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from urllib.parse import urlsplit

from titaninfra.config import RLConfig
from titaninfra.config._decoder import DecoderShape, decoder_shape
from titaninfra.rl.backends.vllm.http import raise_for_api_error
from titaninfra.rl.backends.vllm.qwen3_swiglu import WORKER_CLS, validate_receipt
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.services.kernel_binding import requested_swiglu_depth


def _requested_depth(config: RLConfig) -> int:
    depth = requested_swiglu_depth(config)
    if not depth:
        return 0
    if (
        config.weights.backend != "nccl"
        or config.weights.transfer_dtype != "bfloat16"
        or config.weights.match_inkling2_hf_export_dtypes
    ):
        raise ValueError("Expected a dense BF16 TP1 Qwen3 trainer and native NCCL publication")
    generator = config.generator
    if (
        generator.enforce_eager is not True
        or generator.inkling2_dspark is not None
        or generator.inkling2_single_decode_split
        or generator.inkling2_r3_cache_isolation
        or getattr(config.resources, "sleep_mode_offload_cudagraph", False)
    ):
        raise ValueError("Expected eager text generation without speculation or graph offload")
    return depth


def bind_generator_kernels(config: RLConfig, command: tuple[str, ...], *, replica_index: int) -> tuple[str, ...]:
    """Bind only the managed vLLM command, preserving digest and publication options."""
    if not _requested_depth(config):
        return command
    if len(command) < 3 or command[:2] != ("vllm", "serve") or not command[2] or command[2].startswith("-"):
        raise ValueError("Expected a managed vllm serve command with a checkpoint")
    memory = config.resources.gpu_memory_for_replica(replica_index)
    port = urlsplit(config.generator.base_url).port
    if port is None or port + replica_index > 65535:
        raise ValueError("Expected an explicit generator replica port")
    digest = "titaninfra.rl.backends.vllm.digest_extension"
    required = {
        "--port": str(port + replica_index),
        "--logprobs-mode": "processed_logprobs",
        "--gpu-memory-utilization": str(memory),
        "--worker-extension-cls": f"{digest}.DigestWorker",
        "--weight-transfer-config": '{"backend":"nccl"}',
    }
    if config.weights.verification_mode == "sampled":
        required["--middleware"] = f"{digest}.digest_middleware"
    elif config.weights.full_checksum_mode != "stock":
        required["--middleware"] = f"{digest}.full_digest_middleware"
    pinned = {
        "--dtype": "bfloat16",
        "--load-format": "safetensors",
        "--tensor-parallel-size": "1",
        "--pipeline-parallel-size": "1",
    }
    # Only accept the launcher's known spellings. This also rejects short
    # aliases, dotted overrides, alternative workers and compound options.
    allowed = {
        *required,
        *pinned,
        "--enforce-eager",
        "--enable-scale-out",
        "--host",
        "--trust-remote-code",
        "--max-model-len",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--enable-prefix-caching",
        "--disable-prefix-caching",
        "--async-scheduling",
        "--no-async-scheduling",
        "--enable-flashinfer-autotune",
        "--disable-flashinfer-autotune",
        "--enable-sleep-mode",
    }
    flags = [arg for arg in command[3:] if arg.startswith("-")]
    if (
        set(flags) - allowed
        or len(set(flags)) != len(flags)
        or not {"--enforce-eager", "--enable-scale-out"} <= set(flags)
    ):
        raise ValueError("Expected the managed eager Qwen3 launch without conflicting options")
    additions = []
    for option, value in (required | pinned).items():
        if option not in flags:
            if option in required:
                raise ValueError(f"Missing {option} on Qwen3 replica")
            additions.extend((option, value))
            continue
        index = command.index(option) + 1
        if index >= len(command) or command[index] != value:
            raise ValueError(f"Expected {option} {value}")
    return (*command, *additions, "--worker-cls", WORKER_CLS)


@dataclass(frozen=True, slots=True)
class GeneratorKernelBinding:
    """Bind the decoder geometry on the driver without importing a serving engine."""

    shape: DecoderShape

    def __post_init__(self) -> None:
        if (
            not isinstance(self.shape, DecoderShape)
            or self.shape.experts
            or type(self.shape.tied) is not bool
            or any(type(size) is not int or size < 1 for size in (self.shape.layers, self.shape.dim, self.shape.ffn))
        ):
            raise ValueError("Expected a dense Qwen3 decoder with positive depth and widths")

    @property
    def depth(self) -> int:
        return self.shape.layers

    @classmethod
    def from_config(cls, config: RLConfig) -> GeneratorKernelBinding:
        depth = _requested_depth(config)
        if not depth:
            raise ValueError("Expected a Qwen3 generator kernel request")
        shape = decoder_shape(config.model)
        if shape is None or shape.layers != depth:
            raise ValueError("Expected known Qwen3 decoder geometry")
        return cls(shape)

    def check_worker(self, receipt: dict, *, require_calls: bool = False) -> None:
        validate_receipt(receipt, depth=self.depth, require_calls=require_calls)
        # 0.6B and 1.7B both have 28 activations. Count alone cannot identify the decoder.
        if (
            type(receipt.get("hidden_size")) is not int
            or receipt["hidden_size"] != self.shape.dim
            or type(receipt.get("intermediate_size")) is not int
            or receipt["intermediate_size"] != self.shape.ffn
            or receipt.get("tie_word_embeddings") is not self.shape.tied
        ):
            raise ValueError("Qwen3 worker geometry does not match the requested decoder")

    async def readback(
        self, client: VLLMWeightClient, *, previous: dict | None, published: bool = False, require_calls: bool = False
    ) -> dict:
        """Use the existing vLLM control transport and its bounded collective RPC."""
        timeout = min(30, client._config.control_timeout_seconds)
        async with asyncio.timeout(timeout):
            payload = await client._post("/collective_rpc", {"method": "titaninfra_qwen3_swiglu", "timeout": timeout})
        raise_for_api_error(payload)
        rows = payload.get("results") if isinstance(payload, dict) else None
        result = validate_generator_kernels(
            self, rows, previous=previous, published=published, require_calls=require_calls
        )
        if published and result["observed"][0]["calls"]:
            raise ValueError("Expected unused Qwen3 activations before resuming the new policy")
        return result


def validate_generator_kernels(
    config: RLConfig | GeneratorKernelBinding,
    results: list[dict],
    *,
    previous: dict | None = None,
    published: bool = False,
    require_calls: bool = False,
) -> dict:
    """Check a single collective RPC reply against the previous snapshot for this replica.

    Refreshes count completed native loads, independently of the policy version.
    A call check needs new work since the previous snapshot or latest refresh.
    """
    binding = config if isinstance(config, GeneratorKernelBinding) else GeneratorKernelBinding.from_config(config)
    if type(published) is not bool or type(require_calls) is not bool:
        raise ValueError("Expected boolean publication and call checks")
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError("Expected one requested Qwen3 worker receipt")
    (current,) = results
    binding.check_worker(current, require_calls=require_calls)
    calls = current["observed"][0]["calls"]
    # Each managed generator sees only its assigned physical GPU.
    if current["device"] != "cuda:0":
        raise ValueError("Expected the generator's single visible cuda:0 device")
    if previous is None:
        if published or current["refresh_count"] != 0 or calls:
            raise ValueError("Expected a fresh Qwen3 worker before any request or refresh")
    else:
        binding.check_worker(previous)
        if any(previous[key] != current[key] for key in ("pid", "device")):
            raise ValueError("Qwen3 worker identity changed")
        if previous.get("warmup_calls", 0) != current.get("warmup_calls", 0):
            raise ValueError("Qwen3 startup warmup count changed during serving")
        if current["refresh_count"] != previous["refresh_count"] + int(published):
            raise ValueError("Unexpected Qwen3 refresh count")
        prior_calls = 0 if published else previous["observed"][0]["calls"]
        if calls < prior_calls or (require_calls and calls == prior_calls):
            raise ValueError("Expected fresh Qwen3 activation calls")
    return deepcopy(current)
