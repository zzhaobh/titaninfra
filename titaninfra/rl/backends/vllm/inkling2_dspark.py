"""Factory Inkling Mini DSpark options and read-only vLLM 0.35 worker evidence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
from functools import lru_cache
from pathlib import Path

from titaninfra.rl.backends.vllm.digest_extension import DigestWorker
from titaninfra.rl.inkling2_draft import MINI_CONFIG_SHA256, MINI_DRAFT_SHA256

DRAFT_TOKENS = 7
FEATURE_LAYERS = [5, 23, 41, 48]
MTP_SIZE = 635801416
MTP_SHA256 = MINI_DRAFT_SHA256
_WITNESSES = ("fuse_weight", *(f"layers.{i}.input_layernorm.weight" for i in range(3)))


def _schedule(verify_cap: int | None, max_num_seqs: int | None) -> list[list[int]] | None:
    if verify_cap is None:
        return None
    if type(verify_cap) is not int or not 1 <= verify_cap <= DRAFT_TOKENS:
        raise ValueError("Expected an integer DSpark verification cap from 1 to 7")
    if type(max_num_seqs) is not int or max_num_seqs < 1:
        raise ValueError("DSpark verification cap requires positive resolved max_num_seqs")
    # vLLM 0.35 uses inclusive ranges. Cap verification without changing the
    # architecture's fixed block_size=8 or the seven-token draft allocation.
    return [[1, max_num_seqs, verify_cap]]


def verify_schedule(payload: dict, *, verify_cap: int | None, max_num_seqs: int | None) -> None:
    expected = _schedule(verify_cap, max_num_seqs)
    actual = payload.get("num_speculative_tokens_per_batch_size")
    if actual != expected or (actual is not None and any(type(n) is not int for n in actual[0])):
        raise ValueError("DSpark worker verification schedule differs from the configured cap")


def options(raw: Path, *, verify_cap: int | None = None, max_num_seqs: int | None = None) -> dict:
    # A deterministic draft is a one-hot proposal. Standard target rejection
    # corrects for it; the target retains its ordinary stochastic sampling.
    schedule = _schedule(verify_cap, max_num_seqs)
    return {
        **({"num_speculative_tokens_per_batch_size": schedule} if schedule is not None else {}),
        "method": "dspark",
        "model": str(raw),
        "num_speculative_tokens": DRAFT_TOKENS,
        "kv_cache_dtype": "bfloat16",
        "draft_tensor_parallel_size": 1,
        "rejection_sample_method": "standard",
        "draft_sample_method": "greedy",
        "enable_adaptive_verification": False,
    }


_BLOCK_ROWS = 4096
# Probe the original vocabulary block containing Inkling's native stop token.
_FOLD_START = 200006 // _BLOCK_ROWS * _BLOCK_ROWS


def _factory_config() -> dict:
    return {
        "num_hidden_layers": 3,
        "block_size": DRAFT_TOKENS + 1,
        "target_layer_ids": list(FEATURE_LAYERS),
        "torch_dtype": "bfloat16",
        "markov_head_type": "rnn_hidden",
    }


def _file_stamp(path: Path) -> tuple[int, ...]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=8)
def _file_sha256(path: Path, stamp: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _file_stamp(path) != stamp:
        raise ValueError("Factory DSpark source changed while hashing")
    return digest


def source_receipt(raw: Path, assets: dict | None = None) -> dict:
    """Pin the exact immutable factory file before launching the replicas."""
    raw = raw.resolve(strict=True)
    config_bytes = (raw / "config.json").read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != MINI_CONFIG_SHA256:
        raise ValueError("Expected the verified original Inkling Mini DSpark configuration")
    mtp = json.loads(config_bytes).get("mtp_config") or {}
    expected = _factory_config()
    if any(mtp.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the verified original Inkling Mini DSpark configuration")
    path = raw / "mtp.safetensors"
    stamp = _file_stamp(path)
    if stamp[2] != MTP_SIZE:
        raise ValueError("Unexpected size for the original Inkling Mini DSpark weights")
    if assets is None:
        digest = _file_sha256(path, stamp)
    else:
        source = assets.get("mtp.safetensors", {})
        if (source.get("bytes"), source.get("mtime_ns")) != (MTP_SIZE, stamp[3]):
            raise ValueError("DSpark snapshot disagrees with the benchmark weight inventory")
        digest = source.get("sha256")
    if digest != MTP_SHA256:
        raise ValueError("Expected the verified original Inkling Mini DSpark weights")
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size < 1 << 20:
            raise ValueError("Unexpected DSpark safetensors header")
        header = json.loads(stream.read(header_size))
        witnesses = {}
        for name in _WITNESSES:
            tensor = header[name]
            start, end = tensor["data_offsets"]
            if tensor["dtype"] != "BF16" or not 0 <= start < end <= MTP_SIZE - 8 - header_size:
                raise ValueError(f"Invalid original DSpark tensor receipt: {name}")
            stream.seek(8 + header_size + start)
            witnesses[name] = hashlib.sha256(stream.read(end - start)).hexdigest()
    if _file_stamp(path) != stamp:
        raise ValueError("Factory DSpark source changed during verification")
    return {
        "config": expected,
        "config_sha256": MINI_CONFIG_SHA256,
        "bytes": MTP_SIZE,
        "sha256": MTP_SHA256,
        "witness_sha256": witnesses,
    }


def validate_source_receipt(source: dict) -> None:
    witnesses = source.get("witness_sha256") if isinstance(source, dict) else None
    if (
        not isinstance(witnesses, dict)
        or set(witnesses) != set(_WITNESSES)
        or any(not _is_sha256(value) for value in witnesses.values())
        or source.get("config") != _factory_config()
        or source.get("config_sha256") != MINI_CONFIG_SHA256
        or source.get("bytes") != MTP_SIZE
        or source.get("sha256") != MTP_SHA256
    ):
        raise ValueError("Invalid original Inkling Mini DSpark source receipt")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def retained_digest(worker, target, draft) -> str:
    """Verify native vLLM discard decisions against the two untransmitted scopes."""
    from titaninfra.rl.backends.vllm.full_checksum import _checksum_items

    if worker.get_draft_model() is not draft:
        raise ValueError("Native sleep cannot enumerate the active factory draft")
    discardable = worker._discardable_parameters(target)
    retained = {name: p for name, p in target.named_parameters() if name.startswith("visual.")}
    target_storage = {p.untyped_storage().data_ptr() for p in target.parameters()}
    private = {
        f"draft.{name}": p for name, p in draft.named_parameters()
        if p.untyped_storage().data_ptr() not in target_storage
    }
    if not retained or not private or not discardable:
        raise ValueError("Missing visual, private draft or replaceable target storage")
    retained.update(private)
    if any(p.untyped_storage().data_ptr() in discardable for p in retained.values()):
        raise ValueError("Native sleep would discard a retained parameter")
    checksums, _ = _checksum_items(retained.items(), mode="pinned")
    return hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()


class DSparkDigestWorker(DigestWorker):
    def titaninfra_benchmark_dspark(self):
        """Read the loaded native draft through the pinned 0.35 MRV2 worker."""
        import torch

        runner = self.model_runner
        spec = runner.speculative_config
        schedule = spec.num_speculative_tokens_per_batch_size
        proposer = runner.speculator
        draft = proposer.model
        parameters = dict(draft.named_parameters())
        witnesses = {}
        for name in _WITNESSES:
            tensor = parameters[f"model.{name}"]
            if tensor.dtype != torch.bfloat16 or not tensor.is_cuda:
                raise ValueError(f"Expected resident BF16 DSpark draft weight {name}")
            raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
            witnesses[name] = hashlib.sha256(raw).hexdigest()
        layers = draft.model.layers
        target = runner.get_model().get_language_model()
        return {
            "pid": os.getpid(),
            "proposer": type(proposer).__name__,
            "draft_architecture": type(draft).__name__,
            "target_architecture": type(runner.get_model()).__name__,
            "model": str(Path(spec.draft_model_config.model).resolve(strict=True)),
            "num_speculative_tokens": spec.num_speculative_tokens,
            "num_speculative_tokens_per_batch_size": [list(row) for row in schedule] if schedule is not None else None,
            "draft_tensor_parallel_size": spec.draft_parallel_config.tensor_parallel_size,
            "kv_cache_dtype": spec.kv_cache_dtype,
            "rejection_sample_method": spec.rejection_sample_method,
            "draft_sample_method": spec.draft_sample_method,
            "enable_adaptive_verification": spec.enable_adaptive_verification,
            "draft_layer_count": len(layers),
            "draft_block_size": draft.config.draft_block_size,
            "target_layer_ids": list(draft.config.target_layer_ids),
            "draft_kv_dtypes": [str(layer.self_attn.attn.kv_cache.dtype) for layer in layers],
            "draft_kv_initialized": all(layer.self_attn.attn.kv_cache.numel() > 0 for layer in layers),
            "shared_embedding": draft.model.embed_tokens.weight.data_ptr()
            == target.model.embed_tokens.weight.data_ptr(),
            "shared_lm_head": draft.lm_head.weight.data_ptr() == target.lm_head.weight.data_ptr(),
            "target_rejection_sampler": type(runner.rejection_sampler).__name__,
            "processed_logprobs": runner.sampler.logprobs_mode == "processed_logprobs",
            "one_hot_draft_proposal": not proposer.use_draft_logits and proposer.draft_logits is None,
            "routed_experts": runner.aux_output_connector is not None,
            "witness_sha256": witnesses,
        }

    def titaninfra_verify_target_and_install_inkling2_dspark(self, manifest_json: str) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import run_online_draft_update

        return run_online_draft_update(self, manifest_json, install=True, joint=True)

    def titaninfra_install_inkling2_warm_bootstrap(self, manifest_json: str) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import run_online_draft_update

        return run_online_draft_update(self, manifest_json, install=True, bootstrap=True)

    def titaninfra_verify_target_and_install_inkling2_warm_bootstrap(self, manifest_json: str) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import run_online_draft_update

        return run_online_draft_update(self, manifest_json, install=True, joint=True, bootstrap=True)

    def titaninfra_verify_inkling2_warm_bootstrap(self, manifest_json: str) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import run_online_draft_update

        return run_online_draft_update(self, manifest_json, install=False, bootstrap=True)

    def titaninfra_install_inkling2_dspark(self, manifest_json: str) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import run_online_draft_update

        return run_online_draft_update(self, manifest_json, install=True)

    def titaninfra_verify_inkling2_dspark(self, manifest_json: str) -> dict:
        from titaninfra.rl.backends.vllm.inkling2_draft_update import run_online_draft_update

        return run_online_draft_update(self, manifest_json, install=False)

    def titaninfra_inkling2_dspark(self):
        """Verify factory draft and the current target-dependent Markov fold."""
        import torch

        if self._weight_update_active or self._incomplete_weight_updates:
            raise ValueError("Cannot verify DSpark during an incomplete vLLM weight update")
        receipt = self.titaninfra_benchmark_dspark()
        runner = self.model_runner
        target = runner.get_model().get_language_model()
        draft = runner.speculator.model
        if getattr(self.model_config, "sleep_preserve_parameter_names", ()) == ["visual.*", "draft.*"]:
            receipt["retained_sha256"] = retained_digest(self, runner.get_model(), draft)
        device = torch.cuda.get_device_properties(self.device)
        receipt.update(
            host=socket.gethostname(),
            gpu_uuid=str(getattr(device, "uuid", "")),
            shared_embedding_norm=draft.model.embed_norm.weight.data_ptr() == target.model.embed_norm.weight.data_ptr(),
            fold=_fold_readback(draft, target.lm_head.weight),
        )
        return receipt


def _fold_readback(draft, weight):
    import torch

    head = draft.model.markov_head
    stop = min(_FOLD_START + _BLOCK_ROWS, weight.shape[0])
    if (
        weight.dtype != torch.bfloat16
        or weight.shape[0] <= _FOLD_START
        or head.fold_weight is None
        or head.fold_bias is None
        or head.rnn_bias is None
        or head.fold_weight.shape != (weight.shape[0], head.markov_rank)
        or head.fold_bias.shape != (weight.shape[0],)
        or head.fold_weight.dtype != torch.bfloat16
        or head.fold_bias.dtype != torch.bfloat16
    ):
        raise ValueError("Missing or incompatible resident Inkling Mini Markov fold")

    rows = slice(_FOLD_START, stop)
    with torch.no_grad():
        # Reproduce the native fold's exact 4096-row FP64 GEMM shape. The
        # candidate is kept separate from its persistent BF16 destination.
        source = weight[rows].double()
        expected_weight = (source @ head.hidden_out.weight.double()).to(torch.bfloat16)
        expected_bias = (source @ head.hidden_out.bias.double()).to(torch.bfloat16)
        if not (
            torch.equal(head.fold_weight[rows], expected_weight)
            and torch.equal(head.fold_bias[rows], expected_bias)
            and torch.equal(head.rnn_bias, head.rnn_proj.bias.float())
            and torch.equal(
                draft.model.fuse_alpha,
                torch.softmax(draft.model.fuse_weight.float(), dim=-1).to(draft.model.fuse_alpha.dtype),
            )
        ):
            raise ValueError("Resident Inkling Mini Markov fold is stale or differs from the current target")

        sample = [_FOLD_START, min(_FOLD_START + _BLOCK_ROWS // 2, stop - 1), stop - 1]

        def digest(tensor):
            data = tensor[sample].contiguous().view(torch.uint8).cpu().numpy()
            return hashlib.sha256(data).hexdigest()

        return {
            "start_row": _FOLD_START,
            "stop_row": stop,
            "target_rows_sha256": digest(weight),
            "fold_weight_rows_sha256": digest(head.fold_weight),
            "fold_bias_rows_sha256": digest(head.fold_bias),
        }


def verify_production_worker(payload: dict, raw: Path, source: dict) -> tuple[str, int, str]:
    """Bind verified receipt metadata to the same worker over the attempt."""
    pid = payload.get("pid")
    host = payload.get("host")
    gpu = payload.get("gpu_uuid")
    if type(pid) is not int or pid < 1 or not isinstance(host, str) or not host or not isinstance(gpu, str) or not gpu:
        raise ValueError("Missing DSpark worker process/device identity")
    verify_worker(payload, {"pid": pid}, raw, source)
    fold = payload.get("fold")
    if (
        payload.get("shared_embedding_norm") is not True
        or not isinstance(fold, dict)
        or fold.get("start_row") != _FOLD_START
        or fold.get("stop_row") != _FOLD_START + _BLOCK_ROWS
        or any(
            not _is_sha256(fold.get(name))
            for name in ("target_rows_sha256", "fold_weight_rows_sha256", "fold_bias_rows_sha256")
        )
    ):
        raise ValueError("Missing DSpark embedding norm alias or target-dependent Markov fold evidence")
    return host, pid, gpu


def verify_worker(payload, placement, raw, source):
    expected = options(raw)
    expected.pop("method")
    expected.update(
        pid=placement["pid"],
        proposer="Inkling2DSparkSpeculator",
        draft_architecture="Inkling2DSparkModel",
        target_architecture="Inkling2LoopForRL",
        draft_layer_count=3,
        draft_block_size=8,
        target_layer_ids=FEATURE_LAYERS,
        draft_kv_dtypes=["torch.bfloat16"] * 3,
        draft_kv_initialized=True,
        shared_embedding=True,
        shared_lm_head=True,
        target_rejection_sampler="RejectionSampler",
        processed_logprobs=True,
        one_hot_draft_proposal=True,
        routed_experts=True,
        witness_sha256=source["witness_sha256"],
    )
    for key, value in expected.items():
        actual = payload.get(key)
        if actual != value or (type(value) in (bool, int) and type(value) is not type(actual)):
            raise ValueError(f"DSpark worker readback disagrees on {key}: {actual!r}")
    return payload
