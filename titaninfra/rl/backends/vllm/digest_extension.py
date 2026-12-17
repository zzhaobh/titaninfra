"""Opt-in vLLM 0.33.1 worker and HTTP hooks for the private dev-mode server."""

import hashlib
import logging

from starlette.responses import JSONResponse

logger = logging.getLogger("vllm.titaninfra.digest")


class DigestWorker:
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
