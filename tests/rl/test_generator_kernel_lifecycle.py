"""Exercise the managed generator through the real vLLM weight client's HTTP boundary."""

import asyncio
import json
from dataclasses import replace

import pytest

from tests.rl.test_generator_kernels import _receipt as _worker
from tests.rl.test_generator_kernels import _recipe, _request
from tests.rl.test_generator_service import _completion, _receipt
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.services.generator import (
    GeneratorQuarantinedError,
    GeneratorRolloutPolicyError,
    GeneratorService,
    GeneratorVerificationError,
)
from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding


class _Server:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.version = 0
        self.paths = []

    async def request(self, method, path, *, json_body=None, query=None):
        self.paths.append(path)
        if path == "/weight_info":
            payload = {"weight_version": str(self.version or "default")}
        elif path == "/weight_checker":
            payload = {"checksums": {"weight": str(self.version)}}
        elif path == "/collective_rpc":
            assert method == "POST" and json_body["method"] == "titaninfra_qwen3_swiglu"
            assert 0 < json_body["timeout"] <= 30
            await asyncio.sleep(0)
            reply = next(self.replies)
            if isinstance(reply, BaseException):
                raise reply
            payload = {"results": reply}
        else:
            assert path in ("/pause", "/resume")
            payload = {}
        return HttpResponse(200, {}, json.dumps(payload).encode())

    async def generate(self, request_id, token_ids, **kwargs):
        result = _completion(request_id, self.version)
        return replace(result, weight_version_spans=((0, len(result.token_ids), self.version),))


def _service(*replies, enabled=True):
    recipe = _recipe()
    client = recipe.generator_for_replica(0)
    binding = None
    if enabled:
        _request(recipe)
        binding = GeneratorKernelBinding.from_config(recipe)
    server = _Server(replies)
    return GeneratorService(
        client,
        detokenize=str,
        weight_client=VLLMWeightClient(client, transport=server),
        generate_client=server,
        kernel_binding=binding,
    ), server


@pytest.mark.parametrize("version", [1, 17])
def test_one_readback_per_policy_boundary_including_direct_restore(version):
    async def exercise():
        service, server = _service([_worker()], [_worker(calls=4)], [_worker(1)], [_worker(1, 2)])
        await service.start()
        await asyncio.gather(service.generate("a", [1]), service.generate("b", [2]))
        await service.probe(0)
        assert server.paths.count("/collective_rpc") == 2
        await service.pause()
        server.version = version
        verify = service.restore if version > 1 else service.verify_and_resume
        await verify(version, _receipt(version))
        assert server.paths[-3:] == ["/weight_checker", "/collective_rpc", "/resume"]
        await service.probe(version)
        await service.generate("c", [3])
        assert server.paths.count("/collective_rpc") == 4

    asyncio.run(exercise())


def test_no_request_never_queries_the_worker():
    async def exercise():
        service, server = _service(enabled=False)
        await service.start()
        await service.probe(0)
        await service.pause()
        server.version = 1
        await service.verify_and_resume(1, _receipt(1))
        await service.probe(1)
        assert "/collective_rpc" not in server.paths

    asyncio.run(exercise())


@pytest.mark.parametrize("reply", [None, [], [_worker(calls=1)], [_worker(1)]])
def test_missing_or_used_born_worker_is_quarantined(reply):
    async def exercise():
        service, _ = _service(reply)
        with pytest.raises(GeneratorVerificationError):
            await service.start()
        with pytest.raises(GeneratorQuarantinedError):
            await service.start()

    asyncio.run(exercise())


@pytest.mark.parametrize("reply", [_worker(), _worker(2), _worker(1, pid=99), _worker(1, calls=4)])
def test_bad_refresh_never_resumes(reply):
    async def exercise():
        service, server = _service([_worker()], [reply])
        await service.start()
        await service.pause()
        server.version = 1
        with pytest.raises(GeneratorVerificationError):
            await service.verify_and_resume(1, _receipt(1))
        assert "/resume" not in server.paths
        with pytest.raises(GeneratorQuarantinedError):
            await service.resume()

    asyncio.run(exercise())


def test_no_new_calls_rejects_concurrent_completions_after_publication():
    async def exercise():
        service, server = _service([_worker()], [_worker(1)], [_worker(1)])
        await service.start()
        await service.pause()
        server.version = 1
        await service.verify_and_resume(1, _receipt(1))
        errors = await asyncio.gather(service.probe(1), service.probe(1), return_exceptions=True)
        assert isinstance(errors[0], GeneratorRolloutPolicyError)
        assert isinstance(errors[1], GeneratorQuarantinedError)
        assert server.paths.count("/collective_rpc") == 3

    asyncio.run(exercise())


def test_cancelled_refresh_does_not_resume_or_consume_the_version():
    async def exercise():
        service, server = _service([_worker()], asyncio.CancelledError(), [_worker(1)])
        await service.start()
        await service.pause()
        server.version = 1
        with pytest.raises(asyncio.CancelledError):
            await service.verify_and_resume(1, _receipt(1))
        assert "/resume" not in server.paths
        await service.verify_and_resume(1, _receipt(1))
        assert server.paths.count("/resume") == 1

    asyncio.run(exercise())


def test_failed_worker_transport_cannot_admit_the_first_completion():
    async def exercise():
        service, _ = _service([_worker()], TimeoutError("worker read timeout"))
        await service.start()
        with pytest.raises(GeneratorRolloutPolicyError, match="worker read timeout"):
            await service.probe(0)
        with pytest.raises(GeneratorQuarantinedError):
            await service.probe(0)

    asyncio.run(exercise())


def test_explain_generator_request_after_warmup_and_restore(caplog):
    from tests.rl.test_qwen3_chat_renderer import _chat_config
    from titaninfra.config import ClusterConfig, FusedSwiGLU, KernelConfig, preflight
    from titaninfra.planning.resolution import RuntimeReceipt

    cfg = _chat_config()
    cfg.train.steps = 20
    cfg.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    cluster = ClusterConfig(gpus_per_node=2)
    plan = preflight(rl=cfg, cluster=cluster)
    original = plan.to_json()

    def read(observed=None):
        compilation = plan.explain(rl=cfg, observed=observed).compilation
        assert compilation.kernel_overrides[0].status == "pending"
        return compilation.generator_kernel_overrides[0]

    def records(name):
        return [json.loads(m.removeprefix(name + " ")) for m in caplog.messages if m.startswith(name + " ")]

    async def exercise():
        replies = [[dict(_worker(refresh, calls), warmup_calls=9)] for refresh, calls in [(0, 0), (0, 2), (1, 0), (1, 3)]]
        service, server = _service(*replies)
        await service.start()
        assert not records("generator_kernel_request")
        await service.probe(0)
        await service.pause()
        server.version = 17
        await service.restore(17, _receipt(17))
        await asyncio.gather(service.generate("real", [1]), service.generate("next", [2]))
        assert server.paths.count("/collective_rpc") == 4

    caplog.set_level("INFO")
    asyncio.run(exercise())
    startup, used, refreshed, after = records("generator_kernel_verified")
    born, restored = records("generator_kernel_request")
    assert born["previous"] == startup and born["current"] == used
    assert restored["previous"] == refreshed and restored["current"] == after
    assert read().status == "pending"
    actual = RuntimeReceipt(
        rank=0, recipe_sha256=plan.recipe_sha256, generator_replica=0,
        generator_policy_version=17, generator_kernel_overrides=restored,
    )
    item = read(actual)
    assert (item.status, item.policy_version, item.request_id, item.calls) == ("verified", 17, "real", 3)
    probe = read(replace(actual, generator_policy_version=0, generator_kernel_overrides=born))
    assert probe.calls == 2 and probe.request_id.startswith("rl-probe-")
    higher = dict(restored, policy_version=21, weight_version=21)
    for change in (
        {"recipe_sha256": None}, {"recipe_sha256": "other"}, {"generator_replica": True},
        {"generator_replica": 1}, {"generator_policy_version": 1}, {"generator_policy_version": None},
        {"generator_kernel_overrides": None},
        {"generator_policy_version": 21, "generator_kernel_overrides": higher},
    ):
        with pytest.raises(ValueError):
            read(replace(actual, **change))
    for bad in (
        startup, used, dict(restored, previous=after), dict(restored, current=refreshed),
        dict(restored, previous=startup, current=used),
        dict(restored, current=dict(after, pid=999)), dict(restored, previous=startup),
        dict(restored, current=dict(after, warmup_calls=10)), dict(restored, current=dict(after, hidden_size=2048)),
        dict(restored, weight_version=1), dict(restored, weight_version=None),
        dict(restored, request_id=""), dict(restored, completion_tokens=0), dict(restored, policy_version=True),
    ):
        with pytest.raises(ValueError):
            read(replace(actual, generator_kernel_overrides=bad))
    assert plan.to_json() == original
    cfg.model.kernels = KernelConfig()
    normal = preflight(rl=cfg, cluster=cluster)
    assert normal.explain(rl=cfg).compilation.generator_kernel_overrides == ()
    with pytest.raises(ValueError):
        normal.explain(rl=cfg, observed=replace(actual, recipe_sha256=normal.recipe_sha256))
