"""Factory DSpark evidence gates generation and recovery independently of target checksums."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.rl.inkling2_serving_fixtures import factory_source as _source
from tests.rl.inkling2_serving_fixtures import factory_worker as _worker
from titaninfra.config import ExpertReplayConfig, MTPConfig, RLConfig, VLLMConfig
from titaninfra.rl.backends.vllm import inkling2_dspark
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.backends.vllm.weights import VLLMWeightClient
from titaninfra.rl.inkling2_draft import MINI_DRAFT_TENSOR_COUNT
from titaninfra.rl.services.generator import GeneratorQuarantinedError, GeneratorService, GeneratorVerificationError


def test_legacy_training_imports_use_the_shared_decoder_and_markov_head():
    from titaninfra.speculative import dspark
    from titaninfra.rl import inkling2_dspark as legacy
    from titaninfra.rl.inkling2_markov import Inkling2MarkovHead

    assert legacy.Inkling2DSparkDecoder is dspark.Inkling2DSparkDecoder
    assert legacy.Inkling2DraftBatch is dspark.Inkling2DraftBatch
    assert legacy.Inkling2MarkovHead is Inkling2MarkovHead is dspark.Inkling2MarkovHead
    assert legacy.packed_draft_batch is dspark.packed_draft_batch
    assert legacy.stack_target_taps is dspark.stack_target_taps


class _Client:
    def __init__(self, worker):
        self.calls = []
        self.label = "default"
        self.sleeping = False
        self.worker = worker
        self.checksums = {"only-target-weight": "born"}

    async def current_version(self):
        self.calls.append("label")
        return self.label

    async def checksum(self):
        self.calls.append("checksum")
        return self.checksums

    async def inkling2_dspark_identity(self):
        self.calls.append("draft")
        return self.worker

    async def pause(self, mode, *, clear_cache):
        assert mode == "wait" and clear_cache
        self.calls.append("pause")

    async def resume(self):
        self.calls.append("resume")

    async def sleep(self, *, level, mode):
        assert level == getattr(self, "sleep_level", 1) and mode == "wait"
        self.sleeping = True

    async def is_sleeping(self):
        return self.sleeping

    async def wake_up(self, tags):
        if tags == ("weights",):
            return False
        assert tags == ("kv_cache",)
        self.sleeping = False
        return True


def _service(path, binding=None, *, joint=False, cap=None, level=1):
    source = _source()
    client = _Client(_worker(path, source))
    client.sleep_level = level
    config = VLLMConfig(
        sleep_level=level,
        sleep_preserve_parameter_names=["visual.*", "draft.*"] if level == 2 else ["visual.*"],
        base_url="http://127.0.0.1:18091",
        inkling2_dspark="factory" if binding is None else "online",
        inkling2_joint_verification=joint,
        inkling2_dspark_verify_cap=cap,
        max_num_seqs=8,
        enforce_eager=True,
        enable_sleep_mode=True,
        enable_prefix_caching=True,
        async_scheduling=False,
    )
    service = GeneratorService(
        config,
        detokenize=lambda ids: "test",
        weight_client=client,
        sleep_client=client,
        expert_replay=ExpertReplayConfig(enabled=True),
        dspark_raw_path=str(path),
        dspark_source=source,
        draft_binding=binding,
        weights=SimpleNamespace(verification_mode="full", backend="nccl") if level == 2 else None,
    )
    return service, client


def _receipt(version):
    return SimpleNamespace(policy_version=version, weight_version=str(version))


def test_factory_born_and_level_one_commit_preserve_target_only_inventory(tmp_path):
    async def run():
        service, client = _service(tmp_path)
        await service.start()
        assert client.calls == ["label", "checksum", "draft", "label"]
        assert service._committed_checksums == {"only-target-weight": "born"}
        await service.pause(mode="wait", clear_cache=True)
        await service.hibernate()
        await service.wake_for_publish()
        client.label = "1"
        client.checksums = {"only-target-weight": "new"}
        await service.complete_wakeup()
        evidence = await service.verify_and_resume(1, _receipt(1))
        assert client.calls == ["label", "checksum", "draft", "label", "pause", "label", "checksum", "draft", "label"]
        assert evidence.checksum_count == 1
        assert evidence.changed == 1
        assert service._committed_checksums == client.checksums

    asyncio.run(run())


@pytest.mark.parametrize("field", ("fold", "witness_sha256", "shared_embedding_norm", "pid"))
def test_invalid_factory_receipt_quarantines_post_update_and_refuses_resume(tmp_path, field):
    async def run():
        service, client = _service(tmp_path)
        await service.start()
        await service.pause(mode="wait", clear_cache=True)
        client.label = "1"
        client.worker[field] = 26 if field == "pid" else None
        with pytest.raises(GeneratorVerificationError, match="Factory DSpark verification failed"):
            await service.verify_and_resume(1, _receipt(1))
        assert "resume" not in client.calls
        assert service._version == 0
        with pytest.raises(GeneratorQuarantinedError):
            await service.resume()

    asyncio.run(run())


def test_factory_born_and_checkpoint_restore_gate(tmp_path):
    async def run():
        failed, client = _service(tmp_path)
        client.worker["draft_kv_dtypes"] = ["torch.float8_e4m3fn"] * 3
        with pytest.raises(GeneratorVerificationError, match="draft_kv_dtypes"):
            await failed.start()
        with pytest.raises(GeneratorQuarantinedError):
            await failed.start()

        restored, client = _service(tmp_path)
        await restored.start()
        await restored.pause(mode="wait", clear_cache=True)
        client.label = "5"
        evidence = await restored.restore(5, _receipt(5))
        assert evidence.policy_version == 5
        assert client.calls[-4:] == ["checksum", "draft", "label", "resume"]

    asyncio.run(run())


def test_markov_fold_readback_recomputes_current_head_and_rejects_stale_fold(monkeypatch):
    monkeypatch.setattr(inkling2_dspark, "_BLOCK_ROWS", 4)
    monkeypatch.setattr(inkling2_dspark, "_FOLD_START", 0)
    weight = torch.arange(12).reshape(4, 3).to(torch.bfloat16)
    hidden = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.bfloat16).T.contiguous()
    bias = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
    rnn = torch.tensor([1, 2], dtype=torch.bfloat16)
    fuse = torch.tensor([[1, 2]], dtype=torch.bfloat16)
    head = SimpleNamespace(
        markov_rank=2,
        hidden_out=SimpleNamespace(weight=hidden, bias=bias),
        fold_weight=(weight.double() @ hidden.double()).to(torch.bfloat16),
        fold_bias=(weight.double() @ bias.double()).to(torch.bfloat16),
        rnn_proj=SimpleNamespace(bias=rnn),
        rnn_bias=rnn.float(),
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=head, fuse_weight=fuse, fuse_alpha=fuse.float().softmax(-1).to(torch.bfloat16)
        )
    )
    proof = inkling2_dspark._fold_readback(draft, weight)
    assert proof["stop_row"] == 4
    with pytest.raises(ValueError, match="stale"):
        inkling2_dspark._fold_readback(draft, weight + 1)


def test_dspark_identity_rpc_requires_exactly_one_worker():
    class Transport:
        results = [{"pid": 1}]

        async def request(self, method, path, *, json_body, query):
            assert (method, path) == ("POST", "/collective_rpc")
            assert json_body["method"] == "titaninfra_inkling2_dspark"
            return HttpResponse(status=200, headers={}, body=json.dumps({"results": self.results}).encode())

    transport = Transport()
    client = VLLMWeightClient(VLLMConfig(base_url="http://127.0.0.1:18091"), transport=transport)
    assert asyncio.run(client.inkling2_dspark_identity()) == {"pid": 1}
    transport.results += [{"pid": 2}]
    with pytest.raises(VLLMResponseError, match="one TP1"):
        asyncio.run(client.inkling2_dspark_identity())


def _online_receipt(binding, version, draft):
    receipt = _receipt(version)
    receipt.draft_export = {
        "basename": f"policy-{version}-draft-{draft}",
        "draft_receipt": {
            "policy_version": version,
            "draft_version": draft,
            "asset_sha256": inkling2_dspark.MTP_SHA256,
            "recipe_sha256": binding.recipe_sha256,
        },
        "manifest_sha256": "e" * 64,
        "model_sha256": binding.model_sha256,
    }
    return receipt


def test_online_pair_is_bound_across_pause_reuse_restore_and_all_replicas(monkeypatch, tmp_path):
    from dataclasses import asdict

    from titaninfra.rl.backends.vllm import inkling2_draft_update
    from titaninfra.rl.inkling2_draft_publication import DraftBinding
    from titaninfra.rl.services.generator_pool import GeneratorPool

    binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
    installs = []
    rechecks = []

    async def install(client, request):
        installs.append(request)
        assert request["draft_receipt"]["policy_version"] == int(client.label)
        return {"worker": client.worker, "resident_draft_sha256": "a" * 64}

    async def verify(client, request):
        rechecks.append(request)
        return {"worker": client.worker, "resident_draft_sha256": "a" * 64}

    monkeypatch.setattr(inkling2_draft_update, "install_online_draft", install)
    monkeypatch.setattr(inkling2_draft_update, "verify_online_draft", verify)

    async def run():
        service, client = _service(tmp_path, binding)
        await service.start()
        assert installs == [] and client.calls.count("draft") == 1
        for version in (1, 2):
            await service.pause(mode="wait")
            client.label = str(version)
            receipt = _online_receipt(binding, version, 1)
            proof = await service.verify_and_resume(version, receipt)
            assert proof.draft_pair == installs[-1]
            assert proof.inventory_sha256 == installs[-1]["target_inventory_sha256"]
            assert proof.draft_install_seconds >= 0
        await service.pause(mode="wait")
        await service.resume()
        assert rechecks == [installs[-1]]
        assert client.calls.count("draft") == 1

        fresh, other = _service(tmp_path, binding)
        await fresh.start()
        await fresh.pause(mode="wait")
        other.label = "2"
        restored = await fresh.restore(2, receipt)
        assert len(installs) == 3
        pool = GeneratorPool([service, fresh])
        aggregate = pool._aggregate([proof, restored])
        state = {
            "policy_version": 2,
            "weight_receipt": dict(vars(receipt), num_generators=2),
            "weight_verification": asdict(aggregate),
            "inkling2_mtp": receipt.draft_export["draft_receipt"],
        }
        assert binding.validate_barrier(state, 2) == proof.draft_pair
        single = dict(state, weight_receipt=dict(vars(receipt), num_generators=1), weight_verification=asdict(restored))
        assert binding.validate_barrier(single, 1) == restored.draft_pair
        original = single["weight_verification"]
        larger = dict(original, total_tensor_count=2, checksum_count=2, changed=1, unchanged=1)
        with pytest.raises(ValueError, match="committed checkpoint"):
            binding.validate_restored_pair(single, dict(single, weight_verification=larger), 1)
        with pytest.raises(ValueError, match="pool receipt"):
            binding.validate_barrier(dict(single, weight_verification=dict(original, replicas=[original])), 1)
        single["weight_verification"]["checksum_count"] = 0
        with pytest.raises(ValueError, match="generator-0"):
            binding.validate_barrier(single, 1)
        for bad in (replace(proof, draft_resident_sha256="e" * 64), replace(proof, draft_pair={})):
            with pytest.raises(RuntimeError, match="mismatch"):
                pool._aggregate([proof, bad])
        state["weight_verification"]["replicas"][1]["draft_pair"] = {}
        with pytest.raises(ValueError, match="generator-1"):
            binding.validate_barrier(state, 2)

    asyncio.run(run())


@pytest.mark.parametrize("method,version", [("verify_and_resume", 1), ("restore", 2)])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize(
    "count,accepted",
    [
        (None, False),
        (True, False),
        (float(MINI_DRAFT_TENSOR_COUNT), False),
        (MINI_DRAFT_TENSOR_COUNT - 1, False),
        (MINI_DRAFT_TENSOR_COUNT + 1, False),
        (MINI_DRAFT_TENSOR_COUNT, True),
    ],
)
def test_draft_rpc_count_gates_native_resume(tmp_path, method, version, joint, count, accepted):
    from titaninfra.rl.backends.vllm.inkling2_draft_update import _inventory_sha256
    from titaninfra.rl.inkling2_draft_publication import DraftBinding

    async def run():
        binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
        service, client = _service(tmp_path, binding, joint=joint)
        await service.start()
        await service.pause(mode="wait")
        client.label = str(version)
        client.checksums = {"only-target-weight": "a" * 64}
        client._config = service._config
        client._weight_transport = object()

        async def post(path, body, *, transport):
            assert path == "/collective_rpc" and transport is client._weight_transport
            recheck = body["method"] == "titaninfra_verify_inkling2_dspark"
            assert service._paused and client.calls.count("resume") == int(recheck)
            row = json.loads(body["args"][0])
            row.update(worker=client.worker, draft_sha256="d" * 64, resident_draft_sha256="e" * 64)
            if joint and not recheck:
                row.update(
                    target_checksums=client.checksums,
                    target_inventory_sha256=_inventory_sha256(client.checksums),
                    target_checksum_seconds=0.0,
                )
            if count is not None:
                row["verified_tensors"] = MINI_DRAFT_TENSOR_COUNT - 1 if recheck else count
            return {"results": [row]}

        client._post = post
        receipt = _online_receipt(binding, version, 1)
        transition = getattr(service, method)
        if accepted:
            proof = await transition(version, receipt)
            assert proof.draft_pair["draft_receipt"]["draft_version"] == 1
            assert client.calls.count("resume") == 1 and service._version == version
            await service.pause(mode="wait")
            with pytest.raises(GeneratorVerificationError, match="Invalid single-worker"):
                await service.resume()
        else:
            with pytest.raises(GeneratorVerificationError, match="Invalid single-worker"):
                await transition(version, receipt)
            assert service._version == 0 and service._draft_request is None
        assert service._paused
        with pytest.raises(GeneratorQuarantinedError):
            await service.resume()
        with pytest.raises(GeneratorQuarantinedError):
            await service.generate("sample", [1])
        with pytest.raises(GeneratorQuarantinedError):
            await service.probe(version)
        assert client.calls.count("resume") == int(accepted)

    asyncio.run(run())


@pytest.mark.parametrize("problem", ["missing", "stale", "model", "worker", "label", "partial"])
def test_online_rejects_wrong_publication_before_resume(monkeypatch, tmp_path, problem):
    from titaninfra.rl.backends.vllm import inkling2_draft_update
    from titaninfra.rl.inkling2_draft_publication import DraftBinding

    binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)

    async def install(client, request):
        if problem == "partial":
            raise ValueError("partial publication")
        if problem == "label":
            client.label = "2"
        worker = dict(client.worker, pid=999) if problem == "worker" else client.worker
        return {"worker": worker, "resident_draft_sha256": "a" * 64}

    monkeypatch.setattr(inkling2_draft_update, "install_online_draft", install)

    async def run():
        service, client = _service(tmp_path, binding)
        await service.start()
        await service.pause(mode="wait")
        client.label = "1"
        receipt = _online_receipt(binding, 1, 1)
        if problem == "missing":
            del receipt.draft_export
        elif problem == "stale":
            receipt.draft_export["draft_receipt"]["policy_version"] = 0
        elif problem == "model":
            receipt.draft_export["model_sha256"] = "a" * 64
        with pytest.raises((ValueError, GeneratorVerificationError), match="draft export|DSpark verification"):
            await service.verify_and_resume(1, receipt)
        with pytest.raises(GeneratorQuarantinedError):
            await service.resume()
        assert "resume" not in client.calls and service._version == 0 and service._paused

    asyncio.run(run())


@pytest.mark.parametrize("failure", [None, "keys", "digest", "version", "timing", "worker"])
def test_joint_target_scan_verifies_one_receipt_without_reusing_prior_state(tmp_path, monkeypatch, failure):
    from titaninfra.rl.backends.vllm import inkling2_draft_update as update
    from titaninfra.rl.inkling2_draft_publication import DraftBinding

    binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
    calls = []

    async def joint(client, export):
        assert "target_inventory_sha256" not in export
        calls.append(client.label)
        inventory = {"wrong" if failure == "keys" else "only-target-weight": client.label * 64}
        row = dict(
            export,
            target_checksums=inventory,
            target_inventory_sha256=update._inventory_sha256(inventory),
            target_checksum_seconds=0.0,
            resident_draft_sha256="a" * 64,
            worker=client.worker,
        )
        if failure == "digest":
            row["target_inventory_sha256"] = "e" * 64
        if failure == "worker":
            row["worker"] = dict(client.worker, pid=999)
        if failure == "version":
            client.label = "2"
        if failure == "timing":
            row["target_checksum_seconds"] = -1.0
        return row

    monkeypatch.setattr(update, "verify_target_and_install_draft", joint)

    async def run():
        service, client = _service(tmp_path, binding, joint=True)
        await service.start()
        for version in (1, 2):
            await service.pause(mode="wait")
            client.label = str(version)
            receipt = _online_receipt(binding, version, version)
            if failure:
                with pytest.raises(GeneratorVerificationError):
                    await service.verify_and_resume(version, receipt)
                assert "resume" not in client.calls
                with pytest.raises(GeneratorQuarantinedError):
                    await service.resume()
                return
            proof = await service.verify_and_resume(version, receipt)
            assert proof.inventory_sha256 == update._inventory_sha256({"only-target-weight": str(version) * 64})
            assert proof.draft_pair["target_inventory_sha256"] == proof.inventory_sha256
            assert proof.checksum_count == proof.changed == 1
            assert proof.draft_install_seconds >= proof.joint_rpc_wall_seconds >= proof.target_scan_seconds == 0
            assert proof.checksum_rpc_seconds == proof.joint_rpc_wall_seconds
        assert calls == ["1", "2"]
        assert client.calls.count("checksum") == 1  # Initial target before any publication.
        fresh, other = _service(tmp_path, binding, joint=True)
        await fresh.start()
        await fresh.pause(mode="wait")
        other.label = "2"
        restored = await fresh.restore(2, receipt)
        assert restored.draft_pair == proof.draft_pair
        assert calls == ["1", "2", "2"]

    asyncio.run(run())


@pytest.mark.parametrize("change", [None, "binding", "request_id"])
def test_online_completion_is_bound_to_its_serving_epoch(tmp_path, caplog, change):
    from titaninfra.rl.inkling2_draft_publication import DraftBinding

    async def run():
        service, _ = _service(tmp_path, DraftBinding(tmp_path, "b" * 64, "c" * 64))
        await service.start()

        async def generate(request_id, _tokens, **kwargs):
            if change == "binding":
                service._draft_request = {"draft_receipt": {"policy_version": 1, "draft_version": 1}}
            return SimpleNamespace(policy_version=0, request_id="other" if change == "request_id" else request_id)

        service._generate_client = SimpleNamespace(generate=generate)
        if change:
            with pytest.raises(GeneratorVerificationError, match="draft binding"):
                await service.generate("sample-1", [9])
            with pytest.raises(GeneratorQuarantinedError):
                await service.generate("sample-2", [9])
            return
        with caplog.at_level("INFO"):
            await service.generate("sample-1", [9])
        (message,) = [r.message for r in caplog.records if r.message.startswith("online_dspark_completion ")]
        receipt = json.loads(message.split(" ", 1)[1])
        assert receipt["request_id"] == "sample-1"
        assert receipt["policy_version"] == receipt["draft_version"] == 0
        assert receipt["worker"]["pid"] == 25
        assert receipt["manifest_sha256"] is None and receipt["resident_draft_sha256"] is None

    asyncio.run(run())


@pytest.mark.parametrize("schedule", [None, [[1, 7, 1]], [[1, 8, 2]], [[1, 8, True]]])
def test_capped_worker_must_keep_exact_schedule_at_publish(tmp_path, schedule):
    async def run():
        service, client = _service(tmp_path, cap=1)
        client.worker["num_speculative_tokens_per_batch_size"] = [[1, 8, 1]]
        await service.start()
        await service.pause(mode="wait", clear_cache=True)
        client.label = "1"
        client.worker["num_speculative_tokens_per_batch_size"] = schedule
        with pytest.raises(GeneratorVerificationError, match="schedule"):
            await service.verify_and_resume(1, _receipt(1))
        assert "resume" not in client.calls
        assert service._version == 0

    asyncio.run(run())


def test_unrequested_schedule_rejected_at_startup(tmp_path):
    service, client = _service(tmp_path)
    client.worker["num_speculative_tokens_per_batch_size"] = [[1, 8, 1]]
    with pytest.raises(GeneratorVerificationError, match="schedule"):
        asyncio.run(service.start())


def test_factory_retention_recipe(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_mtp_config

    mtp = MTPConfig(raw_model_path=str(tmp_path))
    cfg = build_mtp_config(mtp=mtp, rollout_draft="factory", sleep_level=2)
    assert cfg.generator_for_replica().factory_sleep_retention
    assert RLConfig.model_validate_json(cfg.model_dump_json()).generator_for_replica().sleep_level == 2
    for patterns in (["visual.*"], ["draft.*"], ["*"], ["visual.*", "draft.*", "model.*"]):
        data = cfg.model_dump()
        data["resources"]["sleep_preserve_parameter_names"] = patterns
        with pytest.raises(ValueError, match="level-2 retention") as error:
            RLConfig.model_validate(data)
        assert "resources.sleep_preserve_parameter_names" in str(error.value)
    data = cfg.model_dump()
    data["weights"]["verification_mode"] = "sampled"
    with pytest.raises(ValueError):
        RLConfig.model_validate(data)
    data = cfg.model_dump()
    data["weights"]["backend"] = "sparse_nccl"
    with pytest.raises(ValueError, match="NCCL"):
        RLConfig.model_validate(data)
    with pytest.raises(ValueError, match="factory"):
        build_mtp_config(mtp=mtp, rollout_draft="online", sleep_level=2)


@pytest.mark.parametrize("digest", ["a" * 64, "b" * 64, None])
def test_factory_retention_rechecked_before_commit(tmp_path, digest):
    async def run():
        service, client = _service(tmp_path, level=2)
        client.worker["retained_sha256"] = "a" * 64
        await service.start()
        await service.pause(mode="wait", clear_cache=True)
        await service.hibernate()
        await service.wake_for_publish()
        client.label = "1"
        client.worker["retained_sha256"] = digest
        client.checksums = {"only-target-weight": "new"}
        await service.complete_wakeup()
        if digest == "a" * 64:
            result = await service.verify_and_resume(1, _receipt(1))
            assert result.changed == 1
        else:
            with pytest.raises(GeneratorVerificationError, match="retained"):
                await service.verify_and_resume(1, _receipt(1))
            assert service._quarantined

    asyncio.run(run())


def test_factory_retention_missing_at_birth(tmp_path):
    service, _ = _service(tmp_path, level=2)
    with pytest.raises(GeneratorVerificationError, match="retained"):
        asyncio.run(service.start())
    assert service._quarantined
