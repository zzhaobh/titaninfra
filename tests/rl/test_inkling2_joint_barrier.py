"""Online target and draft admission barriers with in-process services and fake vLLM transport."""

import asyncio
import json
from dataclasses import asdict, fields, replace
from unittest.mock import AsyncMock

import pytest

from tests.rl.vllm_response_support import _tokens_response
from titaninfra.config import ExpertReplayConfig, GRPOConfig, ScheduleMode, VLLMConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.backends.vllm.inkling2_draft_update import _inventory_sha256
from titaninfra.rl.inkling2_draft import MINI_DRAFT_TENSOR_COUNT
from titaninfra.rl.inkling2_draft_publication import DraftBinding, DraftVerification
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState, SyncController
from titaninfra.rl.services.generator import GeneratorService, GeneratorStateError, GeneratorVerificationError
from titaninfra.rl.services.generator_pool import GeneratorPool
from titaninfra.rl.services.trainer import DraftPublishReceipt
from titaninfra.rl.types import WeightVerification

from .test_inkling2_dspark import _Client, _online_receipt, _source, _worker
from .test_sync_controller import _group


class _ReplicaTransport(_Client):
    def __init__(self, config, worker, failure, *, staged):
        super().__init__(worker)
        self._config = config
        self._weight_transport = object()
        self.failure = failure
        self.scan_count = 0
        self.requests = []
        self.staged = staged

    async def _post(self, path, body, *, transport):
        assert path == "/collective_rpc"
        assert transport is self._weight_transport
        assert body["method"] == "titaninfra_verify_target_and_install_inkling2_dspark"
        (export,) = map(json.loads, body["args"])
        assert "target_inventory_sha256" not in export
        assert not self.sleeping and self.label == str(export["draft_receipt"]["policy_version"])
        assert self.service._sleep_phase.value == ("ready_to_commit" if self.staged else "awake")
        assert self.service._paused
        self.scan_count += 1
        checksums = {"only-target-weight": ("b" if self.failure == "target" else "a") * 64}
        row = dict(
            export,
            target_checksums=checksums,
            target_inventory_sha256=_inventory_sha256(checksums),
            target_checksum_seconds=0.0,
            resident_draft_sha256=("d" if self.failure == "draft" else "c") * 64,
            draft_sha256="e" * 64,
            verified_tensors=MINI_DRAFT_TENSOR_COUNT - 1 if self.failure == "partial" else MINI_DRAFT_TENSOR_COUNT,
            worker=self.worker,
        )
        if self.failure == "stale":
            row["draft_receipt"] = dict(export["draft_receipt"], policy_version=0)
        return {"results": [] if self.failure == "missing" else [row]}

    async def request(self, method, path, *, json_body):
        assert (method, path) == ("POST", "/inference/v1/generate")
        self.requests.append(json_body["request_id"])
        body = _tokens_response(
            request_id=json_body["request_id"],
            token_ids=(11,),
            logprobs=(-0.1,),
            weight_versions=[{"version": self.label, "start": 0, "end": 1}],
        )
        return HttpResponse(status=200, headers={}, body=json.dumps(body).encode())


class _Trainer:
    def __init__(self, replicas, receipt):
        self.replicas = replicas
        self.receipt = receipt
        self.saved = []
        self.published = []

    async def train(self, groups, expected_version):
        assert expected_version == 0 and len(groups) == 1
        assert all(replica.sleeping for replica in self.replicas)
        return 1

    async def publish_weights(self, version):
        assert version == 1
        self.published.append(version)
        for replica in self.replicas:
            assert replica.sleeping
            assert replica.service._sleep_phase.value == "weights_awake"
            replica.label = str(version)
        return self.receipt

    async def save_checkpoint(self, state, *, optimizer_updated):
        assert optimizer_updated
        assert all(replica.requests == ["rl-probe-v1-1"] for replica in self.replicas)
        self.saved.append(state)


@pytest.mark.parametrize("method", ["verify_and_resume", "restore"])
@pytest.mark.parametrize("replicas", [1, 8])
@pytest.mark.parametrize("fault", [None, "target_only", "unsolicited", "different", "resident", "scan", "digest"])
def test_pool_rejects_unanimous_partial_pair(tmp_path, method, replicas, fault):
    binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
    receipt = _online_receipt(binding, 2, 1)
    receipt.num_generators = replicas
    target = WeightVerification(
        policy_version=2,
        previous_policy_version=0 if method == "restore" else 1,
        weight_version="2",
        checksum_count=1,
        total_tensor_count=1,
        last_full_verified_version=2,
        changed=1,
        unchanged=0,
        changed_keys=("target",),
        added=(),
        removed=(),
        inventory_sha256="a" * 64,
    )
    request = binding.request(receipt.draft_export, 2, target.inventory_sha256)
    reply = DraftVerification.from_target(target, request, 0.1, "d" * 64)
    if fault == "target_only":
        reply = target
    elif fault == "unsolicited":
        del receipt.draft_export
    elif fault == "different":
        reply = replace(reply, draft_pair=dict(request, manifest_sha256="f" * 64))
    elif fault == "resident":
        reply = replace(reply, draft_resident_sha256=None)
    elif fault == "scan":
        reply = replace(reply, total_tensor_count=2)
    elif fault == "digest":
        reply = replace(reply, inventory_sha256="f" * 64)
    generators = [AsyncMock() for _ in range(replicas)]
    for index, replica in enumerate(generators):
        getattr(replica, method).return_value = reply
        replica.activate_pair.return_value = 0.01 * (index + 1)
    transition = getattr(GeneratorPool(generators), method)
    if fault:
        with pytest.raises(RuntimeError, match="generator-0"):
            asyncio.run(transition(2, receipt))
    else:
        verified = asyncio.run(transition(2, receipt))
        assert verified.checksum_count == replicas
        assert (verified if replicas == 1 else verified.replicas[0]).draft_pair == request
        if replicas > 1:
            assert verified.resume_rpc_seconds == 0.01 * replicas
            assert [row.resume_rpc_seconds for row in verified.replicas] == [0.01 * (i + 1) for i in range(replicas)]
    deferred = replicas > 1 and hasattr(receipt, "draft_export")
    kwargs = {"defer_admission": True} if deferred else {}
    for replica in generators:
        getattr(replica, method).assert_awaited_once_with(2, receipt, **kwargs)
        if deferred and not fault:
            replica.activate_pair.assert_awaited_once_with(2, target.inventory_sha256, "d" * 64)
        else:
            replica.activate_pair.assert_not_awaited()


async def _joint_replicas(tmp_path, binding, count, version, *, staged=False, failure=None, recovering=False):
    source = _source()
    replicas = []
    for rank in range(count):
        config = VLLMConfig(
            base_url=f"http://127.0.0.1:{18091 + rank}",
            inkling2_dspark="online",
            inkling2_joint_verification=True,
            enforce_eager=True,
            enable_sleep_mode=True,
            enable_prefix_caching=True,
            async_scheduling=False,
        )
        worker = dict(_worker(tmp_path, source), pid=25 + rank, gpu_uuid=f"gpu-{rank}")
        replica = _ReplicaTransport(config, worker, failure if rank == count - 1 else None, staged=staged)
        replica.service = GeneratorService(
            config,
            detokenize=lambda _ids: "probe",
            weight_client=replica,
            sleep_client=replica,
            generate_client=VLLMGenerateClient(
                config.model_copy(update={"policy_version": version, "expected_weight_version": str(version)}),
                transport=replica,
            ),
            expert_replay=ExpertReplayConfig(enabled=True),
            dspark_raw_path=str(tmp_path),
            dspark_source=source,
            draft_binding=binding,
        )
        replicas.append(replica)
    startup = {"admission_version": version} if recovering else {}
    await asyncio.gather(*(replica.service.start(**startup) for replica in replicas))
    receipt = DraftPublishReceipt(
        policy_version=version,
        weight_version=str(version),
        backend="nccl",
        num_parameters=1,
        sender_rank=0,
        timings={},
        num_generators=count,
        draft_export=_online_receipt(binding, version, 1).draft_export,
    )
    return replicas, receipt


async def _assert_blocked(replica, version):
    service = replica.service
    with pytest.raises(GeneratorStateError):
        await service.generate("early", (1,))
    with pytest.raises(GeneratorStateError):
        await service.probe(version)
    with pytest.raises(GeneratorStateError):
        await service.resume()
    assert service._paused and service._version == 0
    assert not replica.requests and "resume" not in replica.calls


@pytest.mark.parametrize("method,version", [("verify_and_resume", 1), ("restore", 2)])
@pytest.mark.parametrize("outcome", ["success", "partial", "draft", "cancel"])
def test_fast_replica_waits_for_entire_online_pair(tmp_path, monkeypatch, method, version, outcome):
    async def run():
        binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
        (fast, slow), receipt = await _joint_replicas(tmp_path, binding, 2, version, failure=outcome)
        pool = GeneratorPool([fast.service, slow.service])
        await pool.pause(mode="wait")
        fast.label = slow.label = str(version)

        # Both events are required. The first service has returned its actual
        # evidence while the second worker has not installed the draft yet.
        prepared, entered, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        verify = getattr(fast.service, method)
        install = slow._post

        async def observe(*args, **kwargs):
            proof = await verify(*args, **kwargs)
            prepared.set()
            return proof

        async def hold(*args, **kwargs):
            entered.set()
            await release.wait()
            return await install(*args, **kwargs)

        monkeypatch.setattr(fast.service, method, observe)
        monkeypatch.setattr(slow, "_post", hold)
        task = asyncio.create_task(getattr(pool, method)(version, receipt))
        await asyncio.gather(prepared.wait(), entered.wait())
        assert not task.done() and (fast.scan_count, slow.scan_count) == (1, 0)
        for replica in (fast, slow):
            await _assert_blocked(replica, version)

        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert slow.scan_count == 0
        elif outcome in ("partial", "draft"):
            release.set()
            with pytest.raises(RuntimeError, match="generator-1"):
                await task
            assert slow.scan_count == 1
        else:
            release.set()
            proof = await task
            assert proof.policy_version == version and proof.checksum_count == 2
            probes = await pool.probe(version)
            for rank, replica in enumerate((fast, slow)):
                request_id = f"rollout-{rank}"
                reply = await pool.generate(request_id, (1,))
                assert reply.policy_version == probes[rank].policy_version == version
                assert reply.weight_version_spans == ((0, 1, version),)
                assert replica.requests == [probes[rank].request_id, request_id]
                assert replica.calls.count("resume") == 1
            return

        for replica in (fast, slow):
            await _assert_blocked(replica, version)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("drift", [False, True])
def test_restore_compares_checkpoint_before_admission(tmp_path, count, drift):
    async def run():
        binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
        replicas, receipt = await _joint_replicas(tmp_path, binding, count, 2, recovering=True)
        pool = GeneratorPool([r.service for r in replicas])
        for replica in replicas:
            await _assert_blocked(replica, 0)
            for attempt in (
                replica.service.restore(2, receipt),
                replica.service.restore(1, receipt, defer_admission=True),
                replica.service.verify_and_resume(1, receipt, defer_admission=True),
            ):
                with pytest.raises(GeneratorStateError, match="pending pool verification"):
                    await attempt
            replica.label = "2"
        checked = []

        def check_pair(verification):
            assert all(r.service._paused and "resume" not in r.calls for r in replicas)
            restored = dict(
                policy_version=2,
                inkling2_mtp=receipt.draft_export["draft_receipt"],
                weight_receipt=asdict(receipt),
                weight_verification=asdict(verification),
            )
            saved = asdict(verification)
            if drift:
                for row in saved.get("replicas", (saved,)):
                    row["draft_resident_sha256"] = "f" * 64
            checked.append(verification.policy_version)
            binding.validate_restored_pair(dict(restored, weight_verification=saved), restored, count)

        if drift:
            with pytest.raises(ValueError, match="committed checkpoint"):
                await pool.restore(2, receipt, check_pair=check_pair)
            for replica in replicas:
                await _assert_blocked(replica, 2)
        else:
            proof = await pool.restore(2, receipt, check_pair=check_pair)
            assert proof.policy_version == 2 and proof.checksum_count == count
            assert all(r.calls.count("resume") == 1 and not r.service._paused for r in replicas)
        assert checked == [2]

    asyncio.run(run())


@pytest.mark.parametrize("wrong", ["version", "target", "draft"])
def test_activation_requires_the_prepared_pair(tmp_path, wrong):
    async def run():
        binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
        (replica, _), receipt = await _joint_replicas(tmp_path, binding, 2, 1)
        service = replica.service
        await service.pause(mode="wait")
        replica.label = "1"
        proof = await service.verify_and_resume(1, receipt, defer_admission=True)
        with pytest.raises(GeneratorVerificationError, match="pool activation"):
            await service.activate_pair(
                2 if wrong == "version" else 1,
                "f" * 64 if wrong == "target" else proof.inventory_sha256,
                "f" * 64 if wrong == "draft" else proof.draft_resident_sha256,
            )
        with pytest.raises(GeneratorStateError):
            await service.activate_pair(1, proof.inventory_sha256, proof.draft_resident_sha256)
        await _assert_blocked(replica, 1)

    asyncio.run(run())


@pytest.mark.parametrize("failure", [None, "target", "draft", "stale", "missing", "stripped", "partial"])
def test_eight_joint_receipts_gate_controller_commit(tmp_path, failure):
    async def run():
        binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
        replicas, receipt = await _joint_replicas(tmp_path, binding, 8, 1, staged=True, failure=failure)
        trainer = _Trainer(replicas, receipt)
        pool = GeneratorPool([replica.service for replica in replicas])
        if failure == "stripped":
            original = pool._fan_out

            async def strip_pair(method, *args, **kwargs):
                results = await original(method, *args, **kwargs)
                if method != "verify_and_resume":
                    return results
                return [
                    WeightVerification(**{f.name: getattr(row, f.name) for f in fields(WeightVerification)})
                    for row in results
                ]

            pool._fan_out = strip_pair
        controller = SyncController(
            None,
            trainer,
            pool,
            GRPOConfig(
                group_size=2,
                num_prompts_per_step=1,
                clip_epsilon=0.2,
                kl_coef=0.0,
                normalize_advantage=True,
                advantage_epsilon=1e-6,
                loss_reduction="token_mean",
            ),
            schedule=ScheduleMode.COLOCATED_SLEEP,
        )
        groups = [_group("sample", "group", (0.0, 1.0), 0)]
        result = await controller.commit_saved_groups(groups)

        assert trainer.published == [1]
        assert all(replica.scan_count == 1 for replica in replicas)
        assert all(replica.calls.count("checksum") == 1 for replica in replicas)  # Born inventory.
        assert all("resume" not in replica.calls for replica in replicas)  # Staged wake.
        if failure:
            assert result.state is RunState.FAILED
            expected = "verification mismatch" if failure in ("target", "draft") else "invalid single-worker"
            if failure == "stripped":
                assert result.error and "generator-0" in result.error and "draft" in result.error.lower()
            else:
                assert result.error and "generator-7" in result.error and expected in result.error.lower()
            assert result.committed_version == controller._version == 0
            if failure == "partial":
                failed = replicas[-1].service
                assert failed._quarantined and failed._paused and failed._version == 0
            assert not trainer.saved
            assert all(not replica.requests for replica in replicas)
            with pytest.raises(ControllerStateError, match="FAILED"):
                await controller.commit_saved_groups(groups)
        else:
            assert result.state is RunState.COMMITTED
            assert result.committed_version == controller._version == 1
            assert len(trainer.saved) == 1
            persisted = trainer.saved[0]["weight_verification"]
            rows = persisted["replicas"]
            assert [row["generator_index"] for row in rows] == list(range(8))
            assert all(row["draft_pair"]["target_inventory_sha256"] == persisted["inventory_sha256"] for row in rows)
            assert {row["draft_resident_sha256"] for row in rows} == {"c" * 64}
            assert all(row["target_scan_seconds"] == 0 for row in rows)
            assert all(row["checksum_rpc_seconds"] == row["joint_rpc_wall_seconds"] for row in rows)
            _check_persisted_pair(binding, trainer.saved[0])

    asyncio.run(run())


def _check_persisted_pair(binding, state):
    """A full label cannot certify a partial scan, even with the original inventory digest."""
    saved = json.loads(json.dumps(state))
    proof = saved["weight_verification"]
    rows = proof["replicas"]
    saved["inkling2_mtp"] = saved["weight_receipt"]["draft_export"]["draft_receipt"]
    assert binding.validate_barrier(saved, 8) == rows[0]["draft_pair"]

    def reject(changed, replicas=8):
        with pytest.raises(ValueError):
            binding.validate_barrier(dict(saved, weight_verification=changed), replicas)

    for defect in (
        {"checksum_count": 0},
        {"total_tensor_count": 2},
        {"changed": -1, "unchanged": 2},
        {"checksum_count": True},
        {"last_full_verified_version": True},
    ):
        partial = dict(rows[-1], **defect)
        reject(dict(proof, replicas=[*rows[:-1], partial]))
    reject(dict(proof, replicas=rows[:-1]))
    reject(dict(proof, checksum_count=7, total_tensor_count=7, changed=7, unchanged=0))
    reject(dict(proof, verification_mode="sampled"))
    reject(dict(proof, weight_version="0"))
    reject(dict(proof, replicas=[*rows[:-1], dict(rows[-1], generator_index=6)]))
    with pytest.raises(ValueError, match="generator count"):
        binding.validate_barrier(dict(saved, weight_receipt=dict(saved["weight_receipt"], num_generators=7)), 8)
    larger = dict(rows[-1], total_tensor_count=2, checksum_count=2, unchanged=1)
    reject(dict(proof, replicas=[*rows[:-1], larger], total_tensor_count=9, checksum_count=9, unchanged=1))
    for key in ("weight_receipt", "weight_verification"):
        with pytest.raises(ValueError):
            binding.validate_barrier({**saved, key: None}, 8)
    fresh_rows = [dict(row, changed=0, unchanged=1) for row in rows]
    fresh = dict(proof, replicas=fresh_rows, changed=0, unchanged=8)
    binding.validate_restored_pair(saved, dict(saved, weight_verification=fresh), 8)
    complete_rows = [dict(row, total_tensor_count=2, checksum_count=2, changed=1, unchanged=1) for row in rows]
    complete = dict(proof, replicas=complete_rows, total_tensor_count=16, checksum_count=16, changed=8, unchanged=8)
    with pytest.raises(ValueError, match="committed checkpoint"):
        binding.validate_restored_pair(saved, dict(saved, weight_verification=complete), 8)
    drift = [dict(row, draft_resident_sha256="f" * 64) for row in rows]
    with pytest.raises(ValueError, match="committed checkpoint"):
        binding.validate_restored_pair(saved, dict(saved, weight_verification=dict(proof, replicas=drift)), 8)
    assert binding.validate_barrier(saved, 8) == rows[0]["draft_pair"]
