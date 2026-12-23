"""Eight-replica controller barrier with in-process services and fake vLLM transport."""

import asyncio
import json

import pytest

from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.backends.vllm.inkling2_draft_update import _inventory_sha256
from titaninfra.rl.config import GRPOConfig, ScheduleMode
from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.inkling2_draft_publication import DraftBinding
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState, SyncController
from titaninfra.rl.services.generator import GeneratorService
from titaninfra.rl.services.generator_pool import GeneratorPool
from titaninfra.rl.services.trainer import DraftPublishReceipt

from .test_inkling2_dspark import _Client, _online_receipt, _source, _worker
from .test_sync_controller import _completion, _group


class _ReplicaTransport(_Client):
    def __init__(self, config, worker, failure):
        super().__init__(worker)
        self._config = config
        self._weight_transport = object()
        self.failure = failure
        self.scan_count = 0
        self.probes = []

    async def _post(self, path, body, *, transport):
        assert path == "/collective_rpc"
        assert transport is self._weight_transport
        assert body["method"] == "titaninfra_verify_target_and_install_inkling2_dspark"
        (export,) = map(json.loads, body["args"])
        assert "target_inventory_sha256" not in export
        assert not self.sleeping and self.label == "1"
        assert self.service._sleep_phase.value == "ready_to_commit"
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
            verified_tensors=1,
            worker=self.worker,
        )
        if self.failure == "stale":
            row["draft_receipt"] = dict(export["draft_receipt"], policy_version=0)
        return {"results": [] if self.failure == "missing" else [row]}

    async def generate(self, request_id, _token_ids, **_kwargs):
        assert request_id.startswith("rl-probe-v1-")
        self.probes.append(request_id)
        return _completion(request_id, int(self.label))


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
        assert all(len(replica.probes) == 1 for replica in self.replicas)
        self.saved.append(state)


@pytest.mark.parametrize("failure", [None, "target", "draft", "stale", "missing"])
def test_eight_joint_receipts_gate_controller_commit(tmp_path, failure):
    async def run():
        source = _source()
        binding = DraftBinding(tmp_path, "b" * 64, "c" * 64)
        replicas = []
        for rank in range(8):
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
            replica = _ReplicaTransport(config, worker, failure if rank == 7 else None)
            replica.service = GeneratorService(
                config,
                detokenize=lambda _ids: "probe",
                weight_client=replica,
                sleep_client=replica,
                generate_client=replica,
                expert_replay=ExpertReplayConfig(enabled=True),
                dspark_raw_path=str(tmp_path),
                dspark_source=source,
                draft_binding=binding,
            )
            replicas.append(replica)
        await asyncio.gather(*(replica.service.start() for replica in replicas))
        receipt = DraftPublishReceipt(
            policy_version=1,
            weight_version="1",
            backend="nccl",
            num_parameters=1,
            sender_rank=0,
            timings={},
            num_generators=8,
            draft_export=_online_receipt(binding, 1, 1).draft_export,
        )
        trainer = _Trainer(replicas, receipt)
        pool = GeneratorPool([replica.service for replica in replicas])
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
            assert result.error and "generator-7" in result.error and expected in result.error.lower()
            assert result.committed_version == controller._version == 0
            assert not trainer.saved
            assert all(not replica.probes for replica in replicas)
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

    asyncio.run(run())
