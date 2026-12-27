from dataclasses import replace

import pytest

from titaninfra.rl.scheduling.stream_commit import (
    restore_async_group_state,
    verify_stream_publication,
)
from titaninfra.rl.services.trainer import WeightPublishReceipt
from titaninfra.rl.types import Completion, PoolWeightVerification, WeightVerification


def publication():
    receipt = WeightPublishReceipt(
        policy_version=2,
        weight_version="2",
        backend="nccl",
        num_parameters=2,
        sender_rank=0,
        timings={},
        num_generators=2,
    )
    receiver = WeightVerification(
        policy_version=2,
        previous_policy_version=1,
        weight_version="2",
        checksum_count=2,
        changed=1,
        unchanged=1,
        changed_keys=("layer",),
        added=(),
        removed=(),
        total_tensor_count=2,
        last_full_verified_version=2,
        inventory_sha256="a" * 64,
    )
    pool = PoolWeightVerification(
        policy_version=2,
        previous_policy_version=1,
        weight_version="2",
        checksum_count=4,
        changed=2,
        unchanged=2,
        changed_keys=("generator-0:layer", "generator-1:layer"),
        added=(),
        removed=(),
        total_tensor_count=4,
        last_full_verified_version=2,
        inventory_sha256="a" * 64,
        replicas=(replace(receiver, generator_index=0), replace(receiver, generator_index=1)),
    )
    probe = Completion(
        token_ids=(3,),
        behavior_logprobs=(-0.25,),
        finish_reason="stop",
        policy_version=2,
        message={"role": "assistant", "content": "3"},
        request_id="rl-probe-v2-1",
    )
    return receipt, pool, (probe, probe)


def test_stream_publication_requires_every_receiver_and_fresh_probe():
    receipt, pool, probes = publication()
    verify_stream_publication(1, 2, receipt, pool, probes)
    with pytest.raises(ValueError, match="from every receiver"):
        verify_stream_publication(1, 2, receipt, pool, probes[0])
    with pytest.raises(ValueError, match="invalid stream weight verification from receiver 1"):
        bad_pool = replace(pool, replicas=(pool.replicas[0], replace(pool.replicas[1], policy_version=1)))
        verify_stream_publication(1, 2, receipt, bad_pool, probes)
    with pytest.raises(ValueError, match="invalid stream fresh probe from receiver 1"):
        verify_stream_publication(1, 2, receipt, pool, (probes[0], replace(probes[1], request_id="training-action")))


def test_stream_publication_uses_actual_sampled_verification():
    receipt, pool, probes = publication()
    sampled = replace(
        pool.replicas[0],
        generator_index=None,
        verification_mode="sampled",
        checksum_count=1,
        changed=0,
        unchanged=1,
        changed_keys=(),
        inventory_sha256=None,
        last_full_verified_version=1,
        sampled_digests=(("layer", "abc"),),
    )
    one_receiver = replace(receipt, num_generators=1)
    verify_stream_publication(1, 2, one_receiver, sampled, probes[0])
    with pytest.raises(ValueError, match="incomplete sampled"):
        verify_stream_publication(1, 2, one_receiver, replace(sampled, sampled_digests=()), probes[0])


def test_restore_async_group_state_checks_source_partition_and_policy():
    pending = {
        "position": 5,
        "group_id": "g1-5",
        "sample_id": "s5",
        "run_attempt": "attempt-1",
        "behavior_version": 2,
    }
    record = {"consumed_positions": {"6": "s6"}, "pending_groups": [pending]}
    consumed, interrupted = restore_async_group_state(record, cursor=5, policy_version=2)
    assert consumed == {6: "s6"}
    assert interrupted[5].snapshot() == pending

    with pytest.raises(ValueError, match="unaccounted source position"):
        restore_async_group_state({**record, "pending_groups": []}, cursor=5, policy_version=2)
    with pytest.raises(ValueError, match="duplicate or already consumed"):
        restore_async_group_state(
            {**record, "pending_groups": [pending, {**pending, "position": 6}]},
            cursor=5,
            policy_version=2,
        )
    with pytest.raises(ValueError, match="behavior policy 2 unavailable"):
        restore_async_group_state(record, cursor=5, policy_version=3)
    with pytest.raises(ValueError, match="sample_id must be a nonempty string"):
        restore_async_group_state({**record, "consumed_positions": {"6": ""}}, cursor=5, policy_version=2)
