"""Mini recipe boundaries from prompt admission to native text R3 packing on CPU."""

import asyncio
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.config import AsyncConfig, DisjointGPUConfig, RLConfig, StreamTrainingConfig, SyncConfig
from titaninfra.config._execution import resolve_execution
from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact
from titaninfra.rl.runtime import monarch
from titaninfra.rl.scheduling.controller import RunState, SyncController
from titaninfra.rl.services.packed_trim import trim_rank_column
from titaninfra.rl.services.trainer import RLTrainerService
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample, Turn


@pytest.mark.parametrize(
    "gpus,saturated,prompts,requests,per_server",
    [(4, False, 2, 8, 2), (8, False, 4, 16, 2), (8, True, 32, 64, 8)],
)
def test_mini_nominal_draw_and_actual_server_slots(
    tmp_path, monkeypatch, gpus, saturated, prompts, requests, per_server
):
    cfg = build_config(tmp_path, gpus=gpus, saturated=saturated)
    assert isinstance(cfg.schedule, SyncConfig) and cfg.stream_training is None
    assert cfg.algorithm.max_candidate_groups is None
    assert (cfg.algorithm.num_prompts_per_step, cfg.algorithm.group_size) == (prompts, 4)
    assert cfg.train.global_batch_size == 4 * prompts
    assert cfg.max_num_documents == (None if saturated else 1)
    assert cfg.packed_trim_alignment is None
    pool = cfg.resources
    assert pool.global_rollout_pool is saturated
    assert pool.rollout_workers == (1 if saturated else prompts)
    assert (pool.max_concurrent_rollout_groups, pool.max_concurrent_rollouts) == (prompts, requests)

    # Bind the actual launcher without constructing a worker or touching a model.
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "hf_quant_config.json").write_text("{}")
    monkeypatch.setenv("TITANINFRA_INKLING2_RAW", str(raw))
    monkeypatch.setattr(monarch, "_inkling2_plugin_pythonpath", lambda: "/plugin")
    restored = RLConfig.model_validate_json(cfg.model_dump_json())
    replicas = monarch._generator_configs(restored)
    assert len(replicas) == gpus
    assert len({r.base_url for r in replicas}) == gpus
    for rank, server in enumerate(replicas):
        assert server.max_num_seqs == per_server
        assert server.stop_token_ids == (200006,) and not server.image_inputs
        assert server.inkling2_r3_cache_isolation and server.enable_sleep_mode
        cmd, _, _ = monarch._default_generator_server_spec(restored, str(tmp_path / "converted"), rank)
        assert cmd[2] == str(raw)
        assert cmd[cmd.index("--max-num-seqs") + 1] == str(per_server)
        assert "--enable-return-routed-experts" in cmd and "--enable-prompt-tokens-details" in cmd


def test_mini_does_not_inherit_kimi_image_or_async_scheduling(tmp_path):
    cfg = build_config(tmp_path, gpus=4)
    with pytest.raises(ValueError, match="inkling2_loop image_inputs"):
        cfg.model_copy(update={"generator": {"image_inputs": True}})
    fifo = AsyncConfig(group_mode=True, windowed_fifo_batches=2, stale_policy="drop")
    with pytest.raises(ValueError, match="AsyncConfig requires resources=DisjointGPUConfig"):
        cfg.model_copy(update={"schedule": fifo})
    disjoint = cfg.model_copy(update={"resources": DisjointGPUConfig(trainer_gpus=4, generator_gpus=4)})
    with pytest.raises(ValueError, match="synchronous GRPO"):
        disjoint.model_copy(update={"schedule": fifo})
    with pytest.raises(ValueError, match="stream_training requires disjoint"):
        cfg.model_copy(update={"stream_training": StreamTrainingConfig(dispatch="adaptive")})


def _sibling(group, slot, length, score):
    key = group * 4 + slot
    cut = slot == 1
    # Include all 48 layer visits. Vary routes across both predictors and visits.
    ids = np.arange(length + 1)[:, None, None] + 3 * np.arange(48)[None, :, None] + np.arange(8)
    routes = ((ids + key) % 128).astype(np.uint8)
    wire = io.BytesIO()
    np.save(wire, routes, allow_pickle=False)
    completion = Completion(
        (30 + key,) * (length - 1) + (31 if cut else 200006,),
        (-0.125 * (key + 1),) * length,
        "length" if cut else "stop",
        0,
        {"role": "assistant", "content": "answer"},
        f"request-{key}",
        routed_experts=RoutedExpertsArtifact(wire.getvalue(), routes.shape, "uint8"),
    )
    status = RolloutStatus.TRUNCATED_MAX_LENGTH if cut else RolloutStatus.COMPLETED
    return Rollout(f"sample-{group}", 0, status, (Turn(completion, (10 + key, 20)),), RubricOutput(score))


@pytest.mark.parametrize("limit,attempts", [(None, 32), (48, 48)])
def test_empty_mini_draw_commits_only_its_cursor(tmp_path, limit, attempts):
    cfg = build_config(tmp_path, saturated=True, max_candidate_groups=limit)
    requests, saves = [], []

    def samples(start, size):
        return [Sample(f"sample-{n}", ({"role": "user", "content": "1+1?"},)) for n in range(start, start + size)]

    async def run_group(sample, group_id, size, version):
        assert size == 4 and version == 0
        i = int(sample.sample_id.split("-")[1])
        return RolloutGroup(group_id, sample.sample_id, tuple(_sibling(i, j, 2, int(j == 1)) for j in range(size)))

    async def save(state, *, optimizer_updated):
        assert not optimizer_updated
        saves.append(state)

    def refill(count):
        requests.append(count)
        return samples(32, count)

    # No publish, optimizer or generator methods exist on these stand-ins.
    controller = SyncController(
        SimpleNamespace(run_group=run_group),
        SimpleNamespace(save_checkpoint=save),
        None,
        cfg.algorithm,
        schedule=cfg.physical_schedule,
        max_concurrent_rollout_groups=cfg.resources.max_concurrent_rollout_groups,
    )
    result = asyncio.run(controller.run_step(samples(0, 32), refill=refill if limit else None))
    assert result.state is RunState.COMMITTED and not result.optimizer_updated
    assert (result.committed_version, result.accepted, result.excluded) == (0, 0, 4 * attempts)
    assert requests == ([16] if limit else [])
    (state,) = saves
    assert (state["data_cursor"], state["policy_version"], state["step_serial"]) == (attempts, 0, 1)
    assert state["weight_receipt"] is state["weight_verification"] is None
    # The only positive reward came from a truncated response. Raw costs remain.
    assert result.rollout_metrics["generated_tokens"] == 8 * attempts
    assert result.rollout_metrics["eligible_rollouts"] == 3 * attempts
    assert [g["rewards"] for g in result.rollout_metrics["rewards"]["per_group"]] == [[0, 0, 0]] * attempts


@pytest.mark.parametrize(
    "lengths,sparse,groups",
    [
        ((3, 4, 7, 8), False, 1),  # Six documents share four ranks.
        ((11, 2, 55, 137), False, 1),  # Different rounded widths in one row.
        ((450, 2, 440, 470), False, 2),  # Two accumulation groups.
        ((3, 4, 7, 8), True, 1),  # Three survivors and an empty rank.
    ],
)
def test_mini_native_r3_trim_after_sparse_admission(tmp_path, lengths, sparse, groups):
    base = build_config(tmp_path, gpus=4, context_tokens=512, max_prompt_tokens=32)
    cfg = base.model_copy(update={"max_num_documents": None, "packed_trim_alignment": 128})
    assert cfg.max_num_documents is None and cfg.algorithm.loss_reduction == "token_mean"
    assert resolve_execution(cfg.train, cfg.model, rl=cfg).disable_accelerator_graphs
    controller = SyncController(None, None, None, cfg.algorithm, schedule=cfg.physical_schedule)
    draw = []
    for i in range(2):
        # A cut with a good score must not rescue the otherwise flat second group.
        rewards = (0, 1, 0, 0) if i and sparse else (0, 1, 0, 1)
        siblings = tuple(_sibling(i, j, lengths[j], reward) for j, reward in enumerate(rewards))
        draw.append(RolloutGroup(f"g{i}", f"sample-{i}", siblings))
    selection = controller._classify(draw)
    assert selection.excluded_by_reason["length"] == 2
    assert selection.accepted == (3 if sparse else 6)
    originals = {}
    for group in selection.admitted:
        assert group.candidate_indices == (0, 2, 3)
        a, cut, b, c = group.advantages
        assert cut is None and a == b < 0 and c == pytest.approx(-2 * a)
        for j in group.candidate_indices:
            turn = group.rollouts[j].turns[0]
            originals[turn.prompt_token_ids[0]] = turn

    # Exercise the real partial-group rebuild and sample bridge without engine initialization.
    service = RLTrainerService(cfg, str(tmp_path))
    service._batcher_kwargs = {
        "num_tokens_per_microbatch_per_dp_rank": 512,
        "max_context_length": 512,
        "num_prompts_per_train_step": 2,
        "dp_degree": 4,
        "pad_id": 0,
        "temperature": cfg.rollout.temperature,
        "rdma_min_tensor_bytes": None,
        "hf_assets_path": str(tmp_path),
        "expert_replay": cfg.algorithm.expert_replay,
        "max_num_documents": cfg.max_num_documents,
    }
    batcher = service._batcher_for_group_count(len(selection.admitted), fresh=True)
    batch, by_version = service._pack_training_groups(batcher, selection.admitted)
    grid = batch.microbatch_groups
    count = (1 if sparse else 2) * (lengths[0] + lengths[2] + lengths[3])
    assert by_version == {0: count}
    assert int(batch.global_loss_token_counts) == count
    assert int(batch.global_routing_token_counts) == count + selection.accepted
    assert len(grid) == groups
    seen = []
    occupied = 0
    for rank in range(4):
        column, _ = trim_rank_column(
            grid,
            dp_rank=rank,
            dp_degree=4,
            width=512,
            alignment=cfg.packed_trim_alignment,
            expect_r3=True,
            model_family=cfg.model.family,
            global_loss_token_counts=batch.global_loss_token_counts,
            global_routing_token_counts=batch.global_routing_token_counts,
        )
        for (row,), (leaf,) in zip(grid, column, strict=True):
            longest = max(int(raw.routing_token_counts) for raw in row)
            assert len(leaf.input) == (longest + 127) // 128 * 128
            starts = (leaf.positions.eq(0) & ~leaf.padding_mask).nonzero().flatten().tolist()
            occupied += int(bool(starts))
            routes = leaf.model_kwargs["routed_experts"].tensor
            assert routes[leaf.padding_mask].eq(-1).all() and not leaf.loss_mask[leaf.padding_mask].any()
            for start in starts:
                key = int(leaf.input[start])
                seen.append(key)
                completion = originals[key].completion
                stop = start + 1 + len(completion.token_ids)
                assert not leaf.loss_mask[start] and leaf.loss_mask[start + 1 : stop].all()
                assert leaf.labels[start + 1 : stop].tolist() == list(completion.token_ids)
                assert leaf.generator_logprobs[start + 1 : stop].tolist() == list(completion.behavior_logprobs)
                torch.testing.assert_close(
                    routes[start:stop], torch.tensor(completion.routed_experts.to_numpy(), dtype=torch.int16)
                )
    assert sorted(seen) == sorted(originals)
    if sparse:
        assert occupied <= 3
