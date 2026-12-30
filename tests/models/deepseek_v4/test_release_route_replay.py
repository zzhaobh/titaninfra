"""CPU fixed-action route transport for V4. No worker KV, generation or managed RL."""

from importlib.metadata import version

import numpy as np
import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("torchtitan.models.common.moe")

from torchtitan.rl.rollout.types import RolloutTurnID  # noqa: E402
from torchtitan.rl.trainer.batcher import TrainingMicrobatch  # noqa: E402

from tests.models.deepseek_v4.test_serving_contract import (  # noqa: E402
    _ACTIONS,
    _INPUTS,
    _PROMPT,
    _parse_routes,
    _small_router,
)
from titaninfra.config import ExpertReplayConfig  # noqa: E402
from titaninfra.models.deepseek_v4 import build_model_config  # noqa: E402
from titaninfra.models.deepseek_v4.moe import DeepSeekV4Router  # noqa: E402
from titaninfra.models.expert_replay.router import DeepSeekV4ReplayRouter  # noqa: E402
from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher  # noqa: E402
from titaninfra.rl.expert_replay.engine import replay_microbatch  # noqa: E402
from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample  # noqa: E402
from titaninfra.rl.expert_replay.state import current_replay_state  # noqa: E402
from titaninfra.rl.expert_replay.transform import _apply_v4_fixed_replay_transform  # noqa: E402


@torch.no_grad()
def _capture(config: DeepSeekV4Router.Config, target: DeepSeekV4ReplayRouter) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture two prompt chunks and one row per subsequent input, excluding the last action."""
    router, x, bias = _small_router(config)
    tokens = torch.tensor(_INPUTS)
    if not router.hash:
        # Make both layer and position observable. The trainer will instead
        # favor expert zero, which is outside every captured learned set.
        bias = bias.roll(config.layer_id)
        positions = torch.arange(len(tokens))
        x[positions, positions + 1] = 1
        router.gate.weight[64 + config.layer_id + positions, positions + 1] = 9
    target.load_state_dict(router.state_dict())
    stops = (0, 3, len(_PROMPT), *range(len(_PROMPT) + 1, len(tokens) + 1))
    orders = []
    for start, stop in zip(stops[:-1], stops[1:], strict=True):
        _, order, _ = router(x[start:stop], bias, input_ids_T=tokens[start:stop])
        orders.append(order)
    expected = router.tid2eid[tokens] if router.hash else (F.softplus(router.gate(x)).sqrt() + bias).topk(6).indices
    captured = torch.cat(orders)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    return x, captured


def _prefix_hit(rows: np.ndarray) -> np.ndarray:
    """Exercise the pinned vLLM CPU route side channel, independent of attention cache contents."""
    from vllm.distributed.aux_output_connector.routed_experts import (
        RoutedExpertsBuffer,
        materialize_routed_experts,
        publish_routed_experts,
        routed_experts_keys,
    )
    from vllm.distributed.aux_output_connector.store import BlockObjectStore

    blocks = RoutedExpertsBuffer(
        rows.dtype, rows.shape[1:], block_size=4, max_num_seqs=2, max_num_batched_tokens=8, max_concurrent_batches=1
    )
    assert not blocks.capture("first", 0, rows[:3])
    prefix = blocks.capture("first", 3, rows[3 : len(_PROMPT)])
    assert len(prefix) == 1 and prefix[0][0] == 0
    size = rows[:4].nbytes
    store = BlockObjectStore(max_bytes=2 * size, object_nbytes=size)
    try:
        keys = routed_experts_keys([b"prefix"], "v1")
        publish_routed_experts(store, batches=[(keys, prefix)], block_size=4)
        blocks.release_block(prefix[0][1])
        blocks.discard("first")
        hit = materialize_routed_experts(store, keys, shape_per_token=rows.shape[1:], dtype=rows.dtype)
        for i in range(4, len(rows)):
            assert not blocks.capture("hit", i, rows[i : i + 1])
        return np.concatenate((hit, blocks.read("hit", 4, len(rows), [])))
    finally:
        store.close()


def _pack(replay: ExpertReplayConfig, rows: np.ndarray) -> TrainingMicrobatch:
    raw = np.asarray(_PROMPT + _ACTIONS, dtype=np.int64)
    sample = ExpertReplayTrainingSample(
        min_policy_version=1,
        max_policy_version=1,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        token_ids=raw,
        loss_mask=np.arange(len(raw)) >= len(_PROMPT),
        logprobs=np.asarray([0.0] * len(_PROMPT) + [-0.3, -0.2, -0.1], dtype=np.float32),
        advantage=np.ones(len(raw), dtype=np.float32),
        routed_experts=_parse_routes(replay, rows),
    )
    batcher = ExpertReplayBatcher.Config(rdma_min_tensor_bytes=None, expert_replay=replay).build(
        num_tokens_per_microbatch_per_dp_rank=8,
        max_context_length=8,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )
    return batcher._pack_training_samples([sample])


def _check_weights_and_gradient(
    router: DeepSeekV4ReplayRouter, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, scale: float
) -> None:
    # Independent CPU reference. Replay fixes IDs only, with no selection
    # bias in the live normalized scores. Slot-dependent costs avoid a
    # constant sum and expose same-set permutations in the gate gradient.
    weight = router.gate.weight
    scores = F.softplus(F.linear(x, weight)).sqrt().gather(1, ids)
    expected = scores / scores.sum(-1, keepdim=True) * scale
    torch.testing.assert_close(weights, expected)
    costs = torch.arange(1, 7, dtype=weights.dtype)
    (actual_grad,) = torch.autograd.grad((weights * costs).sum(), weight)
    (ref_grad,) = torch.autograd.grad((expected * costs).sum(), weight)
    assert torch.isfinite(actual_grad).all() and actual_grad.count_nonzero()
    torch.testing.assert_close(actual_grad, ref_grad)


@pytest.mark.parametrize("flavor,depth,experts,scale", [("flash", 43, 256, 1.5), ("pro", 61, 384, 2.5)])
@pytest.mark.parametrize("prefix_hit", [False, True], ids=["direct", "cached_prefix"])
def test_segmented_response_to_ordered_replay(flavor, depth, experts, scale, prefix_hit):
    if prefix_hit:
        pytest.importorskip("vllm")
        assert version("vllm").split("+")[0] == "0.35.0"
    spec = build_model_config(f"deepseek_v4_{flavor}", indexer_loss_coeff=0)
    replay = ExpertReplayConfig.from_model_config(spec)
    assert (replay.num_route_layers, replay.num_experts, replay.top_k) == (depth, experts, 6)
    sources = [layer.feed_forward.router for layer in spec.layers]
    slots = _apply_v4_fixed_replay_transform(spec, replay)
    assert slots == tuple(range(depth))

    # Validate the original topology before shrinking only the input width
    # and vocabulary of the individual gates. No decoder or MTP is built.
    targets, captured = [], []
    for layer, source in zip(spec.layers, sources, strict=True):
        router, _, bias = _small_router(layer.feed_forward.router)
        assert type(router) is DeepSeekV4ReplayRouter
        assert router.hash == (len(targets) < 3)
        x, order = _capture(source, router)
        targets.append((router.train(), F.pad(x, (0, 0, 0, 1)), bias))
        captured.append(order)
    expected = torch.stack(captured, dim=1)
    assert int(expected.max()) == experts - 1
    rows = expected.numpy().astype(np.uint8 if experts == 256 else np.uint16)
    received = _prefix_hit(rows) if prefix_hit else rows
    batch = _pack(replay, received)
    packed = batch.model_kwargs["routed_experts"].tensor
    assert packed.dtype == (torch.int16 if experts == 256 else torch.int32)
    assert torch.equal(packed[:-1], expected) and (packed[-1] == -1).all()
    # Token zero occurs on real rows too. Never infer padding from its ID.
    assert batch.input.tolist() == [*_INPUTS, 0]
    assert batch.labels[batch.loss_mask].tolist() == list(_ACTIONS)
    padding = batch.padding_mask
    assert torch.equal(padding, torch.arange(batch.input.numel()) >= len(_INPUTS))
    with replay_microbatch(batch.input, batch.model_kwargs, slots):
        for index, (router, x, bias) in enumerate(targets):
            weights, ids, _ = router(x, bias, input_ids_T=batch.input, padding_mask_T=padding)
            assert torch.equal(ids[~padding], expected[:, index])
            _check_weights_and_gradient(router, x[~padding], expected[:, index], weights[~padding], scale)
        state = current_replay_state()
        assert state.consumed_layer_indices == slots
        assert state.native_route_rows == len(_INPUTS) * depth
        assert state.native_mismatch_rows == len(_INPUTS) * (depth - 3)
    assert current_replay_state() is None

    # A same-set slot swap at the prompt/decode boundary passes shape and
    # range validation but violates the frozen token table before consumption.
    corrupt = received.copy()
    corrupt[len(_PROMPT), 0, :2] = corrupt[len(_PROMPT), 0, :2][::-1].copy()
    bad = _pack(replay, corrupt)
    router, x, bias = targets[0]
    with pytest.raises(ValueError, match="hash capture disagrees with tid2eid at layer 0"):
        with replay_microbatch(bad.input, bad.model_kwargs, slots):
            router(x, bias, input_ids_T=bad.input, padding_mask_T=bad.padding_mask)
    assert current_replay_state() is None
