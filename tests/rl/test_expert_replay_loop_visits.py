"""Loop-stage MoE routing and expert-replay contracts (CPU unit tests).

Guards the hard invariant for looped models such as ``inkling2_loop``: one
physical MoE layer/router executes once per loop pass and activates different
experts on each pass, so capture and replay must key by per-visit route slot
(matching vLLM's ``num_layer_visits`` / ``layer_visit_ids`` layout) and never
collapse a loop core layer onto a single physical layer column.
"""

from __future__ import annotations

import base64
import copy
import io

import numpy as np
import pytest
import torch

from titaninfra.config import ExpertReplayConfig
from titaninfra.rl.expert_replay import decode_routed_experts
from titaninfra.rl.expert_replay.visits import (
    layer_visit_schedule,
    layer_visit_slots_by_layer,
    num_layer_visits,
)

_LOOP_SHAPES = (
    (8, 2, 6, 3),     # inkling2_loop/debugmodel
    (24, 6, 18, 3),   # inkling2_loop/Mini
    (6, 1, 4, 2),
    (5, 2, 5, 4),     # coda empty (loop_end == num_layers)
    (4, 1, 3, 2),
)


def _reference_vllm_layer_visit_ids(layer_id, start, end, passes):
    """Independent transcription of vLLM Inkling2ModelConfig.layer_visit_ids."""
    core_len = end - start
    if layer_id < start:
        return [layer_id]
    if layer_id >= end:
        return [layer_id + (passes - 1) * core_len]
    return [layer_id + p * core_len for p in range(passes)]


@pytest.mark.parametrize("num_layers,start,end,passes", _LOOP_SHAPES)
def test_layer_visit_schedule_matches_vllm_visit_ids_and_execution_order(
    num_layers, start, end, passes
):
    schedule = layer_visit_schedule(
        num_layers, loop_start=start, loop_end=end, loop_passes=passes
    )
    core_len = end - start
    expected_visits = (
        num_layers + (passes - 1) * core_len
    )
    assert num_layer_visits(
        num_layers, loop_start=start, loop_end=end, loop_passes=passes
    ) == expected_visits
    assert len(schedule) == expected_visits
    assert [v.slot for v in schedule] == list(range(expected_visits))

    expected_order = [(i, 0, False) for i in range(start)]
    for p in range(passes):
        expected_order.extend((i, p, True) for i in range(start, end))
    expected_order.extend((i, 0, False) for i in range(end, num_layers))
    assert [
        (v.layer_index, v.loop_pass, v.is_core) for v in schedule
    ] == expected_order

    grouped = layer_visit_slots_by_layer(schedule)
    assert set(grouped) == set(range(num_layers))
    for layer_id in range(num_layers):
        assert list(grouped[layer_id]) == _reference_vllm_layer_visit_ids(
            layer_id, start, end, passes
        )


def test_non_loop_schedule_and_invalid_loop_bounds():
    schedule = layer_visit_schedule(5)
    assert [v.slot for v in schedule] == [0, 1, 2, 3, 4]
    assert all(v.loop_pass == 0 and not v.is_core for v in schedule)
    assert num_layer_visits(5) == 5

    bad_kwargs = [
        {"loop_start": 2, "loop_end": 6},  # loop_passes missing
        {"loop_start": 2, "loop_end": 6, "loop_passes": 1},
        {"loop_start": 0, "loop_end": 6, "loop_passes": 3},
        {"loop_start": 6, "loop_end": 6, "loop_passes": 3},
        {"loop_start": 2, "loop_end": 9, "loop_passes": 3},
        {"loop_start": True, "loop_end": 6, "loop_passes": 3},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            layer_visit_schedule(8, **kwargs)


def test_expert_replay_config_loop_fields_and_from_model_config():
    from titaninfra.engine.pretrain import _load_model_spec

    default_spec = ExpertReplayConfig(enabled=True)
    assert default_spec.num_hidden_layers == 27
    assert default_spec.num_route_layers == 27

    with pytest.raises(ValueError):
        ExpertReplayConfig(enabled=True, loop_start=2, loop_end=6)
    with pytest.raises(ValueError):
        ExpertReplayConfig(
            enabled=True, num_hidden_layers=8, loop_start=2, loop_end=6, loop_passes=1
        )

    debug_cfg = _load_model_spec("inkling2_loop", "debugmodel")
    spec = ExpertReplayConfig.from_model_config(debug_cfg)
    assert (spec.num_hidden_layers, spec.num_route_layers) == (8, 16)
    assert (spec.top_k, spec.num_experts) == (2, 4)
    assert (spec.loop_start, spec.loop_end, spec.loop_passes) == (2, 6, 3)

    mini_cfg = _load_model_spec("inkling2_loop", "Mini")
    mini_spec = ExpertReplayConfig.from_model_config(mini_cfg)
    assert (mini_spec.num_hidden_layers, mini_spec.num_route_layers) == (24, 48)
    assert (mini_spec.top_k, mini_spec.num_experts) == (8, 128)


@pytest.mark.parametrize("family", ["kimi", "mini"])
def test_binding_keeps_the_dense_wire_column_and_every_loop_visit(family):
    from tests.rl.public_config_fixtures import _model
    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    if family == "kimi":
        model = _model()
        config = model_registry("kimi_vl_a3b")
        slots = tuple(range(1, 27))
    else:
        model = _model().model_copy(update={"name": "inkling2_loop/Mini"})
        config = _load_model_spec("inkling2_loop", "Mini")
        slots = tuple(range(48))
    spec = ExpertReplayConfig().resolve_policy(model)
    assert spec == ExpertReplayConfig.from_model_config(config)
    actual = apply_expert_replay_transform(config, spec)
    assert actual == slots
    spec.verify_binding(model, layer_count=len(config.layers), routed_slots=actual)
    with pytest.raises(ValueError, match="routed slots"):
        spec.verify_binding(model, layer_count=len(config.layers), routed_slots=actual[1:])
    with pytest.raises(ValueError, match="routed slots"):
        spec.verify_binding(model, layer_count=len(config.layers), routed_slots=actual[::-1])


@pytest.mark.parametrize(
    "fault,message",
    [
        ("width", r"top_k=4.*top_k=6"),
        ("missing_first_router", "routed slots"),
        ("extra_dense_layer", "physical layers"),
    ],
)
def test_kimi_engine_rejects_a_different_bound_decoder(fault, message):
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.rl.services.trainer import _select_engine_base

    policy = _make_config()
    config = model_registry("kimi_vl_a3b")
    if fault == "width":
        config.layers[1].feed_forward.router.top_k = 4
    elif fault == "missing_first_router":
        # Still contiguous. The transform's generic gap check cannot catch a change at the edge.
        config.layers[1].feed_forward = copy.deepcopy(config.layers[0].feed_forward)
    else:
        config.layers = [*config.layers, copy.deepcopy(config.layers[0])]
    with pytest.raises(ValueError, match=message):
        _select_engine_base(policy, config)


def test_transform_loop_assigns_per_stage_visit_slots_and_closure_slots():
    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.models.expert_replay.router import ExpertReplayRouter
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    spec = ExpertReplayConfig.from_model_config(cfg)
    expected_slots = apply_expert_replay_transform(cfg, spec)
    assert expected_slots == tuple(range(16))

    router_configs = list(cfg.traverse(ExpertReplayRouter.Config))
    assert len(router_configs) == 8
    for fqn, rcfg, _, _ in router_configs:
        layer_idx = int(fqn.split(".")[1])
        assert rcfg.replay_layer_index == layer_idx
        assert list(rcfg.replay_visit_slots) == _reference_vllm_layer_visit_ids(
            layer_idx, 2, 6, 3
        )
        assert rcfg.top_k == 2 and rcfg.num_experts == 4
        assert rcfg.route_scale == 8.0 and rcfg.route_norm is True

    # Physical layer 2 executes at loop passes 0/1/2 -> slots 2, 6, 10.
    rcfg2 = cfg.layers[2].feed_forward.router
    assert rcfg2.replay_visit_slots == (2, 6, 10)
    # Coda physical layer 7 executes once -> slot 7 + (3-1)*4 = 15.
    rcfg7 = cfg.layers[7].feed_forward.router
    assert rcfg7.replay_visit_slots == (15,)

    # Reapplying on already transformed router configs is rejected.
    with pytest.raises(ValueError, match="subclass"):
        apply_expert_replay_transform(cfg, spec)

    # Model loop and spec loop bounds disagree -> fail before model build.
    fresh_cfg = _load_model_spec("inkling2_loop", "debugmodel")
    bad_spec = ExpertReplayConfig(
        enabled=True,
        num_hidden_layers=8,
        top_k=2,
        num_experts=4,
        loop_start=2,
        loop_end=6,
        loop_passes=2,
    )
    with pytest.raises(ValueError, match="disagrees with model loop"):
        apply_expert_replay_transform(fresh_cfg, bad_spec)


def test_same_physical_router_replays_distinct_experts_per_loop_stage():
    from titaninfra.engine.pretrain import _load_model_spec
    from titaninfra.rl.expert_replay.state import ReplayState, activate_replay
    from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

    cfg = _load_model_spec("inkling2_loop", "debugmodel")
    orig_router_cfg = copy.deepcopy(cfg.layers[3].feed_forward.router)
    spec = ExpertReplayConfig.from_model_config(cfg)
    apply_expert_replay_transform(cfg, spec)

    router = cfg.layers[3].feed_forward.router.build()
    native_router = orig_router_cfg.build()
    torch.manual_seed(123)
    with torch.no_grad():
        router.gate.weight.normal_(0.0, 0.5)
    native_router.load_state_dict(router.state_dict(), strict=True)
    router.eval()
    native_router.eval()

    num_tokens, top_k, num_experts, route_cols = 6, 2, 4, 16
    gen = torch.Generator().manual_seed(7)
    routes = torch.randint(0, num_experts, (num_tokens, route_cols, top_k), generator=gen, dtype=torch.int16)
    # Stage-specific expert sets for physical layer 3 (slots 3, 7, 11).
    routes[:, 3, :] = torch.tensor([0, 1], dtype=torch.int16)
    routes[:, 7, :] = torch.tensor([2, 3], dtype=torch.int16)
    routes[:, 11, :] = torch.tensor([3, 2], dtype=torch.int16)
    pad_mask = torch.zeros(num_tokens, dtype=torch.bool)
    pad_mask[0] = True
    real_rows = ~pad_mask

    x_TD = torch.randn(num_tokens, router.gate.in_features, generator=gen, dtype=torch.float32)
    with torch.no_grad():
        native_ids_all = native_router(x_TD, None, padding_mask_T=pad_mask)[1]

    # Microbatch 1 replays its three recorded stage columns.
    state1 = ReplayState(routes=routes, expected_layer_indices=(3, 7, 11))
    with activate_replay(state1):
        out0 = router(x_TD, None, padding_mask_T=pad_mask)[1]
        out1 = router(x_TD, None, padding_mask_T=pad_mask)[1]
        out2 = router(x_TD, None, padding_mask_T=pad_mask)[1]
        with pytest.raises(RuntimeError, match="exactly once"):
            router(x_TD, None, padding_mask_T=pad_mask)

    assert state1.all_layers_consumed()
    assert state1.consumed_layer_indices == (3, 7, 11)
    assert torch.equal(out0[real_rows], routes[real_rows, 3, :].to(torch.int64))
    assert torch.equal(out1[real_rows], routes[real_rows, 7, :].to(torch.int64))
    assert torch.equal(out2[real_rows], routes[real_rows, 11, :].to(torch.int64))
    # Padding row keeps native routing, never -1 placeholders.
    for out in (out0, out1, out2):
        assert torch.equal(out[0], native_ids_all[0])
    # Stage expert sets really are distinct (no silent stage collapse).
    assert not torch.equal(out0[1], out1[1])
    assert not torch.equal(out1[1], out2[1])

    # Microbatch 2 uses a fresh state on the SAME reused router instance with
    # permuted stage recordings and must replay the NEW stage assignment.
    routes2 = routes.clone()
    routes2[:, 3, :] = torch.tensor([2, 3], dtype=torch.int16)
    routes2[:, 7, :] = torch.tensor([0, 1], dtype=torch.int16)
    routes2[:, 11, :] = torch.tensor([2, 0], dtype=torch.int16)
    state2 = ReplayState(routes=routes2, expected_layer_indices=(3, 7, 11))
    with activate_replay(state2):
        second = [router(x_TD, None, padding_mask_T=pad_mask)[1] for _ in range(3)]
    assert second[0][1].tolist() == [2, 3]
    assert second[1][1].tolist() == [0, 1]
    assert second[2][1].tolist() == [2, 0]


def _encode_npy(array: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, array)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_artifact_and_batcher_use_num_route_layers_not_physical_layers():
    from torchtitan.rl.rollout.types import RolloutTurnID

    from titaninfra.rl.backends.vllm.errors import VLLMResponseError
    from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    spec = ExpertReplayConfig(
        enabled=True,
        num_hidden_layers=8,
        top_k=2,
        num_experts=4,
        loop_start=2,
        loop_end=6,
        loop_passes=3,
    )
    assert spec.num_route_layers == 16

    good = np.zeros((5, 16, 2), dtype=np.uint8)
    good[:, :, 0] = np.arange(16, dtype=np.uint8) % 4
    artifact = decode_routed_experts(_encode_npy(good), rows=5, spec=spec)
    assert artifact.shape == (5, 16, 2)
    np.testing.assert_array_equal(artifact.to_numpy(), good)

    # Collapsing to 8 physical columns is rejected on the wire.
    collapsed = np.zeros((5, 8, 2), dtype=np.uint8)
    with pytest.raises(VLLMResponseError):
        decode_routed_experts(_encode_npy(collapsed), rows=5, spec=spec)
    out_of_range = good.copy()
    out_of_range[0, 0, 0] = 4
    with pytest.raises(VLLMResponseError):
        decode_routed_experts(_encode_npy(out_of_range), rows=5, spec=spec)

    batcher = ExpertReplayBatcher.Config(
        rdma_min_tensor_bytes=None, expert_replay=spec
    ).build(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
    )

    def sample_for(rows_array):
        length = rows_array.shape[0] + 1
        return ExpertReplayTrainingSample(
            min_policy_version=0,
            max_policy_version=0,
            rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
            token_ids=np.arange(length, dtype=np.int64),
            loss_mask=np.zeros(length, dtype=bool),
            logprobs=np.zeros(length, dtype=np.float32),
            advantage=np.zeros(length, dtype=np.float32),
            routed_experts=rows_array,
        )

    microbatch = batcher._pack_training_samples([sample_for(good[:4])])
    packed = microbatch.model_kwargs["routed_experts"].tensor
    assert packed.shape == (16, 16, 2)
    assert packed.dtype in (torch.int16, torch.int32)
    assert torch.equal(packed[:4].to(torch.int16), torch.tensor(good[:4], dtype=torch.int16))
    assert (packed[4:] == -1).all()

    with pytest.raises(ValueError, match="routed expert shape"):
        batcher._pack_training_samples([sample_for(collapsed[:4])])


def test_replay_microbatch_loop_slot_closure():
    from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
    from titaninfra.rl.expert_replay.engine import replay_microbatch
    from titaninfra.rl.expert_replay.state import current_replay_state

    routes = torch.zeros((4, 16, 2), dtype=torch.int16)

    model_kwargs = {"routed_experts": RoutedExpertsReplayInput(routes)}
    with replay_microbatch(torch.zeros(4, dtype=torch.long), model_kwargs, (3, 7, 11)):
        state = current_replay_state()
        assert state is not None
        for slot in (3, 7, 11):
            state.mark_consumed(slot)
    assert "routed_experts" not in model_kwargs

    bad_kwargs = {"routed_experts": RoutedExpertsReplayInput(routes)}
    with pytest.raises(RuntimeError, match="did not consume"):
        with replay_microbatch(torch.zeros(4, dtype=torch.long), bad_kwargs, (3, 7, 11)):
            state = current_replay_state()
            assert state is not None
            state.mark_consumed(3)
            state.mark_consumed(7)


def test_installed_vllm_layer_visit_ids_match_titan_mini_loop():
    """Compare Titan inkling2_loop/Mini slots directly with installed vLLM's layer_visit_ids."""
    import json
    import os
    from pathlib import Path

    configs_mod = pytest.importorskip("vllm.models.inkling2.configs")
    hf_dir = Path(os.environ.get("INKLING2_HF", "/root/torch216/models/Inkling-2-Mini-hf"))
    config_file = hf_dir / "config.json"
    if not config_file.is_file():
        pytest.skip(f"Inkling-2-Mini HF config not found at {config_file}")

    from titaninfra.engine.pretrain import _load_model_spec

    text_cfg = json.loads(config_file.read_text(encoding="utf-8"))["text_config"]
    vllm_cfg = configs_mod.Inkling2ModelConfig(
        num_hidden_layers=text_cfg["num_hidden_layers"],
        loop_config=text_cfg["loop_config"],
    )
    mc = _load_model_spec("inkling2_loop", "Mini")
    loop = mc.loop
    assert loop is not None
    assert len(mc.layers) == vllm_cfg.num_hidden_layers == 24
    assert loop.start == vllm_cfg.loop_config["core_start"]
    assert loop.end == vllm_cfg.loop_config["core_end"]
    assert loop.passes == vllm_cfg.num_loop_passes

    expected_visits = num_layer_visits(
        len(mc.layers), loop_start=loop.start, loop_end=loop.end, loop_passes=loop.passes
    )
    assert expected_visits == vllm_cfg.num_layer_visits == mc.effective_layers == 48

    spec = ExpertReplayConfig.from_model_config(mc)
    assert spec.num_route_layers == vllm_cfg.num_layer_visits

    schedule = layer_visit_schedule(
        len(mc.layers), loop_start=loop.start, loop_end=loop.end, loop_passes=loop.passes
    )
    grouped: dict[int, list[int]] = {i: [] for i in range(len(mc.layers))}
    for visit in schedule:
        grouped[visit.layer_index].append(visit.slot)
    for layer_id in range(len(mc.layers)):
        assert grouped[layer_id] == vllm_cfg.layer_visit_ids(layer_id), (
            f"layer {layer_id}: titan slots {grouped[layer_id]} != vLLM visit ids {vllm_cfg.layer_visit_ids(layer_id)}"
        )
