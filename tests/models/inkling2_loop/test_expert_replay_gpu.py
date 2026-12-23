# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPU tests for loop-stage MoE expert replay on inkling2_loop.

Covers single-GPU eager and activation-remat execution plus multi-GPU
standard AllToAll EP, asserting that each successive execution of a looped
physical router replays its own recorded visit column (distinct across loop
passes), padding rows keep native routing, every visit slot is consumed
exactly once, and loop-stage route observability counters never merge stages.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torchtitan.config.parallelism import ParallelismConfig

from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.expert_replay.engine import replay_microbatch
from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform
from titaninfra.rl.expert_replay.visits import layer_visit_schedule, num_layer_visits

_SCHEDULE = layer_visit_schedule(8, loop_start=2, loop_end=6, loop_passes=3)


def _make_routes(num_tokens: int, num_slots: int, num_experts: int, top_k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    base = torch.randint(0, num_experts, (num_tokens, num_slots), generator=gen)
    offsets = torch.arange(top_k, dtype=torch.int64).view(1, 1, -1)
    routes = ((base.unsqueeze(-1) + offsets) % num_experts).to(torch.int16)
    return routes


def _router_modules(model):
    return {int(name): layer.feed_forward.router for name, layer in model.layers.items()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="loop replay GPU test requires CUDA")
@pytest.mark.parametrize("remat", [False, True], ids=["eager", "remat"])
@pytest.mark.parametrize("padding_case", ["none", "mixed_padding_mask_and_recorded_minus1"], ids=["no_pad", "pad"])
def test_loop_replay_single_gpu_visit_closure_and_gradients(remat: bool, padding_case: str):
    from torchtitan.distributed.activation_remat import FullActivationRematConfig

    from titaninfra.engine.pretrain import _load_model_spec

    torch.manual_seed(123)
    native_cfg = _load_model_spec("inkling2_loop", "debugmodel")
    torch.manual_seed(123)
    cfg = _load_model_spec("inkling2_loop", "debugmodel")

    loop = cfg.loop
    assert loop is not None
    n_slots = num_layer_visits(
        len(cfg.layers),
        loop_start=loop.start,
        loop_end=loop.end,
        loop_passes=loop.passes,
    )
    schedule = layer_visit_schedule(
        len(cfg.layers),
        loop_start=loop.start,
        loop_end=loop.end,
        loop_passes=loop.passes,
    )
    expected_slots = apply_expert_replay_transform(cfg, ExpertReplayConfig.from_model_config(cfg))
    assert expected_slots == tuple(range(n_slots))
    assert [v.slot for v in schedule] == list(range(n_slots))

    native_model = native_cfg.build().cuda()
    native_model.init_states()
    model = cfg.build().cuda()
    model.init_states()
    model.load_state_dict(native_model.state_dict(), strict=True)
    if remat:
        FullActivationRematConfig().apply(model)
    model.eval()
    native_model.eval()

    num_experts = cfg.layers[2].feed_forward.num_experts
    top_k = cfg.layers[2].feed_forward.router.top_k
    num_tokens = 16
    routes = _make_routes(num_tokens, n_slots, num_experts, top_k, seed=777).cuda()
    # Layer 2 visits occupy schedule positions for pass 0/1/2; their recorded
    # expert IDs must differ across stages so a stage collapse cannot pass.
    core2_slots = [v.slot for v in schedule if v.layer_index == 2]
    assert len(core2_slots) == 3
    assert not torch.equal(routes[:, core2_slots[0]], routes[:, core2_slots[1]])
    assert not torch.equal(routes[:, core2_slots[1]], routes[:, core2_slots[2]])

    pad_mask = None
    pad_rows = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
    if padding_case != "none":
        pad_mask = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
        pad_mask[:2] = True
        pad_rows = pad_mask.clone()
        # Row 0 is mechanical -1 padding; row 1 has non-negative recorded IDs
        # but padding_mask_T marks it as padding. Both must keep native top-k.
        routes[0, :, :] = -1

    real_rows = ~pad_rows
    pos = torch.arange(num_tokens, device="cuda") % 8
    tokens = pos + 3

    native_captures = []

    def native_hook(physical_idx, module, args, out):
        native_captures.append((physical_idx, out[1].detach().clone()))

    native_handles = [
        router.register_forward_hook(lambda m, a, o, idx=idx: native_hook(idx, m, a, o))
        for idx, router in _router_modules(native_model).items()
    ]
    try:
        with torch.no_grad():
            native_model(tokens, pos, native_model._get_attention_metadata(pos), padding_mask=pad_mask)
    finally:
        for h in native_handles:
            h.remove()

    replay_captures = []

    def replay_hook(physical_idx, module, args, out):
        replay_captures.append((physical_idx, out[1].detach().clone()))

    replay_handles = [
        router.register_forward_hook(lambda m, a, o, idx=idx: replay_hook(idx, m, a, o))
        for idx, router in _router_modules(model).items()
    ]
    try:
        model_kwargs = {"routed_experts": RoutedExpertsReplayInput(tensor=routes)}
        with replay_microbatch(tokens, model_kwargs, expected_slots):
            logits = model(tokens, pos, model._get_attention_metadata(pos), padding_mask=pad_mask)
            loss = logits.float().square().mean()
            loss.backward()
    finally:
        for h in replay_handles:
            h.remove()

    assert torch.isfinite(loss)
    assert "routed_experts" not in model_kwargs
    # Upstream marks routing_decision recompute=False: _select_experts consumes each
    # slot once per microbatch (checked by replay_microbatch closure), while outer
    # router hooks also fire on backward recompute of remat layers.
    forward_captures = replay_captures[:n_slots]
    assert [p for p, _ in forward_captures] == [v.layer_index for v in schedule]
    assert len(replay_captures) >= n_slots and len(replay_captures) % n_slots == 0
    assert [p for p, _ in native_captures] == [v.layer_index for v in schedule]
    assert len(native_captures) == n_slots

    for visit in schedule:
        slot = visit.slot
        _, replay_ids = forward_captures[slot]
        _, native_ids = native_captures[slot]
        assert torch.equal(replay_ids[real_rows], routes[real_rows, slot, :].to(torch.int64)), (
            f"visit {visit} replayed IDs differ from recorded slot {slot}"
        )
        if bool(pad_rows.any()):
            assert torch.equal(replay_ids[pad_rows], native_ids[pad_rows]), (
                f"padding rows at visit {visit} must keep native routing"
            )

    gate_grad = model.layers["2"].feed_forward.router.gate.weight.grad
    assert gate_grad is not None
    assert torch.isfinite(gate_grad).all()
    assert gate_grad.abs().sum().item() > 0


def _distributed_loop_replay(ep: int) -> None:
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from torchtitan.config.configs import PrecisionConfig
    from torchtitan.distributed.local_compile import LocalCompileConfig
    from torchtitan.distributed.parallelism_context import ParallelismContext

    from titaninfra.engine.pretrain import _apply_moe_comm_backend, _load_model_spec

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    world = dist.get_world_size()
    rank = dist.get_rank()

    p = ParallelismConfig(
        data_parallel_shard_degree=world,
        data_parallel_replicate_degree=1,
        expert_parallel_degree=ep,
    )
    ctx = ParallelismContext(
        dp_replicate=1,
        dp_shard=world,
        cp=1,
        tp=1,
        pp=1,
        ep=ep,
        world_size=world,
        enable_sequence_parallel=p.enable_sequence_parallel,
    )
    cfg = _load_model_spec("inkling2_loop", "debugmodel", parallelism=p)
    cfg = _apply_moe_comm_backend(cfg, "standard", local_batch_size=1, seq_len=16, cp=1, tp=1)
    spec = ExpertReplayConfig.from_model_config(cfg)
    expected_slots = apply_expert_replay_transform(cfg, spec)
    n_slots = len(expected_slots)

    # Build a native reference with identical seed for FSDP state_dict loading.
    native_cfg = _load_model_spec("inkling2_loop", "debugmodel", parallelism=p)
    native_cfg = _apply_moe_comm_backend(native_cfg, "standard", local_batch_size=1, seq_len=16, cp=1, tp=1)
    torch.manual_seed(42)
    reference = native_cfg.build()
    reference.init_states()

    with ctx.activate_spmd():
        with torch.device("meta"):
            model = cfg.build()
        model.parallelize(
            parallelism_context=ctx,
            parallelism=p,
            precision=PrecisionConfig(),
            local_compile=LocalCompileConfig(),
            activation_remat=None,
            dump_folder=".",
        )
        model.to_empty(device="cuda")
        model.init_states()
        set_model_state_dict(model, reference.state_dict(), options=StateDictOptions(full_state_dict=True))
        opt = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
        model._register_optimizer_hooks(opt, [model], ctx)

        num_experts = native_cfg.layers[2].feed_forward.num_experts
        top_k = spec.top_k
        num_tokens = 16
        routes = _make_routes(num_tokens, n_slots, num_experts, top_k, seed=5000 + rank).cuda()
        pad_mask = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
        pad_mask[0] = True
        routes[0, :, :] = -1
        real_rows = ~pad_mask

        captures = []
        handles = []
        for name, layer in model.layers.items():
            handles.append(
                layer.feed_forward.router.register_forward_hook(
                    lambda m, a, o, idx=int(name): captures.append((idx, o[1].detach().clone()))
                )
            )
        try:
            pos = torch.arange(num_tokens, device="cuda") % 8
            tokens = pos + 8 * rank
            model_kwargs = {"routed_experts": RoutedExpertsReplayInput(tensor=routes)}
            with replay_microbatch(tokens, model_kwargs, expected_slots):
                logits = model(tokens, pos, model._get_attention_metadata(pos), padding_mask=pad_mask)
                loss = logits.float().square().mean()
                loss.backward()
        finally:
            for h in handles:
                h.remove()

        assert torch.isfinite(loss)
        assert [idx for idx, _ in captures] == [v.layer_index for v in _SCHEDULE]
        for slot in range(n_slots):
            got = captures[slot][1]
            torch.testing.assert_close(got[real_rows], routes[real_rows, slot, :].long(), rtol=0, atol=0)
        gate_grad = model.layers["2"].feed_forward.router.gate.weight.grad
        local_grad = gate_grad.to_local() if hasattr(gate_grad, "to_local") else gate_grad
        assert local_grad is not None and torch.isfinite(local_grad).all()
        opt.step()
        if rank == 0:
            print(f"LOOP_REPLAY_EP_OK ep={ep} world={world} slots={n_slots}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("RUN_INKLING_LOOP_REPLAY_EP") != "1",
    reason="set RUN_INKLING_LOOP_REPLAY_EP=1 to launch nested 4-GPU EP torchrun subprocess",
)
@pytest.mark.parametrize("ep", [2, 4])
def test_loop_replay_ep_torchrun(ep: int, tmp_path):
    import subprocess

    subprocess.run(
        [
            "torchrun",
            "--standalone",
            "--nproc_per_node=4",
            str(Path(__file__).resolve()),
            str(ep),
        ],
        check=True,
        env=dict(os.environ),
    )


if __name__ == "__main__":
    import sys

    _distributed_loop_replay(int(sys.argv[1]))
