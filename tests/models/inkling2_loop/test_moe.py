import os
from pathlib import Path

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig

from titaninfra.engine.pretrain import _apply_moe_comm_backend, _apply_moe_config, _load_model_spec


def test_ep_combine_and_freeze():
    from torchtitan.models.common.moe import token_dispatcher
    from torchtitan.models.common.moe.token_dispatcher import (
        AllToAllTokenDispatcher,
        LocalTokenDispatcher,
    )

    for ep in (1, 2, 4):
        cfg = _load_model_spec("inkling2_loop", "Mini", parallelism=ParallelismConfig(expert_parallel_degree=ep))
        cfg = _apply_moe_comm_backend(cfg, "standard", local_batch_size=1, seq_len=16, cp=1, tp=1)
        cfg = _apply_moe_config(cfg, 1e-3, None, freeze_expert_bias=True)
        moe = cfg.layers[0].feed_forward
        assert moe.freeze_expert_bias and moe.load_balance_coeff == 1e-3
        assert isinstance(moe.routed_experts.token_dispatcher, AllToAllTokenDispatcher.Config)
        # Local and AllToAll use the same 0.5 scatter. Verify the BF16
        # per-route cast independently of the production implementation.
        assert AllToAllTokenDispatcher._score_and_scatter_add is LocalTokenDispatcher._score_and_scatter_add
        local = LocalTokenDispatcher(
            LocalTokenDispatcher.Config(num_experts=2, top_k=2)
        )
        x = torch.zeros(1, 1, dtype=torch.bfloat16)
        scores_TK = torch.tensor([[1.001, 1.0]], dtype=torch.float32)
        ids_TK = torch.tensor([[0, 1]], dtype=torch.int64)
        routing_map_TE = torch.tensor([[True, True]], dtype=torch.bool)
        _, _, metadata = local.dispatch(x, scores_TK, ids_TK, routing_map_TE)
        assert torch.equal(metadata.topk_scores_experts_sorted_N, scores_TK.flatten())
        assert torch.equal(metadata.token_indices_experts_sorted_N, torch.zeros(2, dtype=torch.int64))
        outputs = torch.tensor([[1.0], [-1.0]], dtype=x.dtype)
        result = local.combine(outputs, metadata, x)
        products = outputs.view(1, 2, 1).float() * scores_TK.view(1, 2, 1)
        expected = products.to(x.dtype).sum(dim=1)
        assert not torch.equal(expected, products.sum(dim=1).to(x.dtype))
        assert result.dtype == torch.bfloat16 and result.shape == x.shape
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        # Only the merged source also ships the later single-rounding reference.
        if hasattr(token_dispatcher, "_weighted_gather_sum"):
            reference = token_dispatcher._weighted_gather_sum(
                outputs, topk_scores_TK=scores_TK, row_of_route_N=torch.arange(2), output_dtype=x.dtype
            )
            assert torch.equal(reference, products.sum(dim=1).to(x.dtype))
            assert not torch.equal(reference, result)


def test_bias_selection_and_update():
    from types import SimpleNamespace

    context = SimpleNamespace(get_optional_mesh=lambda name: None, ep_enabled=False)
    for freeze in (True, False):
        cfg = _apply_moe_config(_load_model_spec("inkling2_loop", "debugmodel"), 1e-3, None, freeze_expert_bias=freeze)
        model = cfg.build()
        model.init_states()
        moe = model.layers["2"].feed_forward
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        model._register_optimizer_hooks(opt, [model], context)
        initial = torch.tensor([2.0, 1.0, -1.0, -2.0])
        moe.expert_bias_E.copy_(initial)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        scores, indices, _ = moe.router(x, moe.expert_bias_E)
        expected = torch.sigmoid(x.float() @ moe.router.gate.weight.T)
        assert indices.max() == 1
        selected = expected.gather(1, indices)
        torch.testing.assert_close(scores, 8 * selected / (selected.sum(-1, keepdim=True) + 1e-20))
        opt.step()
        delta = torch.tensor([-0.001, -0.001, 0.001, 0.001])
        torch.testing.assert_close(moe.expert_bias_E, initial if freeze else initial + delta)


@pytest.mark.skipif(os.getenv("RUN_INKLING_EP") != "1", reason="requires four idle CUDA devices")
def test_ep_equivalence(tmp_path):
    import subprocess
    import sys

    assert torch.cuda.device_count() >= 4
    layouts = [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2)]
    for ep, replicas in layouts:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=4",
                str(Path(__file__).resolve()),
                str(ep),
                str(replicas),
                str(tmp_path),
            ],
            check=True,
        )
    reference = [torch.load(tmp_path / f"1-1-{rank}.pt", weights_only=True) for rank in range(4)]
    for ep, replicas in layouts:
        for rank, baseline in enumerate(reference):
            actual = torch.load(tmp_path / f"{ep}-{replicas}-{rank}.pt", weights_only=True)
            for key in ("counts", "routes", "bias", "logits"):
                torch.testing.assert_close(actual[key], baseline[key], rtol=0, atol=0)
            for name in ("message_query", "gate"):
                for key in ("gradients", "updates"):
                    torch.testing.assert_close(actual[key][name], baseline[key][name], rtol=1e-4, atol=1e-6)
            for name in ("w13", "w2"):
                contributions = torch.stack([r["partials"][name] for r in reference])
                grouped = contributions.unflatten(0, (-1, ep)).sum(dim=1)
                # The reused BF16 parameter accumulates visits in backward order before the FP32 EDP sum.
                last, middle, first = grouped.bfloat16().unbind(dim=1)
                expected = (last + middle + first).float().sum(dim=0)
                torch.testing.assert_close(actual["gradients"][name], expected, rtol=1e-2, atol=1e-5)
                torch.testing.assert_close(actual["updates"][name], -0.1 * expected, rtol=1e-2, atol=1e-5)


def _distributed_step(ep, replicas, output_dir):

    import torch.distributed as dist
    from torchtitan.config.configs import PrecisionConfig
    from torchtitan.distributed.local_compile import LocalCompileConfig
    from torchtitan.distributed.parallelism_context import ParallelismContext

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    world = dist.get_world_size()
    shards = world // replicas
    p = ParallelismConfig(
        data_parallel_shard_degree=shards, data_parallel_replicate_degree=replicas, expert_parallel_degree=ep
    )
    ctx = ParallelismContext(
        dp_replicate=replicas,
        dp_shard=shards,
        cp=1,
        tp=1,
        pp=1,
        ep=ep,
        world_size=world,
        enable_sequence_parallel=p.enable_sequence_parallel,
    )
    cfg = _load_model_spec("inkling2_loop", "debugmodel", parallelism=p)
    cfg = _apply_moe_comm_backend(cfg, "standard", local_batch_size=1, seq_len=16, cp=1, tp=1)
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    torch.manual_seed(42)
    reference = cfg.build()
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
        opt = torch.optim.SGD(model.parameters(), lr=0.1, foreach=False)
        model._register_optimizer_hooks(opt, [model], ctx)
        routes = []
        partials = {"w13": [], "w2": []}

        def capture(name):
            def record(module, args, output):
                inputs, offsets = args
                lengths = offsets.diff(prepend=offsets.new_zeros(1)).tolist()
                xs = inputs.detach().double().cpu().split(lengths)

                def weight_gradient(grad):
                    dys = grad.detach().double().cpu().split(lengths)
                    by_expert = [dy.flatten(1).T @ x for dy, x in zip(dys, xs, strict=True)]
                    partials[name].append(torch.stack(by_expert).reshape(len(lengths), *grad.shape[1:], inputs.size(1)))

                output.register_hook(weight_gradient)

            return record

        if ep == 1:
            experts = model.layers["2"].feed_forward.routed_experts
            for name in partials:
                getattr(experts, name).register_forward_hook(capture(name))
        for layer in model.layers.values():
            layer.feed_forward.router.register_forward_hook(lambda m, args, out: routes.append(out[1].detach().cpu()))
        pos = torch.arange(16, device="cuda") % 8
        tokens = pos + 8 * dist.get_rank()
        logits = model(tokens, pos, model._get_attention_metadata(pos))
        loss = logits.square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        grad = model.message_query.grad.to_local().norm().item()
        assert grad > 0
        tracked = {
            "message_query": model.message_query,
            "gate": model.layers["2"].feed_forward.router.gate.weight,
            "w13": model.layers["2"].feed_forward.routed_experts.w13.weight,
            "w2": model.layers["2"].feed_forward.routed_experts.w2.weight,
        }

        def full(tensor):
            return tensor.detach().full_tensor().cpu()

        gradients = {name: full(param.grad) for name, param in tracked.items()}
        before = {name: full(param) for name, param in tracked.items()}
        counts = torch.stack([layer.feed_forward.router.tokens_per_expert_E for layer in model.layers.values()]).cpu()
        assert counts.sum(-1).tolist() == [32, 32, 96, 96, 96, 96, 32, 32]
        assert len(routes) == 16
        opt.step()
        updates = {name: full(param) - before[name] for name, param in tracked.items()}
        bias = torch.stack([layer.feed_forward.expert_bias_E for layer in model.layers.values()]).cpu()
        assert bias.count_nonzero() > 0
        assert tracked["w13"].to_local().size(0) == cfg.layers[2].feed_forward.num_experts // shards
        for name, param in tracked.items():
            assert gradients[name].count_nonzero() and updates[name].count_nonzero(), name
            if replicas > 1:
                local = param.detach().to_local().contiguous()
                gathered = [torch.empty_like(local) for _ in range(world)]
                dist.all_gather(gathered, local)
                for rank in range(shards, world):
                    torch.testing.assert_close(gathered[rank], gathered[rank % shards], rtol=0, atol=0)
        if ep == 1:
            assert all(len(visits) == 3 for visits in partials.values())
        torch.save(
            dict(
                partials={name: torch.stack(visits) for name, visits in partials.items() if visits},
                logits=logits.detach().cpu(),
                gradients=gradients,
                updates=updates,
                counts=counts,
                routes=routes,
                bias=bias,
            ),
            output_dir / f"{ep}-{replicas}-{dist.get_rank()}.pt",
        )
    dist.destroy_process_group()


def test_freeze_works_with_dense_prefix():
    from dataclasses import replace

    cfg = _load_model_spec("qwen3", "debugmodel_moe")
    dense = _load_model_spec("qwen3", "debugmodel").layers[0]
    mixed = replace(cfg, layers=[dense, *cfg.layers])
    frozen = _apply_moe_config(mixed, 1e-3, None, freeze_expert_bias=True)
    assert frozen.layers[0] is dense
    assert all(layer.feed_forward.freeze_expert_bias for layer in frozen.layers[1:])
    changed = _apply_moe_config(mixed, None, 1)
    for layer in changed.layers[1:]:
        moe = layer.feed_forward
        assert moe.router.top_k == moe.routed_experts.token_dispatcher.top_k == 1
    with pytest.raises(ValueError, match="freeze_expert_bias"):
        _apply_moe_config(replace(mixed, layers=[dense]), None, None, freeze_expert_bias=True)


if __name__ == "__main__":
    import sys

    _distributed_step(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
