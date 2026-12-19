from contextlib import closing

import torch
import torch.distributed as dist
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.loss import WeightedCELoss
from titaninfra.models.inkling2_loop.flavors import model_registry


class Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def test_inkling(tmp_path):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401

    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1, enable_sequence_parallel=False
        )
        ctx.build_mesh()
        path = tmp_path / "x.jsonl"
        path.write_text('{"text":"abcdefghi"}\n{"text":"jklmnopqr"}\n')
        stream = StreamConfig(
            local=str(path), stream_id="x", family="inkling2_loop", add_bos_eos=False, pack_strategy="no_pack"
        )
        cfg = GrainLoader.Config(
            streams=[stream],
            processors=[Text],
            asset_files=[(__file__,)],
            label_vocab_size=2020,
            steps=1,
            shuffle=False,
            weighted=True,
        )
        with closing(
            cfg.build(
                dp_world_size=1,
                dp_rank=0,
                tokenizer=None,
                vision_processor=None,
                max_context_length=16,
                num_tokens_per_microbatch=16,
            )
        ) as dl:
            u = dl.prepare_step()
            assert u.global_input_tokens == u.global_loss_tokens == 16 and u.gas == 2
            torch.manual_seed(17)
            model = model_registry("debugmodel").build()
            model.init_states(buffer_device=torch.device("cpu"))
            model.train()
            loss_fn = WeightedCELoss(CrossEntropyLoss.Config().build())
            it = iter(dl)
            routers = [layer.feed_forward.router for layer in model.layers.values()]
            with torch.no_grad(), torch.compiler.set_stance("force_eager"), ctx.activate_spmd():
                for _ in range(u.gas):
                    batch = next(it)
                    assert batch.padding_mask.sum() == 8
                    inputs, y, kw, lkw = model.preprocess_inputs(
                        batch.to_input_dict("cpu"),
                        parallelism_context=ctx,
                        parallelism=ParallelismConfig(),
                        max_num_documents=None,
                    )
                    mask = kw["padding_mask"]
                    assert kw["attention_metadata"] and torch.equal(mask, y.eq(-100))
                    assert torch.equal(lkw["loss_weights"], (~mask).float())
                    for router in routers:
                        router.tokens_per_expert_E.zero_()
                    logits = model(inputs, **kw)
                    assert torch.isfinite(logits[~mask]).all()
                    counts = [router.tokens_per_expert_E.clone() for router in routers]
                    # Layers 2 through 5 run three times; each live token selects two experts.
                    assert [int(c.sum()) for c in counts] == [16, 16, 48, 48, 48, 48, 16, 16]
                    loss, _ = loss_fn(logits, y, global_loss_token_counts=torch.tensor(u.global_loss_tokens), **lkw)
                    assert torch.isfinite(loss)
                    torch.testing.assert_close(
                        loss, torch.nn.functional.cross_entropy(logits[~mask].float(), y[~mask], reduction="sum") / 16
                    )
                    changed = model(inputs.masked_fill(mask, 128), **kw)
                    torch.testing.assert_close(logits[~mask], changed[~mask])
                    for router, count in zip(routers, counts, strict=True):
                        torch.testing.assert_close(router.tokens_per_expert_E, 2 * count)
            dl.commit(0)
    finally:
        dist.destroy_process_group()
