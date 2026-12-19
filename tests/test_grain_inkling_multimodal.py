import io
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from PIL import Image
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.multimodal import add_zero_vision_dependency

from titaninfra.config.data import ResolutionPolicy, StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.models.inkling2_loop.flavors import model_registry


class Text:
    def get_vocab(self):
        return {"<|content_image|>": 2017, "<|unused_200054|>": 200054, "<|end_message|>": 2018}

    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def test_mixed_vision_steps(tmp_path):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401

    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1, enable_sequence_parallel=False
        )
        ctx.build_mesh()
        path = tmp_path / "mix.parquet"
        image = io.BytesIO()
        Image.new("RGB", (80, 40), "red").save(image, format="PNG")
        pq.write_table(
            pa.Table.from_pylist(
                [
                    dict(text_segments=["ab", "cde"], images=[image.getvalue()], image_positions=[1]),
                    dict(text_segments=["abcdefghi"], images=[], image_positions=[]),
                ]
            ),
            path,
        )
        stream = StreamConfig(
            local=str(path),
            stream_id="mix",
            family="inkling2_loop",
            add_bos_eos=False,
            pack_strategy="full_sample",
            resolution_policy=ResolutionPolicy(min_pixels=1),
        )
        cfg = GrainLoader.Config(
            streams=[stream],
            processors=[Text],
            asset_files=[(__file__,)],
            label_vocab_size=200058,
            steps=2,
            shuffle=False,
            weighted=True,
            spatial_merge_size=1,
        )
        with closing(
            cfg.build(
                dp_world_size=1,
                dp_rank=0,
                tokenizer=Text(),
                vision_processor=None,
                max_context_length=8,
                num_tokens_per_microbatch=8,
            )
        ) as dl:
            torch.manual_seed(17)
            model = model_registry("debugmodel").build()
            model.init_states(buffer_device=torch.device("cpu"))
            model.train()
            tower = model.vision_encoder
            calls = []

            def capture(module, args, kwargs):
                calls.append((args[0], kwargs["grid_thw"]))

            tower.register_forward_pre_hook(capture, with_kwargs=True)
            it = iter(dl)
            outputs = []
            tower.register_forward_hook(lambda module, args, result: outputs.append(result))
            with torch.compiler.set_stance("force_eager"), ctx.activate_spmd():
                for step in range(2):
                    u = dl.prepare_step()
                    batch = next(it)
                    assert u.global_input_tokens == 8 and u.gas == 1
                    assert not batch.padding_mask.any()
                    assert batch.routing_token_counts.tolist() == [8]
                    data = batch.to_input_dict("cpu")
                    assert data["special_tokens"] == {"image_id": 200054}
                    assert batch.input.eq(200054).sum() == (2 if step == 0 else 0)
                    assert u.global_loss_tokens == (4 if step == 0 else 8)
                    # Only the debug embedding table uses 2019 instead of Mini's image ID.
                    data["input"] = batch.input.masked_fill(batch.input == 200054, model.config.image_token_id)
                    data["special_tokens"] = {"image_id": model.config.image_token_id}
                    x, y, kw, lkw = model.preprocess_inputs(
                        data, parallelism_context=ctx, parallelism=ParallelismConfig(), max_num_documents=None
                    )
                    assert kw["special_tokens"] == {"image_id": model.config.image_token_id}
                    assert torch.equal(lkw["loss_weights"], y.ne(-100).float())
                    if step == 0:
                        assert kw["grid_thw"].tolist() == [[1, 1, 2]]
                        assert y.tolist() == [98, -100, -100, -100, -100, 99, 100, 101]
                    else:
                        assert "pixel_values" not in kw and "grid_thw" not in kw
                    with torch.no_grad():
                        logits = model(x, **kw)
                        assert torch.isfinite(logits).all()
                    assert len(calls) == 1
                    pixels, grid = calls.pop()
                    assert grid.tolist() == [[1, 1, 2 if step == 0 else 1]]
                    assert pixels.shape == (2 - step, 40, 40, 3)
                    if step == 0:
                        torch.testing.assert_close(pixels, kw["pixel_values"])
                    if step:
                        # Isolate the dependency at the vision output: CPU FlexAttention has no backward.
                        features = outputs.pop().detach().requires_grad_()
                        hidden = torch.ones_like(features, requires_grad=True)
                        connected = add_zero_vision_dependency(hidden, features)
                        torch.testing.assert_close(connected, hidden)
                        connected.sum().backward()
                        assert features.grad is not None and not features.grad.any()
                        torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))
                        with torch.no_grad():
                            plain = model(x, **{k: v for k, v in kw.items() if k != "special_tokens"})
                        assert not calls
                        torch.testing.assert_close(plain, logits)
                    outputs.clear()
                    dl.commit(step)
    finally:
        dist.destroy_process_group()
