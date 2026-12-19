import json
import random
import sys
from contextlib import closing

import pytest

from docs.assets.ascend import smoke


def test_ascend_smoke(tmp_path):
    smoke.prepare(tmp_path)
    path = tmp_path / "data.jsonl"
    rng = random.Random(87)
    rows = [" ".join(f"t{rng.randrange(3, 2048)}" for _ in range(31)) for _ in range(64)]
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"text": text} for text in rows]
    with pytest.raises(FileExistsError):
        smoke.prepare(tmp_path)
    from titaninfra.engine import grain, pretrain

    model, train, streams = smoke.recipe(tmp_path)
    assert model.name == "kimi_k2_7/debugmodel" and train.use_torchtitan_npu and train.steps == 2
    assert train.data_backend == "grain" and streams[0].local == str(path)
    assert train.torchtitan_overrides == ["torchtitan_npu.override.common.rope.workaround"]
    with pytest.raises(ValueError):
        type(train).model_validate({**train.model_dump(exclude_unset=True), "torchtitan_overrides": ["other"]})
    spec = pretrain.build_model_spec(model, train)
    cfg, val = grain.loaders(streams, train, model, spec, train.tokenizer_path)
    import torch

    from titaninfra.engine._pretrain_helpers import build_torchtitan_trainer_config
    from titaninfra.engine.pretrain import _build_quantization_config
    from titaninfra.utils.resume import resolve_checkpoint_config

    setup = resolve_checkpoint_config(
        resume_from=None,
        ckpt_subdir=train.ckpt_subdir,
        dump_folder=train.dump_folder,
        hf_ckpt_path=None,
        task_name=train.task_name,
    )
    conf = build_torchtitan_trainer_config(
        model_spec=spec,
        hf_assets_path=train.tokenizer_path,
        dump_folder=setup.dump_folder,
        dataloader_cfg=cfg,
        validator_cfg=val,
        train_config=train,
        model_config=model,
        ckpt_setup=setup,
        ckpt_dir=setup.ckpt_subdir,
        build_quantization_config_fn=_build_quantization_config,
    )
    assert conf.override.imports == train.torchtitan_overrides
    part = spec.build()
    opt = conf.optim.optimizer.build(model_parts=[part])
    assert not any(x.requires_grad for x in part.vision_encoder.parameters())
    assert {x for group in opt.optimizers[0].param_groups for x in group["params"]} == {
        x for x in part.parameters() if x.requires_grad
    }
    for change in (
        dict(steps=3),
        dict(use_torchtitan_npu=False),
        dict(torchtitan_overrides=["other"]),
        dict(freeze_params=None),
    ):
        with pytest.raises(ValueError):
            grain.loaders(streams, train.model_copy(update=change), model, spec, train.tokenizer_path)
    with pytest.raises(ValueError):
        grain.loaders(streams, train, model.model_copy(update=dict(dp_shard=4)), spec, train.tokenizer_path)
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), tmp_path), nprocs=2)


def _worker(rank, store, root):
    import torch.distributed as dist

    from titaninfra.engine import grain, pretrain

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        model, train, streams = smoke.recipe(root)
        spec = pretrain.build_model_spec(model, train)
        cfg, _ = grain.loaders(streams, train, model, spec, train.tokenizer_path)
        with closing(
            cfg.build(
                dp_world_size=2, dp_rank=rank, tokenizer=None, max_context_length=64, num_tokens_per_microbatch=64
            )
        ) as dl:
            it = iter(dl)
            for _ in range(2):
                u = dl.prepare_step()
                assert u.global_input_tokens == u.global_loss_tokens == 128 and u.gas == 1
                b = next(it)
                assert (
                    not b.padding_mask.any()
                    and b.input.min() >= 3
                    and b.input.max() < 2048
                    and b.labels[:-1].equal(b.input[1:])
                )
                dl.commit(u.step)
            assert dl.index == 2
    finally:
        dist.destroy_process_group()
