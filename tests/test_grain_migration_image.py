"""Compare native image SFT batches and cursors across v3 and v5 archive boundaries."""

import gc
import hashlib
import json
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests import test_grain_kimi_pipeline as kimi
from tests import test_grain_migration as migration
from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_kimi_pipeline import assets as assets
from titaninfra.checkpointing import grain as checkpoints
from titaninfra.checkpointing.grain_migration import (
    MigrationError,
    PreloadControl,
    _image_optimizer,
    append_batch,
    checkpoint_sha256,
    prepare_replay,
    verify_migration,
)
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.config.data import validate_scheduling_combination
from titaninfra.data.grain_kimi_tokenizer import KimiProcessor, kimi_tokenizer_files
from titaninfra.data.grain_loader import GrainLoader, _batch_id
from titaninfra.data.grain_packing import digest, tensor_id
from titaninfra.data.multimodal.image_processor import KIMI_IMAGE_RECIPE
from titaninfra.engine import grain


def _full_sample_configs(stream, width, *, horizon=2, optimizer=None, freeze_params=None, shuffle=False, seed=37):
    """Exercise the registered Kimi adapter with fixed steps or a v5 finite quota."""
    from titaninfra.data.token_dataloader import TokenTextDataLoader
    from titaninfra.engine.pretrain import _preload_quota_schedule, build_model_spec
    from titaninfra.monitoring.stream_loss import resolve_stream_loss
    from titaninfra.utils.resume import CheckpointSetup

    root = Path(stream.local).parent
    model = make_test_model_config(
        name="kimi_k2_7/Kimi-VL-A3B", attn_mask_type="block_causal", dp_shard=1, ep=1, ep_backend="standard",
    )
    options = dict(
        tokenizer_path=str(kimi.ROOT), seq_len=width, global_batch_size=1, shuffle=shuffle, shuffle_seed=seed,
        dump_folder=str(root), accelerator_graph="off", logging={"metrics": {"interval": 1, "stream_loss": True}},
        optimizer=optimizer, freeze_params=freeze_params,
    )
    if stream.choose is None:
        options["steps"] = horizon
    previous = recipe(data_loading="full_preload", **options)
    current = recipe(grain_budget_policy="cumulative", grain_end_policy="strict", **options)
    validate_scheduling_combination([stream], previous)
    plan = None
    if stream.choose is not None:
        setup = CheckpointSetup("checkpoints", str(root), None, False)
        trained, plan, version = _preload_quota_schedule(
            model, previous, [stream], setup, str(kimi.ROOT), dp=1, gas=1, global_bs=1
        )
        assert version == (5 if (root / "checkpoints/step-1/.metadata").is_file() else None)
        assert trained.steps == plan.steps == horizon
    legacy = TokenTextDataLoader.Config(
        streams=[stream], quota_plan=plan, training_steps=horizon, gas=1,
        stream_loss_ids=resolve_stream_loss([stream], previous, model).ids,
        hf_tokenizer_path=previous.tokenizer_path, label_vocab_size=kimi.LOSS_VOCAB,
        shuffle=previous.shuffle, shuffle_seed=previous.shuffle_seed,
    )
    native, _ = grain.loaders([stream], current, model, build_model_spec(model, current), str(kimi.ROOT))
    assert legacy.stream_loss_ids == native.stream_loss_ids == ("chat",)
    return SimpleNamespace(model=model, previous=previous, current=current, legacy=legacy, native=native)


def _no_pack_configs(stream):
    """Construct data-layer controls only. Public full_preload rejects image no_pack."""
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    shared = dict(streams=[stream], stream_loss_ids=("chat",), shuffle=False, label_vocab_size=kimi.LOSS_VOCAB)
    legacy = TokenTextDataLoader.Config(**shared, shuffle_seed=37, hf_tokenizer_path=str(kimi.ROOT), gas=1)
    native = GrainLoader.Config(
        **shared,
        seed=37,
        global_batch_size=1,
        mode="strict",
        budget_policy="cumulative",
        processors=[KimiProcessor(str(kimi.ROOT), messages=True)],
        asset_files=[kimi_tokenizer_files(kimi.ROOT)],
        pad_id=kimi.hf().pad_token_id,
        weighted=True,
    )
    return legacy, native


@contextmanager
def _loaders(stream, width):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    options = dict(
        dp_world_size=1, dp_rank=0, tokenizer=kimi.native(),
        max_context_length=width, num_tokens_per_microbatch=width,
    )
    if stream.pack_strategy.value == "full_sample":
        configs = _full_sample_configs(stream, width)
        legacy, native = configs.legacy, configs.native
    else:
        legacy, native = _no_pack_configs(stream)
    with ExitStack() as stack:
        old = TokenTextDataLoader(legacy, **options)
        stack.callback(old.close)
        grain = native.build(**options, vision_processor=None)
        stack.callback(grain.close)
        assert old.quota_plan.steps == grain.main_steps == 2
        assert old.quota_plan.padding_rows == 0 and old.quota_plan.has_images
        yield old, grain


def _advance(old, grain, index, documents):
    count = len(documents)
    ids = [token for tokens, _ in documents for token in tokens]
    labels = [label for _, targets in documents for label in targets]
    positions = [i for tokens, _ in documents for i in range(len(tokens))][:-1]
    n = len(ids) - 1
    supervised = sum(y != -100 for y in labels[1:])
    width = old.size
    pad = width - n
    previous = next(old)
    (draw,) = old.last_draw
    assert (draw.stream, draw.position, draw.reused) == (0, index, False)
    info = grain.prepare_step()
    assert (info.step, info.gas, info.global_trajectories) == (index, 1, count)
    (ref,) = grain.planner.refs
    assert ref.spans == old.quota_plan.rows[draw.position].spans
    for offset, (span, (tokens, _)) in enumerate(zip(ref.spans, documents, strict=True)):
        assert (span.occurrence.epoch, span.occurrence.index) == (0, index * count + offset)
        assert (span.start, span.stop) == (0, len(tokens))
    assert info.global_input_tokens == draw.input_tokens == n
    assert info.global_loss_tokens == draw.loss_tokens == supervised
    assert info.rank_inputs == (n,) and info.rank_losses == (supervised,)
    assert info.per_stream == {"chat": (n, supervised, count)}
    assert (info.physical_slots, info.in_row_padding, info.dummy_slots) == (width, pad, 0)

    current = next(iter(grain))
    assert current.input.tolist() == ids[:-1] + [kimi.hf().pad_token_id] * pad
    assert current.positions.tolist() == positions + [-1] * pad
    assert current.labels.tolist() == labels[1:] + [-100] * pad
    assert current.padding_mask.tolist() == [False] * n + [True] * pad
    assert current.labels.eq(163586).sum().item() == count
    grids = [[1, 2, 4], [1, 6, 2]] * count
    colors = ([[255, 0, 0]] * 8 + [[0, 0, 255]] * 12) * count
    for batch in (previous, current):
        assert batch.input.numel() == info.physical_slots
        assert batch.loss_token_counts.item() == supervised and batch.routing_token_counts.item() == n
        assert batch.model_kwargs["grid_thw"].tolist() == (grids[::-1] if index else grids)
        kimi.check_rgb(batch, colors[::-1] if index else colors)
        loss = batch.model_kwargs["loss_kwargs"]
        assert loss["stream_ids"].tolist() == [0] * n + [-1] * pad
        assert loss["loss_weights"].tolist() == [float(y != -100) for y in labels[1:]] + [0.0] * pad
        assert loss["loss_weights"].sum().item() == supervised
    torch.testing.assert_close(previous.model_kwargs, current.model_kwargs, rtol=0, atol=0)
    assert torch.equal(previous.labels, current.labels)
    assert torch.equal(previous.padding_mask, current.padding_mask)
    assert previous.input.tolist() == ids[:-1] + [kimi.native().eos_id] * pad
    assert previous.positions.tolist() == positions + list(range(pad))
    # Raw v5 collation fills spare slots with EOS and local positions. Grain
    # materializes PAD and -1 before collation. Keep this migration gap visible.
    seals = _batch_id(previous), _batch_id(current)
    assert (seals[0] == seals[1]) == (pad == 0)
    grain.commit(info.step)
    assert grain.committed_input_tokens == (index + 1) * n
    return info, seals, old.state_dict(), grain.state_dict()


def _source(tmp_path, padding, *, packed):
    _, media = kimi.images(tmp_path)
    left = [kimi.chat_row(media, ["a.png", "b.png"], answer) for answer in ("AC" if packed else "A")]
    right = [kimi.chat_row(media, ["b.png", "a.png"], answer) for answer in ("BD" if packed else "B")]
    rows = left + right
    first = [kimi.chat_oracle(row, (2, 3)) for row in left]
    second = [kimi.chat_oracle(row, (3, 2)) for row in right]
    length = sum(len(ids) for ids, _ in first)
    assert length == sum(len(ids) for ids, _ in second)
    width = length - 1 + padding
    path = tmp_path / "chat.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(row["messages"]) for row in rows]}), path)
    stream = StreamConfig(
        local=str(path), stream_id="chat", family="kimi_vl", tokenizer_name="kimi_vl", choose=len(rows),
        **(dict(kimi.CHAT, resolution_policy=ResolutionPolicy()) if packed else dict(kimi.CHAT, pack_strategy="no_pack")),
    )
    return stream, width, first, second


def _compare(tmp_path, padding, *, packed):
    stream, width, first, second = _source(tmp_path, padding, packed=packed)
    checkpoint = tmp_path / "checkpoints/step-1"
    recipes = ((0, KIMI_IMAGE_RECIPE),) if packed else ()
    with _loaders(stream, width) as (old, grain):
        _, initial, cursor, native = _advance(old, grain, 0, first)
        assert cursor == dict(
            token_loader_version=5, yielded=(1, 1, 1, width, recipes, old.quota_plan.digest, 2), world_size=1
        )
        dcp.save({"dataloader": old, "grain": grain}, checkpoint_id=checkpoint, no_dist=True)
        expected = _advance(old, grain, 1, second)
        assert all(a != b for a, b in zip(initial, expected[1], strict=True))
    with _loaders(stream, width) as (old, grain):
        dcp.load({"dataloader": old, "grain": grain}, checkpoint_id=checkpoint, no_dist=True)
        assert old.state_dict() == cursor and grain.state_dict() == native
        assert _advance(old, grain, 1, second) == expected
        with pytest.raises(StopIteration):
            next(old)
        assert grain.prepare_step() is None


@pytest.mark.parametrize("padding", [0, 3], ids=["exact-image-row", "padded-image-drift"])
def test_v5_image_sft_delivery_and_native_cursor_restart(tmp_path, padding):
    _compare(tmp_path, padding, packed=False)


@pytest.mark.parametrize("padding", [0, 3], ids=["exact-packed-row", "padded-packed-drift"])
def test_v5_full_sample_image_sft_delivery_and_native_cursor_restart(tmp_path, padding):
    _compare(tmp_path, padding, packed=True)


def _tiny_kimi(width, *, compact=False, preload_freeze=()):
    from torchtitan.models.common.attention import FlexInnerAttention

    from titaninfra.models.kimi_k2_7 import model_registry

    # Keep real token IDs, the dense MLA prefix and MoonViT's patch merger.
    # The CPU Flex reference consumes the tower's supported legacy per-image mask.
    spec = model_registry("debugmodel", seq_len=width)
    spec.layers = spec.layers[:1]
    if compact:
        # Keep the real vocabulary on both sides of the decoder while
        # bounding the two wide AdamW states and three FULL checkpoints.
        from titaninfra.models.kimi_k2_7 import flavors

        dim = 64
        spec.dim = spec.tok_embeddings.embedding_dim = spec.lm_head.in_features = spec.norm.normalized_shape = dim
        spec.lm_head.param_init = flavors._output_linear_init(dim)
        spec.layers = flavors._build_kimi_layers(
            n_layers=1, n_dense_layers=1, dim=dim, n_heads=2, q_lora_rank=0, kv_lora_rank=64,
            qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, mscale=0.70,
            dense_hidden_dim=128, moe_hidden_dim=64, num_experts=8, num_shared_experts=2, router_top_k=3,
            router_score_func=flavors.Softmax.Config(), attn_backend="flex", rope=spec.layers[0].attention.rope,
            enable_sp=False, enable_ep=False,
        )
        spec.vision_encoder = flavors._vision_encoder_config(
            dim=64, ffn_dim=128, num_layers=1, num_heads=2, patch_size=14, init_pos_emb_height=16,
            init_pos_emb_width=16, text_hidden_size=dim,
        )
    spec.vision_encoder.num_layers = 1
    spec.vision_encoder.block.attn.inner_attention = FlexInnerAttention.Config()
    spec.vocab_size = spec.tok_embeddings.num_embeddings = spec.lm_head.out_features = kimi.LOSS_VOCAB
    if preload_freeze:
        from titaninfra.engine._pretrain_helpers import _bind_target_freeze

        spec = _bind_target_freeze(spec, preload_freeze, legacy_zero_lr=False)
    model = spec.build()
    model.init_states(buffer_device=torch.device("cpu"))
    return model.train()


def _image_inputs(model, mesh, batch):
    from torchtitan.config.parallelism import ParallelismConfig

    return model.preprocess_inputs(
        batch.to_input_dict("cpu"),
        parallelism_context=SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mesh),
        parallelism=ParallelismConfig(),
        global_routing_token_counts=batch.routing_token_counts,
    )


def _image_result(model, mesh, batch, split, n):
    from torchtitan.components.loss import CrossEntropyLoss

    from titaninfra.data.loss import WeightedCELoss

    tokens, labels, kwargs, loss_kwargs = _image_inputs(model, mesh, batch)
    attention = model.layers["0"].attention
    mla = attention.inner_attention
    mask = kwargs["attention_metadata"][type(mla)]
    idx = torch.arange(tokens.numel())
    visible = mask.mask_mod(torch.tensor(0), torch.tensor(0), idx[:, None], idx)
    expected = torch.block_diag(torch.ones(split, split), torch.ones(n - split, n - split)).bool().tril()
    assert visible[:n, :n].equal(expected) and not visible[:n, n:].any()
    logits = model(tokens, **kwargs)
    loss, _ = WeightedCELoss(CrossEntropyLoss.Config().build())(
        logits, labels, global_loss_token_counts=batch.loss_token_counts, **loss_kwargs
    )
    valid = labels.ne(-100)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits[valid], labels[valid]))
    tower = model.vision_encoder
    gradients = torch.autograd.grad(
        loss, (tower.patch_embed.weight, tower.projector.linear_2.weight, attention.wq.weight)
    )
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and gradient.count_nonzero() > 0
    (peak,) = mla.inner_attention.max_attention_logits_H
    assert torch.isfinite(peak).all() and peak.max() < 100
    mla.inner_attention.max_attention_logits_H.clear()
    return logits[:n].detach().clone(), loss.detach(), gradients, mask


def test_v5_full_sample_image_padding_semantics(tmp_path, mtp_mesh, cpu_flex_reference):
    """CPU gradient control only. Padded query scores can still change the subsequent QK-Clip decision."""
    from titaninfra.engine.grain import model_batch

    stream, width, first, _ = _source(tmp_path, 3, packed=True)
    split = len(first[0][0])
    with _loaders(stream, width) as (old, grain):
        previous = next(old)
        update = grain.prepare_step()
        current = model_batch(next(iter(grain)), grain)
        n = update.global_input_tokens
        assert width == n + 3 and update.global_trajectories == 2
        assert previous.input[n:].ne(current.input[n:]).all()
        assert previous.positions[n:].ne(current.positions[n:]).all()
        assert previous.labels.equal(current.labels) and previous.padding_mask.equal(current.padding_mask)
        grain.commit(update.step)

    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        torch.random.default_generator.manual_seed(37)
        model = _tiny_kimi(width)
        reference, before, old_grads, old_mask = _image_result(model, mtp_mesh, previous, split, n)
        actual, after, new_grads, new_mask = _image_result(model, mtp_mesh, current, split, n)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(after, before)
        torch.testing.assert_close(new_grads, old_grads)

        # Alter only image 0 in document 0. The answer must depend on it,
        # while every logit in the independently packed document stays fixed.
        with torch.no_grad():
            tokens, _, kwargs, _ = _image_inputs(model, mtp_mesh, current)
            patches = kwargs["grid_thw"][0].prod().item()
            pixels = kwargs["pixel_values"].clone()
            pixels[:patches] = pixels[patches : 2 * patches]
            kwargs["pixel_values"] = pixels
            changed = model(tokens, **kwargs)
            supervised = current.labels[:split].ne(-100)
            assert not torch.allclose(changed[:split][supervised], actual[:split][supervised])
            torch.testing.assert_close(changed[split:n], actual[split:])

        # Isolate the visibility of the final real key to the first padded
        # query. These are synthetic Q/K scores, independent of model weights.
        inner = model.layers["0"].attention.inner_attention.inner_attention
        inner.max_attention_logits_H.clear()
        q, k, v = torch.zeros(3, width, 1, 1)
        q[n] = 101
        k[n - 1] = 1
        for mask in (old_mask, new_mask):
            inner(q, k, v, attention_metadata=mask, scale=1.0)
        assert [score.item() for score in inner.max_attention_logits_H] == [0.0, 101.0]


def _three_image_steps(root, *, frozen=False, version=5, extra=False, shuffle=False, seed=37):
    stream, width, first, second = _source(root, 0, packed=True)
    media = root / "assets"
    left = kimi.chat_row(media, ["a.png", "b.png"], "E")
    right = kimi.chat_row(media, ["b.png", "a.png"], "F")
    third = [kimi.chat_oracle(left, (2, 3)), kimi.chat_oracle(right, (3, 2))]
    assert sum(len(ids) for ids, _ in third) == width + 1
    messages = pq.read_table(stream.local)["messages"].to_pylist()
    messages.extend(json.dumps(row["messages"]) for row in (left, right))
    if extra:
        messages.append(json.dumps(kimi.chat_row(media, ["a.png", "b.png"], "G")["messages"]))
    pq.write_table(pa.table({"messages": messages}), stream.local)
    stream = stream.model_copy(update={"choose": len(messages) if version == 5 else None})
    configs = _full_sample_configs(
        stream, width, horizon=3, optimizer={"implementation": "for-loop"},
        freeze_params=["vision_encoder"] if frozen else None, shuffle=shuffle, seed=seed,
    )
    return configs, (first, second, third)


@pytest.fixture
def image_cpu(mtp_mesh, cpu_flex_reference, monkeypatch):
    """One real Gloo rank. Preserve the native MLA clipping hook on unsharded CPU parameters."""
    from torch.distributed.tensor import DTensor, Replicate

    from titaninfra.models.kimi_k2_7 import qk_clip

    loss_mesh = mtp_mesh["dp"]
    scale = qk_clip._scale_mla_heads
    clips = []

    def replicated(weight, scales, **kwargs):
        # The CPU fixture omits FSDP. Give the original QK-Clip write a
        # singleton replicated view of exactly the same parameter storage.
        view = DTensor.from_local(weight.detach(), loss_mesh, (Replicate(),), run_check=False)
        assert view.to_local().data_ptr() == weight.data_ptr()
        scale(view, scales, **kwargs)
        clips.append(scales.tolist())

    monkeypatch.setattr(qk_clip, "_scale_mla_heads", replicated)
    with torch.random.fork_rng(devices=[]), torch.compiler.set_stance("force_eager"):
        yield mtp_mesh, clips


def _image_engine(train, mesh, configs):
    from torchtitan.components.optim import Optim

    from tests import test_mtp_training_stages as stages
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.optimizers.resume import LRSchedulersContainer

    class CpuContext(SimpleNamespace):
        def get_mesh(self, name):
            return {"loss": mesh["dp"]}[name]

    torch.random.default_generator.manual_seed(37)
    # Preload applies ownership at model construction. Grain binds the
    # declared vision boundary in its native optimizer builder instead.
    patterns = tuple(train.freeze_params or ()) if not train.uses_grain else ()
    model = _tiny_kimi(train.seq_len, compact=True, preload_freeze=patterns)
    optim = Optim.Config(
        optimizer=_build_optimizer_config(train, [], configs.model, model.config, streams=configs.native.streams),
        lr_scheduler=LRSchedulersContainer.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1),
        max_norm=train.max_grad_norm,
    )
    # Extend only the CPU harness's context to expose the QK-Clip loss mesh.
    with patch.object(stages, "SimpleNamespace", CpuContext):
        engine = stages._engine(model, "sft", mesh, optim_config=optim)
    engine.config.model = model.config
    if train.uses_grain and train.freeze_params:
        from titaninfra.engine.vision_optimizer import bind_trainable_clipping

        bind_trainable_clipping(engine.optim, engine.model_parts)
    engine.config.training.num_tokens_per_microbatch_per_dp_rank = train.seq_len
    engine.loss_fn = WeightedCELoss(engine.loss_fn)
    return engine


def _image_loader(stack, cfg, width):
    loader = cfg.build(
        dp_world_size=1, dp_rank=0, tokenizer=kimi.native(), vision_processor=None,
        max_context_length=width, num_tokens_per_microbatch=width,
    )
    stack.callback(loader.close)
    return loader


def _image_trainer(stack, root, configs, cpu, *, attempt=1, old=False, replay=None):
    from titaninfra.checkpointing.manager import TitanInfraCheckpointManager

    root.mkdir(exist_ok=True)
    train = (configs.previous if old else configs.current).model_copy(update={"dump_folder": str(root)})
    if old:
        from titaninfra.data.token_dataloader import TokenTextDataLoader

        loader = TokenTextDataLoader(
            configs.legacy, dp_world_size=1, dp_rank=0, tokenizer=kimi.native(),
            max_context_length=train.seq_len, num_tokens_per_microbatch=train.seq_len,
        )
        stack.callback(loader.close)
    else:
        choice = checkpoints.select(train, migration.setup(root))
        cfg = replay if replay is not None else configs.native
        if choice.data:
            assert replay is None
            options = grain.resume_options(choice.data, train)
            cfg = replace(cfg, saved_target=options["saved_target"], saved_mix_unit=options["saved_mix_unit"])
        loader = _image_loader(stack, cfg, train.seq_len)
        assert loader.main_steps == 3 and loader.packed_trace is None
    engine = _image_engine(train, cpu[0], configs)
    manager = engine.checkpointer = TitanInfraCheckpointManager.Config(
        folder=str(root / "checkpoints"), keep_latest_k=0, interval=1,
        last_save_model_only=False, export_dtype="float32", last_save_in_hf=False,
    ).build(
        model_parts=engine.model_parts, optimizers=engine.optim.optimizers, lr_schedulers=engine.optim.lr_schedulers,
        ema=None, sd_adapter=None, extra_states={"dataloader": loader, "train_state": migration._Progress(engine)},
    )
    stack.callback(manager.close)
    if old and train.freeze_params:
        from titaninfra.checkpointing.preload import PreloadFreeze, bind_preload_freeze
        from titaninfra.engine.pretrain import _preload_ownership

        root_ownership, _ = _preload_ownership(engine)
        freeze = PreloadFreeze(tuple(train.freeze_params), train.optimizer.name)
        bind_preload_freeze(engine, freeze, ownership=root_ownership)
    trainer = SimpleNamespace(
        engine=engine, config=engine.config, train=train, old=old, finite=configs.legacy.quota_plan is not None,
        masked=True, dataloader=loader,
        output=SimpleNamespace(identity=SimpleNamespace(run_id=root.name, attempt=attempt)),
        metrics_processor=SimpleNamespace(scalars_enabled=False), clips=cpu[1],
    )
    if not old:
        engine.grain_group = loader.group
        trainer.grain_key = json.loads(loader.state_dict()["data_plan"])["planner"]["key"]
        trainer.grain_target = loader.target
        trainer.events = stack.enter_context((root / f"events-{attempt}").open("w"))
        tx = trainer.transaction = checkpoints.Transaction(trainer, choice, train)
        tx.validate(tx.load(manager.load))
    return trainer


def _image_manifest(root, trainer, configs):
    # Complete the fixture's resolved model before pinning any archive bytes.
    migration._archive(root, trainer, configs.native, trainer.train.data_loading)
    manifest = root / "resolved_config.json"
    run = root / "run.json"
    payload = json.loads(manifest.read_text())
    del payload["sha256"]
    payload["model"] = configs.model.model_dump(mode="json")
    payload["cpu_fixture"] = dict(
        flavor="debugmodel", layers=1, vision_layers=1, dim=64, vision_dim=64, vocab_size=kimi.LOSS_VOCAB,
    )
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    manifest.write_text(json.dumps(dict(payload, sha256=checksum)))
    run.write_text(json.dumps(dict(json.loads(run.read_text()), resolved_config_sha256=checksum)))


def _observed_step(trainer, documents, *, indices=None):
    """Run the actual old engine or Grain update. Retain only digests of large model leaves."""
    from tests.test_mtp_training_stages import _backward

    engine, loader = trainer.engine, trainer.dataloader
    model = engine.model_parts[0]
    leaves = [model.layers["0"].attention.wq.weight]
    frozen = {}
    if trainer.train.freeze_params:
        assert trainer.train.freeze_params == ["vision_encoder"]
        frozen = {k: tensor_id(p.detach()) for k, p in model.named_parameters() if k.startswith("vision_encoder.")}
        assert "vision_encoder.patch_embed.weight" in frozen and "vision_encoder.projector.linear_2.weight" in frozen
        assert set(model._target_ownership.frozen) == frozen.keys()
    else:
        leaves.extend((model.vision_encoder.patch_embed.weight, model.vision_encoder.projector.linear_2.weight))
    before = [tensor_id(p.detach()) for p in leaves]
    (adam,) = engine.optim.optimizers.optimizers
    rates = tuple(float(group["lr"]) for group in adam.param_groups)
    assert all(x > 0 for x in rates)
    trainer.clips.clear()
    if trainer.old:
        batch = next(loader)
        (draw,) = loader.last_draw
        assert draw.position == engine.num_completed_steps and not draw.reused
        if trainer.finite:
            ref = loader.quota_plan.rows[draw.position]
        else:
            assert draw.stream == draw.epoch == 0 and loader.quota_plan is None
            spans = loader._spans[draw.stream, draw.epoch][draw.position]
        _backward(engine, batch)
        engine.optim_step()
    else:
        unit = loader.prepare_step()
        assert unit.gas == 1 and unit.global_trajectories == 2
        assert unit.physical_slots == unit.global_input_tokens == trainer.train.seq_len
        (ref,) = loader.planner.refs
        batch = next(iter(loader))
        assert int(batch.loss_token_counts) == unit.global_loss_tokens
        grain.update(trainer, grain.dense_step, iter([batch]))
    step = engine.num_completed_steps
    assert engine.ntokens_seen == step * trainer.train.seq_len
    assert len(trainer.clips) == 2 and not model.layers["0"].attention.inner_attention.inner_attention.max_attention_logits_H
    for original, param in zip(before, leaves, strict=True):
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.count_nonzero()
        assert tensor_id(param.detach()) != original and adam.state[param]["step"].item() == step
    if frozen:
        model._target_ownership.verify(engine.model_parts, engine.optim.optimizers, clipping=engine.optim.parameters)
        for name, param in model.named_parameters():
            if name in frozen:
                assert not param.requires_grad and param.grad is None and param not in adam.state
                assert tensor_id(param.detach()) == frozen[name]
            else:
                assert param.requires_grad and param in adam.state
                assert set(adam.state[param]) == {"step", "exp_avg", "exp_avg_sq"}
                assert adam.state[param]["step"].item() == step
    ids = [token for tokens, _ in documents for token in tokens]
    labels = [y for _, targets in documents for y in targets]
    assert batch.input.tolist() == ids[:-1] and batch.labels.tolist() == labels[1:]
    assert batch.positions.tolist() == [i for tokens, _ in documents for i in range(len(tokens))][:-1]
    assert batch.labels.eq(163586).sum().item() == 2 and not batch.padding_mask.any()
    assert batch.loss_token_counts.item() == sum(y != -100 for y in labels[1:])
    if not trainer.old or trainer.finite:
        assert all(s.occurrence.epoch == 0 for s in ref.spans)
        spans = tuple((s.occurrence.index, s.start, s.stop) for s in ref.spans)
    if indices is None:
        indices = (2 * (step - 1), 2 * (step - 1) + 1)
    assert spans == tuple((i, 0, len(doc[0])) for i, doc in zip(indices, documents, strict=True))
    red, blue = [[255, 0, 0]] * 8, [[0, 0, 255]] * 12
    a, b = [1, 2, 4], [1, 6, 2]
    # Source documents A,C,E show red then blue. B,D,F use the opposite order.
    direct = (0, 1, 4)
    kimi.check_rgb(batch, [pixel for i in indices for pixel in (red + blue if i in direct else blue + red)])
    assert batch.model_kwargs["grid_thw"].tolist() == [grid for i in indices for grid in ((a, b) if i in direct else (b, a))]
    receipt = dict(
        batch=_batch_id(batch), rates=rates, loss=engine.loss.item(), clip=tuple(trainer.clips),
        parameters={k: tensor_id(p.detach()) for k, p in model.named_parameters()},
        gradients={k: tensor_id(p.grad.detach()) for k, p in model.named_parameters() if p.grad is not None},
        adam={
            k: {name: tensor_id(x.detach()) if torch.is_tensor(x) else x for name, x in adam.state[p].items()}
            for k, p in model.named_parameters() if p in adam.state
        },
    )
    return receipt, (("chat", 0, spans),), batch


def _image_archive(root, configs, documents, cpu, *, order=None):
    updates = []
    trace = ""
    with ExitStack() as stack:
        original = _image_trainer(stack, root, configs, cpu, old=True)
        loader = original.dataloader
        plan = loader.quota_plan
        if plan is None:
            assert configs.previous.steps == 3 and loader.mix_unit == "row"
            admitted = len(loader._rows[0])
            excluded = sum(loader.exclusions[0].values())
        else:
            assert plan.has_images and not plan.padding_rows and plan.steps == 3
            admitted = len(plan.streams[0].admitted)
            excluded = sum(plan.streams[0].exclusions.values())
        for i, pair in enumerate(documents):
            indices = None if order is None else order[i]
            if indices is not None:
                pair = [documents[j // 2][j % 2] for j in indices]
            receipt, rows, batch = _observed_step(original, pair, indices=indices)
            updates.append(receipt)
            prefix = trace
            trace = append_batch(prefix, rows=rows, batch=batch, masked=True)
            if not i:
                state = loader.state_dict()
                version = state["token_loader_version"]
                assert version == (3 if plan is None else 5)
                cursor = (1, 1, 1, configs.previous.seq_len, ((0, KIMI_IMAGE_RECIPE),))
                assert state["yielded"] == (cursor if plan is None else (*cursor, plan.digest, 3))
                assert original.engine.checkpointer.save(1)
                _image_manifest(root, original, configs)
        if plan is not None:
            with pytest.raises(StopIteration):
                next(loader)
    # Keep the text, grids, foreground masks and last two images untouched.
    # A changed first image on just the final step must invalidate the full trace.
    pixels = batch.model_kwargs["pixel_values"].clone()
    pixels[:8] = pixels[8:16]
    changed = replace(batch, model_kwargs=dict(batch.model_kwargs, pixel_values=pixels))
    wrong = append_batch(prefix, rows=rows, batch=changed, masked=True)
    assert wrong != trace
    # Move a real target to the next document boundary, retaining both the
    # binary mask and total denominator. This would train a cross-document label.
    labels = batch.labels.clone()
    boundary = rows[0][2][0][2] - 1
    assert labels[boundary] == -100
    labels[boundary] = labels[-1]
    labels[-1] = -100
    loss = dict(batch.model_kwargs["loss_kwargs"], loss_weights=labels.ne(-100).float())
    crossed = replace(batch, labels=labels, model_kwargs=dict(batch.model_kwargs, loss_kwargs=loss))
    with pytest.raises(MigrationError, match="cross a boundary"):
        append_batch(prefix, rows=rows, batch=crossed, masked=True)

    path = root / "checkpoints/step-1"
    control = PreloadControl(
        backend="full_preload", sampler_version=version, world_size=1,
        run_sha256=migration._sha(root / "run.json"), checkpoint_sha256=checkpoint_sha256(path),
        source_sha256=migration._sha(configs.native.streams[0].local),
        assets_sha256=digest([migration._sha(f) for f in configs.native.asset_files[0]]),
        admitted_records=admitted, excluded_records=excluded,
        trace_sha256=trace,
    )
    assert not control.excluded_records
    return dict(source_attempt=root, source_checkpoint=path, control=control), updates, wrong


def _check_frozen_image_archive(origin, cfg, keys):
    # Verify the native manager's identity and payload before changing
    # isolated copies of the metadata. Keep the original DCP untouched.
    rules = ["vision_encoder"]
    _, tag = _image_optimizer(keys, freeze_params=rules)
    assert tag and tag.startswith("titaninfra_preload_freeze_v1_frozen_")
    marker = "train_state." + tag
    state = {"train_state": {tag: False}}
    dcp.load(state, checkpoint_id=origin["source_checkpoint"], no_dist=True)
    assert state["train_state"][tag] is True
    assert not any(k.startswith(("optimizer.state.vision_encoder.", "optimizer.param_groups.vision_encoder.")) for k in keys)

    def reject(metadata):
        with pytest.raises(MigrationError, match="freeze|frozen"):
            _image_optimizer(metadata, freeze_params=rules)

    unmarked = keys.copy()
    del unmarked[marker]
    reject(unmarked)
    reject(unmarked | {marker.replace("_frozen_", "_zero_lr_"): keys[marker]})
    reject(unmarked | {marker[:-64] + "0" * 64: keys[marker]})
    with pytest.raises(MigrationError, match="freeze"):
        _image_optimizer(keys)
    with pytest.raises(MigrationError, match="freeze"):
        _image_optimizer(keys, freeze_params=["vision_encoder.projector"])

    patch_name = "vision_encoder.patch_embed.weight"
    text = "layers.0.attention.wq.weight"
    for missing in (
        patch_name, "vision_encoder.projector.linear_2.weight",
        f"optimizer.param_groups.{text}.lr", f"optimizer.param_groups.{text}.initial_lr",
        f"optimizer.state.{text}.step", f"optimizer.state.{text}.exp_avg", f"optimizer.state.{text}.exp_avg_sq",
    ):
        incomplete = keys.copy()
        del incomplete[missing]
        reject(incomplete)
    reject(keys | {f"optimizer.state.{text}.exp_avg": keys[patch_name]})
    reject(keys | {f"optimizer.state.{patch_name}.step": keys[f"optimizer.state.{text}.step"]})
    reject(keys | {f"optimizer.param_groups.{patch_name}.weight_decay": keys[f"optimizer.param_groups.{text}.lr"]})

    # Re-sign only the manifest. Its optimizer claim must still agree
    # with the independently pinned full checkpoint.
    original = origin["source_attempt"]
    payload = json.loads((original / "resolved_config.json").read_text())
    assert payload["train"].pop("freeze_params") == rules
    changed = migration._manifest_copy(original, original.parent / "unmarked-recipe", payload)
    pin = replace(origin["control"], run_sha256=migration._sha(changed / "run.json"))
    with pytest.raises(MigrationError, match="freeze"):
        prepare_replay(**(origin | {"control": pin, "source_attempt": changed}), cfg=cfg)


@pytest.mark.parametrize("frozen", [False, True], ids=["train-vision", "freeze-vision"])
def test_v5_full_width_image_archive_replay_and_two_grain_restarts(tmp_path, image_cpu, frozen, monkeypatch):
    configs, docs = _three_image_steps(tmp_path, frozen=frozen)
    origin, updates, wrong = _image_archive(tmp_path / "original", configs, docs, image_cpu)
    assert origin["control"].sampler_version == 5
    # Only the source fixture needs the retired execution path.
    monkeypatch.setitem(sys.modules, "titaninfra.checkpointing.preload", None)
    monkeypatch.setitem(sys.modules, "titaninfra.data.token_dataloader", None)
    _verify_image_replay(tmp_path, image_cpu, configs, docs, origin, updates, wrong)


def test_v3_full_width_image_archive_replay_and_two_grain_restarts(tmp_path, image_cpu):
    configs, docs = _three_image_steps(tmp_path, version=3)
    original = tmp_path / "original"
    origin, updates, wrong = _image_archive(original, configs, docs, image_cpu)
    assert origin["control"].sampler_version == 3
    assert "preload_quota" not in json.loads((original / "run.json").read_text())
    gc.collect()
    with ExitStack() as stack:
        # Actually reload the unmodified v3 FULL checkpoint before checking
        # the next image, QK-Clip scales, gradients and AdamW state.
        restored = _image_trainer(stack, original, configs, image_cpu, attempt=2, old=True)
        assert restored.engine.checkpointer.load(step=1)
        assert restored.dataloader.state_dict()["yielded"] == (
            1, 1, 1, configs.previous.seq_len, ((0, KIMI_IMAGE_RECIPE),)
        )
        for pair, expected in zip(docs[1:], updates[1:], strict=True):
            actual, _, _ = _observed_step(restored, pair)
            assert actual == expected
    del restored
    with patch("titaninfra.data.multimodal.image_processor.KIMI_IMAGE_RECIPE", "changed-grid"):
        with pytest.raises(MigrationError, match="v3 image cursor"):
            prepare_replay(**origin, cfg=configs.native)
    for field in ("source_sha256", "assets_sha256"):
        pin = replace(origin["control"], **{field: "0" * 64})
        with pytest.raises(MigrationError, match="asset pin"):
            prepare_replay(**(origin | {"control": pin}), cfg=configs.native)
    for changes in (dict(steps=None), dict(steps=2), dict(shuffle=True), dict(seed=38)):
        with pytest.raises(MigrationError):
            prepare_replay(**origin, cfg=replace(configs.native, **changes))
    _verify_image_replay(tmp_path, image_cpu, configs, docs, origin, updates, wrong)


def test_v3_image_matching_horizon_cannot_cover_an_undrawn_suffix(tmp_path, image_cpu):
    configs, docs = _three_image_steps(tmp_path, version=3, extra=True)
    origin, _, _ = _image_archive(tmp_path / "original", configs, docs, image_cpu)
    assert origin["control"].admitted_records == 7
    with pytest.raises(MigrationError, match="one complete image pass"):
        prepare_replay(**origin, cfg=configs.native)


def test_v3_shuffled_image_prefix_does_not_prove_the_next_update(tmp_path, image_cpu):
    """Both native samplers produce the same first full row but disagree after the saved cursor."""
    configs, docs = _three_image_steps(tmp_path, version=3, shuffle=True, seed=179)
    source = tmp_path / "original"
    legacy = ((2, 5), (3, 4), (0, 1))
    native = ((2, 5), (4, 0))
    origin, updates, _ = _image_archive(source, configs, docs, image_cpu, order=legacy)
    assert origin["control"].sampler_version == 3
    with ExitStack() as stack:
        old = _image_trainer(stack, source, configs, image_cpu, old=True, attempt=2)
        assert old.engine.checkpointer.load(step=1)
        restored, _, old_batch = _observed_step(old, [docs[1][1], docs[2][0]], indices=legacy[1])
        assert restored == updates[1]
    del old
    gc.collect()
    with ExitStack() as stack:
        fresh = _image_trainer(stack, tmp_path / "fresh", configs, image_cpu)
        for i, pair in enumerate(native):
            actual, _, batch = _observed_step(fresh, [docs[j // 2][j % 2] for j in pair], indices=pair)
            if i == 0:
                assert actual == updates[0]
        assert not torch.equal(batch.model_kwargs["grid_thw"], old_batch.model_kwargs["grid_thw"])
        assert not torch.equal(batch.model_kwargs["pixel_values"], old_batch.model_kwargs["pixel_values"])
        assert actual["gradients"] != restored["gradients"] and actual["adam"] != restored["adam"]
        assert actual["parameters"] != restored["parameters"]
    for cfg in (configs.native, replace(configs.native, shuffle=False)):
        with pytest.raises(MigrationError, match="v3 image shuffle"):
            prepare_replay(**origin, cfg=cfg)
    assert checkpoint_sha256(origin["source_checkpoint"]) == origin["control"].checkpoint_sha256


def _verify_image_replay(tmp_path, image_cpu, configs, docs, origin, updates, wrong):
    gc.collect()
    cfg, control = configs.native, origin["control"]
    assert control.admitted_records == 6
    keys = checkpoints.extents(origin["source_checkpoint"])
    frozen = bool(configs.previous.freeze_params)
    if frozen:
        _check_frozen_image_archive(origin, cfg, keys)
    else:
        for missing in ("vision_encoder.patch_embed.weight", "optimizer.state.layers.0.attention.wq.weight.exp_avg_sq"):
            incomplete = keys.copy()
            del incomplete[missing]
            with pytest.raises(MigrationError, match="complete unfrozen AdamW inventory"):
                _image_optimizer(incomplete)
        with pytest.raises(MigrationError, match="freeze"):
            _image_optimizer(keys, freeze_params=["vision_encoder"])
    # Repin a manifest with the same input, checkpoint and complete trace.
    # A matching loader cannot prove the original router layout.
    original = origin["source_attempt"]
    payload = json.loads((original / "resolved_config.json").read_text())
    assert payload["model"].get("moe_top_k") != 4
    payload["model"]["moe_top_k"] = 4
    changed = migration._manifest_copy(original, tmp_path / "router", payload)
    pin = replace(control, run_sha256=migration._sha(changed / "run.json"))
    with pytest.raises(MigrationError, match="native router"):
        prepare_replay(**(origin | {"control": pin, "source_attempt": changed}), cfg=cfg)
    with pytest.raises(MigrationError, match="through update 3"):
        prepare_replay(**(origin | {"control": replace(control, trace_sha256=wrong)}), cfg=cfg)
    replay = prepare_replay(**origin, cfg=cfg)
    root = tmp_path / "native"
    saved = following = None
    for attempt, expected in enumerate(updates, 1):
        with ExitStack() as stack:
            trainer = _image_trainer(stack, root, configs, image_cpu, attempt=attempt, replay=replay)
            if attempt > 1:
                assert trainer.dataloader.state_dict() == saved and checkpoints.peek(trainer) == following
            actual, _, _ = _observed_step(trainer, docs[attempt - 1])
            assert actual == expected
            if attempt == 3:
                assert trainer.dataloader.prepare_step() is None
                break
            saved = trainer.dataloader.state_dict()
            assert trainer.transaction.save(attempt)
            if frozen:
                _, info = checkpoints.header(root / f"checkpoints/step-{attempt}")
                vision = {name for name in actual["parameters"] if name.startswith("vision_encoder.")}
                assert info["frozen"] == vision
                assert info["params"] == actual["adam"].keys() == actual["parameters"].keys() - vision
                assert info["schedule"]["frozen_vision"] == dict(
                    backbone="vision_encoder", connector="vision_encoder.projector"
                )
            following = checkpoints.peek(trainer)
            if attempt == 1:
                _image_manifest(root, trainer, configs)
                probe = _image_loader(stack, replay, configs.current.seq_len)
                start = probe.state_dict()
                proof = verify_migration(
                    **origin, grain_attempt=root, grain_checkpoint=root / "checkpoints/step-1", loader=probe,
                )
                assert proof.next_digest == following and probe.state_dict() == start
                # Subsequent workers use the normal recipe and restore from FULL.
                replay = None
        del trainer
        gc.collect()
    assert migration._sha(origin["source_attempt"] / "run.json") == control.run_sha256
    assert checkpoint_sha256(origin["source_checkpoint"]) == control.checkpoint_sha256


def test_v5_image_archive_rejects_a_real_padded_source_row(tmp_path):
    stream, width, _, _ = _source(tmp_path, 3, packed=True)
    with _loaders(stream, width) as (old, _):
        batch = next(old)
        assert batch.padding_mask.sum().item() == 3
        spans = tuple((s.occurrence.index, s.start, s.stop) for s in old.quota_plan.rows[0].spans)
        with pytest.raises(MigrationError, match="packed source spans|padded"):
            append_batch("", rows=(("chat", 0, spans),), batch=batch, masked=True)
