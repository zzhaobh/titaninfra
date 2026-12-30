"""Packed text through Grain, the Qwen3.5 hybrid trunk, its native MTP head and AdamW.

Use the single-rank TorchTitan fixture and its CPU Flex oracle. The registry's
GatedDeltaKernel, document packing, loss, clipping and cursor are all native.
"""

import json
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from torchtitan.components.optim import Optim
from torchtitan.models.common.attention.gdn import GDN
from transformers import PreTrainedTokenizerFast

from tests import test_mtp_training_stages as stages
from tests.conftest import make_test_model_config, make_test_train_config
from tests.mtp_flex import cpu_flex_reference as cpu_flex_reference
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.test_mtp_builtin_lr import _rates
from titaninfra.config import MTPConfig, ResolutionPolicy, StreamConfig
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config._pipeline import validate_pipeline_batch
from titaninfra.config.mtp import validate_mtp
from titaninfra.engine import grain
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.pretrain import (
    _bind_offline_mtp,
    _infer_stage,
    _wire_grain_loss,
    _with_prediction_layers,
    build_model_spec,
)
from titaninfra.engine.vision_optimizer import bind_trainable_clipping
from titaninfra.models.qwen3_5.model import GatedDeltaKernel, Qwen35Attention
from titaninfra.optimizers.resume import LRSchedulersContainer

# Each pair fills one row (eight positions for text, 24 for the messages below).
# The cursor must recover a *different* boundary and different targets on step two.
_DOCUMENTS = (("abcd", "efghi"), ("jklmn", "opqr"), ("stuv", "wxyza"))
_MARKERS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
_WORDS = ["[PAD]", "[UNK]", *"abcdefghijklmnopqrstuvwxyz", "user", "assistant", *_MARKERS]
_VOCAB = {word: i for i, word in enumerate(_WORDS)}
# The toy WordLevel tokenizer discards whitespace. This is the empty-thinking
# ChatML projection for one user turn and one assistant response.
_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{% if m.role == 'assistant' %}<think>\n\n</think>\n\n{% endif %}"
    "{{ m.content }}<|im_end|>\n{% endfor %}"
)


def _recipe(flavor, *, sft=False):
    model = make_test_model_config(name=f"qwen3_5/{flavor}", attn_mask_type="block_causal")
    train = make_test_train_config(
        seq_len=24 if sft else 8,
        steps=3,
        global_batch_size=1,
        shuffle=False,
        optimizer={"implementation": "for-loop", "weight_decay": 0.0, "lr": stages._LR},
        scheduler={"warmup_steps": 0, "min_lr_ratio": 0.2},
        freeze_params=["vision_encoder"],
        mtp=MTPConfig(mtp_scale=stages._SCALE),
    )
    return model, train


def _source(root, *, sft=False):
    backend = Tokenizer(models.WordLevel(_VOCAB, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if sft:
        backend.add_special_tokens(_MARKERS)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    if sft:
        tokenizer.chat_template = _TEMPLATE
    tokenizer.save_pretrained(root)
    path = root / "train.jsonl"
    rows = []
    for pair in _DOCUMENTS:
        for index, doc in enumerate(pair):
            if sft:
                rows.append(
                    {
                        "messages": [
                            {"role": "user", "content": doc[0]},
                            {"role": "assistant", "content": " ".join(doc[1:]), "weight": (0.5, 0.25)[index]},
                        ]
                    }
                )
            else:
                rows.append({"text": " ".join(doc)})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return StreamConfig(
        local=str(path),
        stream_id="chat" if sft else "text",
        family="qwen3_5",
        tokenizer_name="qwen3_5",
        add_bos_eos=False,
        **(
            {"data_type": "messages", "sft_mask_mode": "manual", "pack_strategy": "full_sample"}
            if sft
            else {"pack_strategy": "hard_truncate"}
        ),
    )


def _reader(cfg, size):
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
    )


def _engine(model, train, spec, cfg, mesh):
    optim = Optim.Config(
        optimizer=_build_optimizer_config(train, [], model, model_spec=spec, streams=cfg.streams),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=0.2),
        max_norm=train.max_grad_norm,
    )
    decoder = spec.build()
    decoder.init_states(buffer_device=torch.device("cpu"))
    engine = stages._engine(decoder, _infer_stage(cfg.streams), mesh, optim_config=optim)
    engine.config.training.num_tokens_per_microbatch_per_dp_rank = train.seq_len
    bind_trainable_clipping(engine.optim, engine.model_parts)
    trainer = SimpleNamespace(engine=engine)
    _wire_grain_loss(trainer, cfg.weighted, None)
    assert not _bind_offline_mtp(trainer, train, monitor=False)
    engine.checkpointer = SimpleNamespace(load_only=True)  # Synchronous DCP below, no async staging.
    assert all(not p.requires_grad for p in decoder.vision_encoder.parameters())
    assert isinstance(decoder.layers["0"].attention, GDN)
    assert isinstance(decoder.layers["0"].attention.inner_attention, GatedDeltaKernel)
    assert isinstance(decoder.mtp_layers[0].attention, Qwen35Attention)
    assert decoder.tok_embeddings.weight is not decoder.lm_head.weight
    _rates(decoder, engine.optim.optimizers)  # Check every physical owner against the trainable set.
    return engine


@torch.no_grad()
def _check_isolation(engine, batch, boundary):
    """Change only the first document. Observe the first recurrence and both prediction paths."""
    model = engine.model_parts[0]
    width = batch.input.numel()
    outputs = []
    handle = model.layers["0"].attention.register_forward_hook(lambda _, args, out: outputs.append(out))
    try:
        for perturb in (False, True):
            data = deepcopy(batch.as_input_dict())
            if perturb:
                data["input"][:boundary] += 1
            tokens, _, kwargs, _ = model.preprocess_inputs(
                data,
                parallelism_context=engine.parallelism_context,
                parallelism=engine.config.parallelism,
                global_routing_token_counts=torch.tensor([width, width - 2]),
            )
            offsets = kwargs["attention_metadata"][GatedDeltaKernel].varlen.cu_seq_q
            assert offsets.tolist() == [0, boundary, width]
            outputs.extend(model(tokens, **kwargs))
    finally:
        handle.remove()
    assert len(outputs) == 6
    for original, perturbed in zip(outputs[:3], outputs[3:], strict=True):
        assert not torch.equal(original[:boundary], perturbed[:boundary])
        torch.testing.assert_close(original[boundary:], perturbed[boundary:])


def _reference_document(doc, *, sft, weight):
    if not sft:
        return [_VOCAB[c] for c in doc], [1.0] * len(doc)
    # Neither the question nor the assistant role and the empty thinking
    # envelope earn loss. The reply's own stop token has its message weight.
    prefix = ["<|im_start|>", "user", doc[0], "<|im_end|>", "<|im_start|>", "assistant", "<think>", "</think>"]
    answer = [*doc[1:], "<|im_end|>"]
    return [_VOCAB[token] for token in prefix + answer], [0.0] * len(prefix) + [weight] * len(answer)


def _update(engine, reader):
    step = engine.num_completed_steps
    info = reader.prepare_step()
    sft = _infer_stage(reader.cfg.streams) == "sft"
    width = 24 if sft else 8
    count = 9 if sft else 8
    assert (info.step, info.gas, info.global_input_tokens, info.global_loss_tokens) == (step, 1, width, count)
    left, right = _DOCUMENTS[step]
    left, lw = _reference_document(left, sft=sft, weight=0.5)
    right, rw = _reference_document(right, sft=sft, weight=0.25)
    boundary = len(left)
    ids = left + right
    weights = torch.tensor((lw + rw)[1:])
    labels = torch.tensor(ids[1:]).masked_fill(weights.eq(0), -100)
    (batch,) = reader.batches
    assert batch.input.tolist() == ids[:-1]
    assert torch.equal(batch.labels, labels)
    assert batch.positions.tolist() == [*range(boundary), *range(len(right) - 1)]
    mask = batch.model_kwargs["loss_kwargs"]["mtp_target_mask"]
    assert mask.tolist() == [i != boundary - 1 for i in range(width)]
    if sft:
        assert info.global_trajectories == 2
        assert torch.equal(batch.model_kwargs["loss_kwargs"]["loss_weights"], weights)
    if step == 0:
        _check_isolation(engine, batch, boundary)

    # Main CE keeps the loader's original supervision. No two-token target
    # may use the next document, including the edge just before the reset.
    anchors = [i for i in (*range(boundary - 2), *range(boundary, width - 1)) if weights[i] and weights[i + 1]]
    assert len(anchors) == (7 if sft else 5)
    future_labels = torch.tensor([ids[i + 2] for i in anchors])
    decoder = engine.model_parts[0]
    probes = (decoder.layers["0"].attention.in_proj.weight, decoder.mtp_layers[0].eh_proj.weight)
    before = [p.detach().clone() for p in probes]
    predictions = []

    def observe(_model, _args, output):
        for tensor in output:
            tensor.retain_grad()
            predictions.append(tensor)

    handle = decoder.register_forward_hook(observe)
    try:
        trainer = SimpleNamespace(
            engine=engine, dataloader=reader, metrics_processor=SimpleNamespace(scalars_enabled=False)
        )
        grain.dense_step(trainer, iter(reader), info, engine.optim.lr_schedulers.get_metrics())
    finally:
        handle.remove()
    main, future = predictions
    expected_main = (F.cross_entropy(main.detach().float(), labels, reduction="none") * weights).sum() / count
    future_ce = F.cross_entropy(future.detach().float()[anchors], future_labels, reduction="none")
    expected_aux = (future_ce * weights[[i + 1 for i in anchors]]).mean()
    torch.testing.assert_close(engine.loss, expected_main + stages._SCALE * expected_aux)
    assert future.grad.ne(0).any(-1).nonzero().flatten().tolist() == anchors
    assert torch.equal(main.grad.ne(0).any(-1), weights.gt(0))
    for old, weight in zip(before, probes, strict=True):
        assert torch.isfinite(weight).all() and not torch.equal(old, weight)
    assert all(p.grad is None for p in decoder.vision_encoder.parameters())
    assert engine.num_completed_steps == step + 1
    assert engine.ntokens_seen == (step + 1) * width
    reader.commit(step)
    return info, engine.loss.detach().clone()


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_moe"])
@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_grain_hybrid_update_and_next_document_after_dcp(flavor, stage, tmp_path, mtp_mesh, cpu_flex_reference):
    model, train = _recipe(flavor, sft=stage == "sft")
    stream = _source(tmp_path, sft=stage == "sft")
    assert _infer_stage([stream]) == stage
    validate_pipeline_batch(model, train, world_size=1, stage=stage)
    validate_mtp(model, train, train.mtp, streams=[stream])
    assert validate_grain_decoder(model, train, world_size=1) == "builtin_mtp"
    # Keep the entire hybrid stack, expert geometry and vision tower. Only the
    # fixture vocabulary shrinks, before both the loader and optimizer bind.
    spec = build_model_spec(model, train)
    spec = replace(
        spec,
        vocab_size=128,
        tok_embeddings=replace(spec.tok_embeddings, num_embeddings=128),
        lm_head=replace(spec.lm_head, out_features=128),
    )
    cfg, val = grain.loaders([stream], train, model, spec, tmp_path)
    assert val is None and cfg.num_mtp_layers == 1
    assert cfg.weighted == (stage == "sft")
    with (
        torch.random.fork_rng(devices=[]),
        torch.compiler.set_stance("force_eager"),
        _reader(cfg, train.seq_len) as reader,
    ):
        torch.random.default_generator.manual_seed(47)
        engine = _engine(model, train, spec, cfg, mtp_mesh)
        vision = deepcopy(engine.model_parts[0].vision_encoder.state_dict())
        _update(engine, reader)
        live = dict(stages._state(engine), dataloader=reader)
        dcp.save(live, checkpoint_id=tmp_path / "commit", no_dist=True)
        with _reader(cfg, train.seq_len) as restored:
            resumed = _engine(model, train, spec, cfg, mtp_mesh)
            recovered = dict(stages._state(resumed), dataloader=restored)
            dcp.load(recovered, checkpoint_id=tmp_path / "commit", no_dist=True)
            stages._compare_update(live, recovered)
            _assert_equal_state(_update(resumed, restored), _update(engine, reader))
            stages._compare_update(live, recovered)
        _assert_equal_state(engine.model_parts[0].vision_encoder.state_dict(), vision)


def test_hybrid_grain_rejects_non_text_and_invalid_prediction_blocks(tmp_path):
    model, train = _recipe("debugmodel")
    stream = _source(tmp_path)
    media = stream.model_copy(update={"resolution_policy": ResolutionPolicy(), "pack_strategy": "full_sample"})
    with pytest.raises(ValueError, match="text.only|resolution_policy"):
        validate_mtp(model, train, train.mtp, streams=[media])
    spec = build_model_spec(model, train)
    grain._verify_builtin_mtp(model, train, spec)
    (head,) = spec.mtp_layers
    for bad in (
        replace(spec, mtp_layers=[head, head]),
        replace(spec, mtp_layers=[replace(head, attention=spec.layers[0].attention)]),
        replace(spec, layers=[*spec.layers[:-1], spec.layers[0]]),
    ):
        with pytest.raises(ValueError):
            grain._verify_builtin_mtp(model, train, bad)


def test_hybrid_grain_rejects_inconsistent_predictor_router():
    model, train = _recipe("debugmodel_moe")
    spec = build_model_spec(model, train)
    grain._verify_builtin_mtp(model, train, spec)
    dispatcher = spec.mtp_layers[0].feed_forward.routed_experts.token_dispatcher
    dispatcher.num_experts += 1
    with pytest.raises(ValueError, match="token_dispatcher|expert|dispatcher"):
        grain._verify_builtin_mtp(model, train, spec)


def test_hybrid_tied_registered_meta_sft(tmp_path):
    """Inspect the shipped tied flavor with its full architecture and native ownership."""
    model, train = _recipe("0.8B", sft=True)
    stream = _source(tmp_path, sft=True)
    validate_mtp(model, train, train.mtp, streams=[stream])
    spec = build_model_spec(model, train)
    assert spec.hf_tie_word_embeddings and spec.enable_weight_tying
    cfg, _ = grain.loaders([stream], train, model, spec, tmp_path)
    with torch.device("meta"):
        decoder = spec.build()
    assert decoder.lm_head.weight.is_meta and decoder.tok_embeddings.weight is decoder.lm_head.weight
    optimizer = _build_optimizer_config(train, [], model, model_spec=spec, streams=cfg.streams)
    owner = optimizer.build(model_parts=[decoder])
    assert _rates(decoder, owner)[decoder.lm_head.weight] == train.optimizer.lr
    assert all(not p.requires_grad for p in decoder.vision_encoder.parameters())


def test_hybrid_tied_debug_optimizer_single_update(tmp_path):
    """Test physical ownership on the small equivalent module, independently of flavor admission."""
    model, train = _recipe("debugmodel", sft=True)
    stream = _source(tmp_path, sft=True)
    base = build_model_spec(model, train.model_copy(update={"mtp": None}))
    base = replace(
        base,
        hf_tie_word_embeddings=True,
        vocab_size=128,
        tok_embeddings=replace(base.tok_embeddings, num_embeddings=128),
        lm_head=replace(base.lm_head, out_features=128),
    )
    spec = _with_prediction_layers(base, model, train.mtp)
    with torch.random.fork_rng(devices=[]):
        decoder = spec.build()
        decoder.init_states(buffer_device=torch.device("cpu"))
    config = _build_optimizer_config(train, [], model, model_spec=spec, streams=[stream])
    optimizer = config.build(model_parts=[decoder])
    shared = decoder.tok_embeddings.weight
    assert shared is decoder.lm_head.weight
    assert _rates(decoder, optimizer)[shared] == train.optimizer.lr
    before = shared.detach().clone()
    # Both public names contribute a gradient, but there must be just one
    # moment pair, one time increment, and one physical AdamW update.
    (shared[0].sum() + decoder.lm_head.weight[0].sum()).backward()
    torch.testing.assert_close(shared.grad[0], torch.full_like(shared[0], 2.0))
    optimizer.step()
    torch.testing.assert_close(shared[0], before[0] - train.optimizer.lr)
    torch.testing.assert_close(shared[1:], before[1:], atol=0, rtol=0)
    (leaf,) = optimizer.optimizers
    assert int(leaf.state[shared]["step"]) == 1
    saved = optimizer.state_dict()
    names = ("tok_embeddings.weight", "lm_head.weight")
    owners = [n for n in names if f"state.{n}.step" in saved]
    assert len(owners) == 1
    for slot in ("exp_avg", "exp_avg_sq"):
        assert [n for n in names if f"state.{n}.{slot}" in saved] == owners


def test_hybrid_undeclared_alias_does_not_freeze_any_weights(tmp_path):
    model, train = _recipe("debugmodel", sft=True)
    stream = _source(tmp_path, sft=True)
    spec = build_model_spec(model, train)
    with torch.device("meta"):
        decoder = spec.build()
    decoder.mtp_layers[0].mtp_norm.weight = decoder.norm.weight
    config = _build_optimizer_config(train, [], model, model_spec=spec, streams=[stream])
    with pytest.raises(ValueError, match="alias|ownership|shared"):
        config.build(model_parts=[decoder])
    assert all(p.requires_grad for p in decoder.vision_encoder.parameters())
