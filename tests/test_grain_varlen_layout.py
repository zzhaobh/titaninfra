"""CPU checks for Grain's model-facing positions, document boundaries and labels."""

import io
import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
from PIL import Image
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import FlexInnerAttention, VarlenInnerAttention

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_inkling_multimodal import Text
from tests.test_grain_loader_cumulative import config as config
from tests.test_grain_unified_mix import build
from tests.test_stream_loss_weighted import _ROOT, _VOCAB, _example
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_varlen import varlen_positions
from titaninfra.engine.grain import Processor, loaders, model_batch
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.models.qwen3 import model_registry


def _metadata(positions, mask, width, cap=None):
    return VarlenInnerAttention.Config().build_attention_metadata(
        positions, padding_mask=mask, max_num_documents=cap, max_context_length=width
    )


def _offsets(metadata, expected, longest):
    assert metadata.cu_seq_q.dtype == torch.int32
    assert metadata.cu_seq_q.tolist() == metadata.cu_seq_k.tolist() == expected
    assert metadata.max_q == metadata.max_k == longest


def _visibility(metadata):
    """Interpret the physical offsets as independent causal sequences on CPU."""
    return torch.block_diag(
        *[torch.ones(n, n, dtype=torch.bool).tril() for n in metadata.cu_seq_q.diff().tolist() if n]
    )


def test_row_suffixes_and_document_cap():
    raw = torch.tensor([0, 1, -1, -1, 0, 0, 1, -1, -1, -1, -1, -1])
    mask = raw.eq(-1)
    pos = varlen_positions(raw, mask, row_width=4)
    assert pos.tolist() == [0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 2, 3]
    assert torch.equal(raw.eq(-1), mask)
    bounds = [0, 2, 4, 5, 7, 8, 12]
    _offsets(_metadata(pos, mask, 4), bounds, 4)
    assert not _visibility(_metadata(pos, mask, 4))[~mask][:, mask].any()
    _offsets(_metadata(pos, mask, 4, cap=4), [*bounds, 12], 4)
    with pytest.raises(RuntimeError):
        _metadata(pos, mask, 4, cap=2)
    with pytest.raises(ValueError, match="whole"):
        varlen_positions(raw, mask, row_width=5)


@pytest.mark.parametrize("name", ["qwen2_5/7B-Instruct", "qwen3/0.6B"])
def test_dense_qwen_attention_consumes_identical_committed_rows(tmp_path, name, mtp_mesh):
    """Pack two answers into row zero, pad its suffix and issue a whole dummy row."""
    width = 128
    model = make_test_model_config(name=name, dp_shard=1, attn_mask_type="block_causal")
    assets = _ROOT.parent / model.family
    tokenizer = Processor(str(assets), True, model.family)()
    path = tmp_path / "chat.jsonl"
    chats = [
        [
            dict(role="system", content="Reply briefly."),
            dict(role="user", content=question),
            dict(role="assistant", content=answer),
        ]
        for question, answer in (("One?", "A"), ("Two?", "B or C"))
    ]
    path.write_text("".join(json.dumps(dict(messages=messages)) + "\n" for messages in chats))
    stream = StreamConfig(local=str(path), data_type="messages", pack_strategy="full_sample", choose=2)
    text = tmp_path / "valid.jsonl"
    passage = " x" * width
    text.write_text(json.dumps(dict(text=passage)) + "\n")
    train = recipe(
        seq_len=width,
        local_batch_size=2,
        global_batch_size=2,
        grain_budget_policy="cumulative",
        shuffle=False,
        val_streams=[StreamConfig(local=str(text))],
        eval_steps=1,
    )
    # Independent wire oracle. Qwen3 masks the injected empty thought,
    # then supervises its two trailing newlines and the actual completion.
    ids, targets, positions = [], [], []
    for messages in chats:
        wire = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        doc = tokenizer.encode(wire, add_special_tokens=False)
        reply = ("\n\n" if model.family == "qwen3" else "") + messages[-1]["content"] + "<|im_end|>\n"
        answer = tokenizer.encode(reply, add_special_tokens=False)
        assert doc[-len(answer) :] == answer
        ids.extend(doc)
        targets.extend([-100] * (len(doc) - len(answer)) + answer)
        positions.extend(range(len(doc)))
    n = len(ids) - 1
    split = positions.index(0, 1)
    assert 0 < split < n < width
    labels = targets[1:] + [-100] * (2 * width - n)
    context = SimpleNamespace(cp_enabled=False, spmd_dense_mesh=lambda: mtp_mesh)
    cursors = []
    for backend, inner in (("flex", FlexInnerAttention), ("varlen", VarlenInnerAttention)):
        request = model.model_copy(update={"attn_backend": backend})
        spec = build_model_spec(request, train)
        assert spec.layers and all(type(layer.attention.inner_attention) is inner.Config for layer in spec.layers)
        cfg, val = loaders([stream], train, request, spec, assets)
        assert cfg.varlen == val.dataloader.varlen == (backend == "varlen")
        with build(cfg, width, rows=2) as loader:
            unit = loader.prepare_step()
            assert (unit.gas, unit.global_trajectories, unit.global_input_tokens) == (1, 2, n)
            assert unit.global_loss_tokens == sum(label != -100 for label in labels)
            raw = next(iter(loader))
            view = model_batch(raw, loader)
            assert view.input.tolist() == ids[:-1] + [tokenizer.pad_token_id] * (2 * width - n)
            assert view.labels.tolist() == labels
            assert view.padding_mask.tolist() == [False] * n + [True] * (2 * width - n)
            assert raw.positions.tolist() == positions[:-1] + [-1] * (2 * width - n)
            assert view.positions[:n].tolist() == positions[:-1]
            assert view.positions[n:].tolist() == (
                list(range(width - n)) + list(range(width)) if cfg.varlen else [-1] * (2 * width - n)
            )
            with torch.device("meta"):
                decoder = spec.build()
            with torch.compiler.set_stance("force_eager"):
                x, y, kw, loss = decoder.preprocess_inputs(
                    view.to_input_dict("cpu"), parallelism_context=context, parallelism=ParallelismConfig()
                )
            assert x.equal(raw.input) and y.equal(raw.labels)
            assert loss["loss_weights"].equal(y.ne(-100).float())
            assert set(kw["attention_metadata"]) == {inner}
            meta = kw["attention_metadata"][inner]
            if cfg.varlen:
                _offsets(meta, [0, split, n, width, 2 * width], width)
                visible = _visibility(meta)[:n, :n]
            else:
                index = torch.arange(n)
                visible = meta.mask_mod(torch.tensor(0), torch.tensor(0), index[:, None], index)
            assert visible.equal(
                torch.block_diag(torch.ones(split, split), torch.ones(n - split, n - split)).bool().tril()
            )
            loader.commit(unit.step)
            cursors.append(loader.state_dict())
            assert loader.prepare_step() is None
        with build(val.dataloader, width, rows=2) as validation:
            batch = model_batch(next(iter(validation)), validation)
            tokens = tokenizer.encode(passage, add_special_tokens=False)
            assert len(tokens) == width and batch.input.tolist() == tokens * 2
            assert batch.labels.tolist() == (tokens[1:] + [tokenizer.eos_token_id]) * 2
            assert batch.positions.tolist() == list(range(width)) * 2
    assert cursors[0] == cursors[1]


@pytest.mark.parametrize("name", ["qwen2_5/7B-Instruct", "qwen3/0.6B"])
def test_dense_qwen_loader_rejects_one_mismatched_attention_layer(tmp_path, name):
    model = make_test_model_config(name=name, dp_shard=1, attn_mask_type="block_causal")
    train = recipe(steps=2, seq_len=64)
    path = tmp_path / "text.jsonl"
    path.write_text('{"text":"hello"}\n')
    stream = StreamConfig(local=str(path))
    assets = _ROOT.parent / model.family
    varlen = model.model_copy(update={"attn_backend": "varlen"})
    flex_spec, varlen_spec = (build_model_spec(m, train) for m in (model, varlen))
    with pytest.raises(ValueError, match="attn_backend.*populated"):
        loaders([stream], train, varlen, SimpleNamespace(layers=[]), assets)
    for request, expected, wrong in ((model, flex_spec, varlen_spec), (varlen, varlen_spec, flex_spec)):
        assert len(expected.layers) == len(wrong.layers) > 1
        mixed = replace(expected, layers=[*expected.layers[:-1], wrong.layers[-1]])
        with pytest.raises(ValueError, match=rf"attn_backend.*layers\.{len(mixed.layers) - 1}"):
            loaders([stream], train, request, mixed, assets)
        with pytest.raises(ValueError, match=r"attn_backend.*layers\.0"):
            loaders([stream], train, request, wrong, assets)


def test_qwen3_packed_messages_match_preload_at_decoder(tmp_path):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401

    from titaninfra.data.token_dataloader import TokenTextDataLoader

    # The first document retains its last token as input. Its successor's
    # first target is masked. Only the final document loses an input to shift.
    processor = Processor(str(_ROOT), True)
    tok = processor()
    first, left = _example(tmp_path, tok, name="first", answer="done", scale=1.0)
    _, right = _example(tmp_path, tok, name="second", answer="old", scale=1.0)
    path = tmp_path / "both.jsonl"
    path.write_bytes(b"".join(p.read_bytes() for p in (tmp_path / "first.jsonl", tmp_path / "second.jsonl")))
    stream = first.model_copy(update={"local": str(path), "pack_strategy": "full_sample", "proportion": 1.0})
    ids = left[0] + [left[1][-1]] + right[0]
    labels = left[1] + [-100] + right[1]
    split = len(left[0]) + 1
    n, width = len(ids), len(ids) + 4
    options = dict(streams=[stream], shuffle=False, label_vocab_size=_VOCAB)
    cfg = GrainLoader.Config(
        **options,
        steps=1,
        varlen=True,
        mode="infinite",
        budget_policy="cumulative",
        global_batch_size=1,
        processors=[processor],
        asset_files=[(str(_ROOT / "tokenizer.json"),)],
    )
    args = dict(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=Processor(str(_ROOT), False, add_bos_eos=False)(),
        num_tokens_per_microbatch=width,
        max_context_length=width,
    )
    with closing(cfg.build(**args, vision_processor=None)) as loader:
        u = loader.prepare_step()
        assert u.gas == 1 and u.global_input_tokens == n
        grain = next(iter(loader))
        decoder_batch = model_batch(grain, loader)
        loader.commit(u.step)
    control = TokenTextDataLoader.Config(**options, hf_tokenizer_path=str(_ROOT))
    with closing(TokenTextDataLoader(control, **args)) as dl:
        preload = next(dl)
    pos = decoder_batch.positions
    assert pos.tolist() == list(range(split)) + list(range(n - split)) + list(range(4))
    assert torch.equal(preload.positions, pos)
    assert torch.equal(grain.padding_mask, preload.padding_mask)
    assert grain.input[:n].tolist() == preload.input[:n].tolist() == ids
    assert grain.labels.tolist() == preload.labels.tolist() == labels + [-100] * 4
    assert u.global_loss_tokens == sum(y != -100 for y in labels)
    assert grain.routing_token_counts.tolist() == [n]
    assert grain.positions[n:].eq(-1).all()

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1, enable_sequence_parallel=False
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            ctx.build_mesh()
        spec = model_registry("0.6B", attn_backend="varlen")
        spec.max_context_length = width
        with torch.device("meta"):
            model = spec.build()
        with ctx.activate_spmd():
            for batch in (preload, decoder_batch):
                x, y, kw, loss = model.preprocess_inputs(
                    batch.to_input_dict("cpu"),
                    parallelism_context=ctx,
                    parallelism=ParallelismConfig(),
                    max_num_documents=None,
                )
                assert torch.equal(x, batch.input) and torch.equal(y, batch.labels)
                if "loss_weights" in loss:
                    assert torch.equal(loss["loss_weights"], y.ne(-100).float())
                assert set(kw["attention_metadata"]) == {VarlenInnerAttention}
                meta = kw["attention_metadata"][VarlenInnerAttention]
                _offsets(meta, [0, split, n, width], max(split, n - split, 4))
                visible = _visibility(meta)
                assert not visible[split:n, :split].any() and not visible[:n, n:].any()
                assert visible[split:n, split:n].equal(torch.ones(n - split, n - split, dtype=torch.bool).tril())
    finally:
        dist.destroy_process_group()


def _peers(rank, root, cfg, legacy):
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:

        def build(config):
            return closing(
                config.build(
                    dp_world_size=2,
                    dp_rank=rank,
                    tokenizer=None,
                    vision_processor=None,
                    max_context_length=64,
                    num_tokens_per_microbatch=64,
                )
            )

        def take(loader):
            u = loader.prepare_step()
            assert u.gas == 1
            b = next(iter(loader))
            mask = b.padding_mask
            n = int((~mask).sum())
            pos = varlen_positions(b.positions, mask, row_width=64)
            _offsets(_metadata(pos, mask, 64), [0, n, 64] if n else [0, 64], max(n, 64 - n))
            assert b.labels[mask].eq(-100).all()
            assert b.model_kwargs["loss_kwargs"]["loss_weights"][mask].eq(0).all()
            assert b.routing_token_counts.tolist() == [n]
            counts = torch.tensor([n, int(b.loss_token_counts)])
            dist.all_reduce(counts)
            assert counts.tolist() == [u.global_input_tokens, u.global_loss_tokens]
            loader.commit(u.step)
            return u, b.input, b.labels, pos, mask

        source = replace(cfg, saved_group_layout=()) if legacy else cfg
        with build(source) as dl:
            assert dl.main_steps == 2
            first, *_ = take(dl)
            state = dl.state_dict()
            planner = json.loads(state["data_plan"])["planner"]
            if legacy:
                assert "group_layout" not in planner and "finite_rows" not in planner
            else:
                assert planner["group_layout"] == [2, 1, 1] and planner["finite_rows"] == 3
            last, *control = take(dl)
            empty, full = (first, last) if legacy else (last, first)
            assert empty.global_trajectories == 1 and empty.dummy_slots == 64
            assert empty.rank_inputs[1] == empty.rank_losses[1] == 0
            assert full.global_trajectories == 2 and full.dummy_slots == 0
            assert min(full.rank_inputs) > 0 and min(full.rank_losses) > 0 and full.in_row_padding > 0
            final = dl.state_dict()
        with build(cfg) as dl:
            dl.load_state_dict(state)
            resumed, *actual = take(dl)
            assert resumed == last and dl.state_dict() == final
            assert all(torch.equal(a, b) for a, b in zip(actual, control, strict=True))
            assert dl.prepare_step() is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("legacy", [True, False], ids=["saved-rows", "complete-groups"])
def test_cumulative_resume_with_empty_rank(tmp_path, config, legacy):
    # Three equal rows over two updates. The old tie rounds down to 1+2.
    # The new planner reserves a full DP wave first and keeps the 2+1 tail.
    stream = config.streams[0].model_copy(update={"repeat": 3})
    cfg = replace(config, streams=[stream], steps=None, mode="strict", budget_policy="cumulative")
    torch.multiprocessing.spawn(_peers, args=(tmp_path, cfg, legacy), nprocs=2)


def test_compact_oracle_preserves_image_owners(tmp_path):
    # Layout only. Mini must keep its model-specific attention implementation.
    docs = []
    for color in ("red", "blue"):
        png = io.BytesIO()
        Image.new("RGB", (80, 40), color).save(png, format="PNG")
        docs.append(dict(text_segments=["ab", "cde"], images=[png.getvalue()], image_positions=[1]))
    path = tmp_path / "images.parquet"
    pq.write_table(pa.Table.from_pylist(docs), path)
    stream = StreamConfig(
        local=str(path),
        stream_id="vision",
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
        steps=1,
        shuffle=False,
        weighted=True,
        spatial_merge_size=1,
        global_batch_size=1,
    )
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=Text(),
            vision_processor=None,
            max_context_length=16,
            num_tokens_per_microbatch=32,
        )
    ) as dl:
        u = dl.prepare_step()
        batch = next(iter(dl))
        dl.commit(u.step)
    assert u.gas == 1 and u.global_input_tokens == 16 and u.global_loss_tokens == 8
    mask = batch.padding_mask
    pos = varlen_positions(batch.positions, mask, row_width=16)
    fixed = _metadata(pos, mask, 16)
    _offsets(fixed, [0, 8, 16, 24, 32], 8)
    index = (~mask).nonzero().flatten()
    assert index.tolist() == [*range(8), *range(16, 24)]
    compact = _metadata(pos[index], mask[index], 16)
    _offsets(compact, [0, 8, 16], 8)
    assert _visibility(fixed)[index][:, index].equal(_visibility(compact))
    labels = batch.labels[index]
    assert labels.tolist() == [98, -100, -100, -100, -100, 99, 100, 101] * 2
    assert torch.equal(torch.full_like(batch.labels, -100).index_copy_(0, index, labels), batch.labels)
    kw = batch.model_kwargs
    assert kw["grid_thw"].tolist() == [[1, 1, 2]] * 2
    pixels = kw["pixel_values"].view(2, 2, 40, 40, 3)
    assert pixels[0, :, :, :, 0].eq(1).all() and pixels[1, :, :, :, 2].eq(1).all()
    patches = batch.input[index].eq(200054).nonzero().flatten()
    assert patches.tolist() == [3, 4, 11, 12]
    assert index[patches].tolist() == [3, 4, 19, 20]
