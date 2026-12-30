import pytest


@pytest.mark.parametrize(
    "mode,expected_stage,ep,lr,steps",
    [
        ("scratch", "pretrain", 4, 1e-4, 20),
        ("pretrain", "pretrain", 2, 1e-5, 20),
        ("sft", "sft", 4, 5e-6, 15),
        ("vision-sft", "sft", 4, 5e-6, 15),
    ],
)
def test_mini_recipe(mode, expected_stage, ep, lr, steps, tmp_path):
    from examples.inkling2_loop import build_config
    from titaninfra.config.data import validate_scheduling_combination
    from titaninfra.engine.pretrain import _infer_stage

    model, train, streams = build_config(mode, hf_path="mini", data="dataset", output=str(tmp_path))
    validate_scheduling_combination(streams, train)
    assert _infer_stage(streams) == expected_stage
    assert model.name == "inkling2_loop/Mini"
    assert (model.ep, model.dp_shard, model.ep_backend) == (ep, 4, "standard")
    assert model.freeze_expert_bias == (mode != "scratch")
    assert train.data_loading == "streaming" and train.uses_grain and not train.receives_rollouts
    assert (train.optimizer.lr, train.steps) == (lr, steps)
    assert train.tokenizer_path == "mini"
    assert (train.initial_load_path, train.initial_load_in_hf) == (
        (None, False) if mode == "scratch" else ("mini", True)
    )
    assert train.seq_len == 32_768 and train.global_batch_size == -1
    assert model.param_dtype == "fp32" and train.optimizer.state_dtype == "bf16"
    assert streams[0].family == streams[0].tokenizer_name == "inkling2_loop"
    assert (streams[0].resolution_policy is not None) == (mode == "vision-sft")
    assert streams[0].add_bos_eos == (expected_stage == "pretrain")
    assert streams[0].pack_strategy.value == ("full_sample" if expected_stage == "sft" else "hard_truncate")


@pytest.mark.parametrize(
    ("mode", "world", "overrides", "expected"),
    [
        ("pretrain", 1, {}, (1, 1, 1)),
        ("pretrain", 4, {}, (4, 1, 2)),
        ("sft", 4, {}, (4, 1, 4)),
        ("sft", 6, {}, (6, 1, 2)),
        ("sft", 8, {}, (8, 1, 8)),
        ("vision-sft", 8, {"seq_len": 32768}, (8, 1, 8)),
        ("vision-sft", 8, {"seq_len": 512}, (8, 1, 8)),
        ("sft", 8, {"seq_len": 16384}, (8, 1, 8)),
        ("sft", 8, {"dp_shard": 4}, (4, 2, 4)),
        ("pretrain", 8, {}, (8, 1, 8)),
        ("pretrain", 8, {"dp_shard": 4}, (4, 2, 4)),
        ("scratch", 8, {}, (8, 1, 8)),
        ("scratch", 8, {"dp_shard": 4}, (4, 2, 4)),
        ("sft", 8, {"dp_shard": -1, "ep": 8}, (-1, 1, 8)),
        ("sft", 8, {"dp_shard": 2}, (2, 4, 2)),
    ],
)
def test_recipe_resolves_torchrun_mesh(mode, world, overrides, expected, monkeypatch):
    from examples.inkling2_loop import build_config

    monkeypatch.setenv("WORLD_SIZE", str(world))
    model, train, _ = build_config(mode, hf_path="mini", data="data", output="run", **overrides)
    assert (model.dp_shard, model.dp_replicate, model.ep) == expected
    assert train.global_batch_size == -1


def test_recipe_preserves_explicit_batch_and_rejects_incompatible_mesh(monkeypatch):
    from examples.inkling2_loop import build_config

    monkeypatch.setenv("WORLD_SIZE", "8")
    opts = dict(hf_path="mini", data="data", output="run")
    _, train, _ = build_config("sft", global_batch_size=4, **opts)
    assert train.global_batch_size == 4
    with pytest.raises(ValueError, match="dp_shard"):
        build_config("sft", dp_shard=3, **opts)
    with pytest.raises(ValueError, match=r"model\.ep=4.*divide model\.dp_shard=2"):
        build_config("sft", dp_shard=2, ep=4, **opts)
    monkeypatch.setenv("WORLD_SIZE", "6")
    assert build_config("sft", dp_shard=-1, ep=2, **opts)[0].ep == 2
    with pytest.raises(ValueError, match=r"WORLD_SIZE=6 resolves model\.dp_shard=6.*model\.ep=4 must divide"):
        build_config("sft", dp_shard=-1, ep=4, **opts)


def test_auto_grain_target_scales_with_resolved_dp():
    from titaninfra.data.grain_plan import bind_target

    assert bind_target(64, -1, dp=1, local_batch_size=1) == 64
    assert bind_target(64, -1, dp=4, local_batch_size=1) == 256


def test_resume_from_exact_dcp_with_original_schedule(tmp_path):
    from examples.inkling2_loop import build_config

    step = tmp_path / "checkpoints" / "step-10"
    step.mkdir(parents=True)
    kwargs = dict(hf_path="mini", data="dataset", output=str(tmp_path / "resumed"))
    with pytest.raises(ValueError, match=".metadata"):
        build_config("pretrain", resume_step=str(step), **kwargs)
    (step / ".metadata").touch()
    _, train, _ = build_config("pretrain", resume_step=str(step), **kwargs)
    assert train.initial_load_path == str(step) and train.resume_from is None
    assert train.initial_load_in_hf is False and train.initial_load_model_only is False
    assert train.tokenizer_path == "mini" and train.steps == 20 and train.scheduler.warmup_steps == 5
    assert train.exclude_from_loading == []
    assert train.seq_len == 32_768
    _, old_train, _ = build_config("pretrain", resume_step=str(step), seq_len=2048, **kwargs)
    assert old_train.seq_len == 2048
    existing = tmp_path / "resumed" / "checkpoints" / "step-20"
    existing.mkdir(parents=True)
    (existing / ".metadata").touch()
    with pytest.raises(FileExistsError, match="output"):
        build_config("pretrain", resume_step=str(step), **kwargs)


def test_resume_uses_sealed_grain_width(tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.checkpointing import grain

    step = tmp_path / "step-10"
    step.mkdir()
    (step / ".metadata").touch()
    (step / "READY").touch()
    calls = []

    def verify(path):
        calls.append(("verify", path))

    def header(path):
        calls.append(("header", path))
        return {"main": {"size": 2048}}, {}

    monkeypatch.setattr(grain, "verify", verify)
    monkeypatch.setattr(grain, "header", header)
    _, train, _ = build_config("pretrain", hf_path="mini", data="dataset", output="out", resume_step=str(step))
    assert train.seq_len == 2048
    assert calls == [("verify", step), ("header", step)]


@pytest.mark.parametrize(
    ("source", "world", "options", "expected"),
    [
        ({"dp_shard": 8, "dp_replicate": 1, "ep": 2}, 8, {}, (8, 1, 2)),
        ({"dp_shard": 8, "dp_replicate": 1, "ep": 2}, 8, {"dp_shard": -1}, (-1, 1, 2)),
        ({"dp_shard": 8, "dp_replicate": 1, "ep": 8}, 8, {"ep": 4}, (8, 1, 4)),
        ({"dp_shard": 8, "dp_replicate": 1, "ep": 8}, 8, {}, (8, 1, 8)),
        ({"dp_shard": 4, "dp_replicate": 2, "ep": 4}, 8, {}, (4, 2, 4)),
        ({"dp_shard": 8, "dp_replicate": 1, "ep": 2}, 8, {"dp_shard": 4, "ep": 4}, (4, 2, 4)),
        ({"dp_shard": 8, "dp_replicate": 1, "ep": 2}, 4, {}, (4, 1, 4)),
        ({"dp_shard": 4, "dp_replicate": 1, "ep": 2}, 8, {}, (8, 1, 8)),
        ({"dp_shard": 4, "dp_replicate": 1, "ep": 2}, 8, {"ep": 2}, (8, 1, 2)),
        (None, 8, {}, (4, 2, 4)),
    ],
)
def test_grain_resume_inherits_only_same_size_placement(source, world, options, expected, tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.checkpointing import grain

    monkeypatch.setenv("WORLD_SIZE", str(world))
    step = tmp_path / "step-1"
    step.mkdir()
    (step / ".metadata").touch()
    (step / "READY").touch()
    info = {"dp": 8}
    if source is not None:
        info.update(dp=source["dp_shard"] * source["dp_replicate"], source_mesh=source)
    monkeypatch.setattr(grain, "verify", lambda path: None)
    monkeypatch.setattr(grain, "header", lambda path: ({"size": 32768}, info))
    args = dict(hf_path="mini", data="dataset", output=str(tmp_path / "next"), resume_step=str(step))
    model, train, _ = build_config("sft", **args, **options)
    assert (model.dp_shard, model.dp_replicate, model.ep) == expected
    assert train.seq_len == 32768
    with pytest.raises(ValueError, match="saved Grain width"):
        build_config("sft", **args, seq_len=2048)


def test_explicit_shard_override_recomputes_ep_instead_of_inheriting_incompatible_source_ep(tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.checkpointing import grain

    monkeypatch.setenv("WORLD_SIZE", "8")
    step = tmp_path / "step-1"
    step.mkdir()
    (step / ".metadata").touch()
    (step / "READY").touch()
    monkeypatch.setattr(grain, "verify", lambda path: None)
    monkeypatch.setattr(
        grain,
        "header",
        lambda path: ({"size": 32768}, {"dp": 8, "source_mesh": {"dp_shard": 8, "dp_replicate": 1, "ep": 8}}),
    )
    model, _, _ = build_config(
        "sft",
        hf_path="mini",
        data="dataset",
        output=str(tmp_path / "next"),
        resume_step=str(step),
        dp_shard=4,
    )
    assert (model.dp_shard, model.dp_replicate, model.ep) == (4, 2, 4)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("sft", (4, 2, 4)), ("pretrain", (4, 2, 2))],
)
def test_metadata_free_eight_rank_resume_keeps_the_mode_specific_legacy_mesh(mode, expected, tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.checkpointing import grain

    monkeypatch.setenv("WORLD_SIZE", "8")
    step = tmp_path / "step-1"
    step.mkdir()
    (step / ".metadata").touch()
    (step / "READY").touch()
    monkeypatch.setattr(grain, "verify", lambda path: None)
    monkeypatch.setattr(grain, "header", lambda path: ({"size": 32768}, {"dp": 8}))
    model, _, _ = build_config(
        mode,
        hf_path="mini",
        data="dataset",
        output=str(tmp_path / "next"),
        resume_step=str(step),
    )
    assert (model.dp_shard, model.dp_replicate, model.ep) == expected


@pytest.mark.parametrize("fmt", ["jsonl", "parquet", "lance"])
def test_sft_conversion_cli(tmp_path, fmt):
    import json
    import subprocess
    import sys

    from tests.multimodal.test_inkling2_loop import image
    from tests.sft.test_inkling2_loop import FAMILY, QA, ROOT
    from titaninfra.config import ResolutionPolicy, StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_records import read
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.engine.grain import Processor

    source, output = tmp_path / "messages.jsonl", tmp_path / f"sft.{fmt}"
    vision = [{"role": "user", "blocks": [image(41, 43)]}, QA[1]]
    rows = [{"messages": messages} for messages in (QA, vision)]
    rows.append(
        dict(
            messages=QA,
            tools=[{"name": "calc", "input_schema": {"type": "object"}}],
            loss_config={"type_overrides": {"thinking": 0.5}},
            weight=0.5,
        )
    )
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cmd = [sys.executable, "-m", "titaninfra.data.grain_cli", "convert", str(source), str(output), "--stream-id", "sft"]
    report = json.loads(subprocess.check_output(cmd, text=True, timeout=30))
    assert report["count"] == report["read_back"] == 3
    records = list(read(output))
    assert [r.payload for r in records] == rows
    stream = StreamConfig(
        local=str(output),
        stream_id="sft",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        pack_strategy="full_sample",
        add_bos_eos=False,
        resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
    )
    tok = Processor(str(ROOT), True, FAMILY)()

    def lengths(items):
        docs = process_window(items, stream, tok, seq_len=2048, epoch=0, start_ordinal=0)
        assert all(doc.reason is None for doc in docs)
        text, visual = [doc.document for doc in docs]
        assert len(text) == 24 and len(visual.images[1]) == 1
        return len(text) + len(visual.tokens)

    assert lengths([RawRow(r.source_id, r.ordinal, r.payload) for r in records[:2]]) == lengths(
        [RawRow("raw", i, row) for i, row in enumerate(rows[:2])]
    )


@pytest.mark.parametrize("mode", ["scratch", "pretrain", "sft"])
def test_grain_preview(mode):
    from types import SimpleNamespace

    from examples.inkling2_loop import build_config
    from titaninfra.engine.grain import loaders

    model, train, streams = build_config(mode, hf_path="mini", data="x", output="unused", check_data=True)
    assert train.data_loading == "streaming" and train.chunked_loss and train.loss_num_chunks == 8
    assert train.steps == (15 if mode == "sft" else 20)
    assert model.ep == (2 if mode == "pretrain" else 4)
    with pytest.raises(ValueError, match="requires a validated Inkling-2-Mini model spec"):
        loaders(streams, train, model, SimpleNamespace(layers=[]), "mini")


def test_grain_preview_rejections():
    from examples.inkling2_loop import build_config

    opts = dict(hf_path="mini", data="x", output="unused", check_data=True)
    with pytest.raises(ValueError, match="resume-step"):
        build_config("sft", resume_step="x", **opts)
    with pytest.raises(ValueError, match="resume-step"):
        build_config("vision-sft", resume_step="x", **opts)
    with pytest.raises(ValueError, match="divisible"):
        build_config("scratch", seq_len=2049, **opts)


def test_vision_grain_preview():
    from types import SimpleNamespace

    from examples.inkling2_loop import build_config
    from titaninfra.engine.grain import loaders

    model, train, streams = build_config(
        "vision-sft", hf_path="mini", data="x", output="unused", check_data=True, seq_len=2048
    )
    assert (model.ep, train.steps, train.global_batch_size, train.seq_len) == (4, 15, -1, 2048)
    assert train.data_loading == "streaming" and train.chunked_loss and train.loss_num_chunks == 8
    assert streams[0].data_type == "messages" and streams[0].resolution_policy.min_pixels == 1
    with pytest.raises(ValueError, match="requires a validated Inkling-2-Mini model spec"):
        loaders(streams, train, model, SimpleNamespace(layers=[]), "mini")


def test_preview_image_shift():
    from types import SimpleNamespace

    import torch

    from examples.inkling2_loop import image_counts

    batch = SimpleNamespace(
        input=torch.tensor([5, 6, 200054, 200054, 7, 8]),
        labels=torch.tensor([-100, -100, -100, -100, 8, 9]),
        model_kwargs=dict(
            grid_thw=torch.tensor([[1, 1, 2]]),
            pixel_values=torch.zeros(2, 40, 40, 3),
            loss_kwargs=dict(loss_weights=torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])),
        ),
    )
    assert image_counts(batch, 6, 7) == (1, 2)
    batch.labels[0] = 6
    with pytest.raises(ValueError, match="supervised"):
        image_counts(batch, 6, 7)
    batch.input = torch.tensor([5, 8])
    batch.model_kwargs = {}
    assert image_counts(batch, 6, 7) == (0, 0)


@pytest.mark.parametrize("identity", [None, "custom"])
def test_preview_bundle_identity(tmp_path, identity):
    from examples.inkling2_loop import build_config
    from titaninfra.data.grain_records import convert
    from titaninfra.data.grain_workers import _open_stream

    src = tmp_path / "source.jsonl"
    src.write_text('{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}\n')
    dst = tmp_path / "records.parquet"
    convert(src, dst, stream_id=identity)
    opts = dict(hf_path="mini", output="unused", check_data=True)
    _, _, (plain,) = build_config("vision-sft", data=str(src), **opts)
    assert plain.stream_id is None
    _, _, (stream,) = build_config("vision-sft", data=str(dst), **opts)
    assert _open_stream(stream).records.stream_id == stream.resolve_stream_id() == (identity or "default")
    for conflict in ({"stream_id": "wrong"}, {"split": "wrong"}):
        with pytest.raises(ValueError, match="conflicts with bundle"):
            _open_stream(stream.model_copy(update=conflict))


@pytest.mark.parametrize("mode,trim", [("scratch", False), ("vision-sft", False), ("vision-sft", True)])
def test_mini_native_data(tmp_path, mode, trim):
    import io
    import json
    import os
    from contextlib import closing
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from examples.inkling2_loop import build_config, preview_config
    from titaninfra.engine.grain import bind_schedule

    root = os.getenv("INKLING2_TOKENIZER", str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"))
    visual = mode == "vision-sft"
    if visual:
        buf = io.BytesIO()
        Image.new("RGB", (80, 40), "red").save(buf, format="PNG")
        image = dict(type="image", source=dict(type="bytes", data=buf.getvalue()))
        row = dict(
            messages=[
                dict(role="user", blocks=[image, dict(type="text", text="ask")]),
                dict(role="assistant", content="a" + " b" * (295 if trim else 39)),
            ]
        )
        src = tmp_path / "train.parquet"
        source = pa.struct([("type", pa.string()), ("data", pa.binary())])
        block = pa.struct([("type", pa.string()), ("text", pa.string()), ("source", source)])
        message = pa.struct([("role", pa.string()), ("content", pa.string()), ("blocks", pa.list_(block))])
        table = pa.table({"messages": pa.array([row["messages"]] * 60, type=pa.list_(message))})
        pq.write_table(table, src)
    else:
        row = dict(text="a" + " b" * 63)
        src = tmp_path / "train.jsonl"
        src.write_text((json.dumps(row) + "\n") * 80)
    model, train, streams = build_config(
        mode,
        hf_path=root,
        data=str(src),
        output="unused",
        seq_len=512 if trim else 64,
        global_batch_size=1 if trim else 4,
        check_data=True,
        grain_budget_policy="cumulative" if trim else "exact",
        grain_trim_alignment=128 if trim else None,
    )
    candidate = preview_config(model, train, streams)
    cfg = candidate.dataloader
    tok = candidate.tokenizer.build(tokenizer_path=candidate.hf_assets_path)
    assert cfg.pad_id == 199999
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=tok,
            vision_processor=None,
            max_context_length=candidate.model.max_context_length,
            num_tokens_per_microbatch=candidate.training.num_tokens_per_microbatch_per_dp_rank,
        )
    ) as dl:
        bind_schedule(candidate, train, dl)
        assert candidate.training.steps == train.steps and dl.target == (512 if trim else 256)
        assert candidate.optim.lr_scheduler.warmup_steps == train.scheduler.warmup_steps
        step = dl.prepare_step()
        it = iter(dl)
        if trim:
            from titaninfra.data.grain_trim import trim_microbatch_groups

            assert (step.global_input_tokens, step.global_loss_tokens, step.gas) == (640, 600, 2)
            full = [[next(it)] for _ in range(step.gas)]
            shortened, stats = trim_microbatch_groups(full, loader=dl, update=step, alignment=128)
            assert stats["widths"] == [384, 384]
            for (original,), (batch,) in zip(full, shortened, strict=True):
                assert original.input.numel() == 512
                assert batch.input.numel() == 384 and batch.input.eq(200054).sum() == 2
                assert batch.labels[319].item() == 200006
                assert batch.labels.ne(-100).sum() == 300
                for name in ("input", "labels", "positions", "padding_mask"):
                    assert getattr(batch, name).equal(getattr(original, name)[:384])
                for name in ("pixel_values", "grid_thw"):
                    assert batch.model_kwargs[name] is original.model_kwargs[name]
                weights = original.model_kwargs["loss_kwargs"]["loss_weights"]
                assert batch.model_kwargs["loss_kwargs"]["loss_weights"].equal(weights[:384])
            dl.commit(0)
            return
        assert step.global_input_tokens == 256 and step.gas == 4
        for _ in range(step.gas):
            batch = next(it)
            if visual:
                assert cfg.spatial_merge_size == 1
                assert batch.model_kwargs["grid_thw"].tolist() == [[1, 1, 2]]
                assert batch.input.eq(200054).sum() == 2
                assert not batch.labels.eq(200054).any()
                assert batch.labels[-1].item() == 200006
                assert batch.labels.ne(-100).sum() == 44
            else:
                ids = tok.encode(row["text"], add_bos=True, add_eos=True)
                assert len(ids) == 65 and ids[-1] == 200006
                assert batch.input.tolist() == ids[:-1] and batch.labels.tolist() == ids[1:]
        dl.commit(0)


def test_mini_long_document_resume(tmp_path):
    import json
    import os
    from contextlib import closing
    from pathlib import Path

    from examples.inkling2_loop import build_config
    from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer
    from titaninfra.engine.grain import data_loaders

    root = os.getenv("INKLING2_TOKENIZER", str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"))
    tokenizer = Inkling2Tokenizer.Config().build(tokenizer_path=root)
    text = " cat" * 65 + " dog" * 65 + " blue" * 64
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert ids == tokenizer.encode(text, add_bos=False, add_eos=False) + [200006]
    assert len(ids) == 195 and ids.count(200006) == 1
    src = tmp_path / "long.jsonl"
    src.write_text(json.dumps({"text": text}) + "\n")
    model, train, streams = build_config(
        "scratch", hf_path=root, data=str(src), output="unused", seq_len=64, check_data=True
    )
    train = train.model_copy(
        update=dict(
            global_batch_size=1,
            steps=3,
            shuffle=False,
            scheduler={
                "warmup_steps": 1,
            },
        )
    )
    from titaninfra.models.inkling2_loop.flavors import model_registry

    cfg, _ = data_loaders(streams, train, model, root, model_registry(model.parse_name()[1]))

    def loader():
        return closing(
            cfg.build(
                dp_world_size=1,
                dp_rank=0,
                tokenizer=tokenizer,
                vision_processor=None,
                max_context_length=64,
                num_tokens_per_microbatch=64,
            )
        )

    def read(dl, it, step):
        update = dl.prepare_step()
        assert update.step == step and update.gas == 1
        assert update.global_input_tokens == update.global_loss_tokens == 64
        (ref,) = dl.planner.refs
        (span,) = ref.spans
        start = step * 65
        assert (span.start, span.stop) == (start, start + 65)
        assert (span.occurrence.epoch, span.occurrence.ordinal, span.occurrence.index) == (0, 0, 0)
        batch = next(it)
        row = batch.input.tolist(), batch.labels.tolist(), batch.positions.tolist()
        assert row == (ids[start : start + 64], ids[start + 1 : start + 65], list(range(64)))
        dl.commit(step)
        return row, span, dl.state_dict()["data_plan"]

    with loader() as dl:
        it = iter(dl)
        read(dl, it, 0)
        checkpoint = dl.state_dict()
        remaining = [read(dl, it, step) for step in (1, 2)]
        assert dl.prepare_step() is None
    with loader() as resumed:
        resumed.load_state_dict(checkpoint)
        it = iter(resumed)
        assert [read(resumed, it, step) for step in (1, 2)] == remaining
        assert resumed.prepare_step() is None


def test_mini_vocab_contract(tmp_path):
    import os
    from dataclasses import replace
    from pathlib import Path

    from examples.inkling2_loop import build_config
    from titaninfra.engine.grain import data_loaders
    from titaninfra.models.inkling2_loop.flavors import model_registry

    root = os.getenv("INKLING2_TOKENIZER", str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"))
    src = tmp_path / "text.jsonl"
    src.write_text('{"text":"hello"}\n')
    model, train, streams = build_config("scratch", hf_path=root, data=str(src), output="unused", check_data=True)
    spec = model_registry(model.parse_name()[1])
    assert spec.vocab_size == spec.tok_embeddings.num_embeddings == 201024
    assert spec.lm_head.out_features == 200058
    for bad, error in [
        (replace(spec, lm_head=replace(spec.lm_head, out_features=200006)), "output"),
        (replace(spec, tok_embeddings=replace(spec.tok_embeddings, num_embeddings=200054)), "embedding"),
        (replace(spec, image_token_id=200055), "image"),
    ]:
        with pytest.raises(ValueError, match=error):
            data_loaders(streams, train, model, root, bad)


@pytest.mark.parametrize("mode", ["scratch", "pretrain", "sft", "vision-sft"])
def test_preview_training_spec(mode, monkeypatch):
    import torch.distributed as dist
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher as Inkling2TokenDispatcher

    from examples.inkling2_loop import build_config, check_streams
    from titaninfra.engine import grain
    from titaninfra.models.inkling2_loop.flavors import model_registry

    model, train, streams = build_config(
        mode, hf_path="unused", data="x", output="unused", check_data=True, seq_len=2048
    )
    parallel = model.to_torchtitan_parallelism_config()
    assert parallel.expert_parallel_degree == (2 if mode == "pretrain" else 4)
    native = model_registry("Mini", parallelism=parallel)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)

    class Captured(Exception):
        pass

    def capture(group, recipe, config, path, spec):
        assert spec.max_context_length == recipe.seq_len == 2048
        assert len(spec.layers) == len(native.layers)
        for layer, expected in zip(spec.layers, native.layers, strict=True):
            assert type(layer.attention.inner_attention) is type(expected.attention.inner_attention)
            moe = layer.feed_forward
            assert moe.freeze_expert_bias == (mode != "scratch")
            assert moe.load_balance_coeff == 0.001
            assert isinstance(moe.routed_experts.token_dispatcher, Inkling2TokenDispatcher.Config)
            assert moe.routed_experts.w13.sharding_config == expected.feed_forward.routed_experts.w13.sharding_config
        raise Captured

    monkeypatch.setattr(grain, "data_loaders", capture)
    with pytest.raises(Captured):
        check_streams(model, train, streams)
    with pytest.raises(ValueError, match="seq_len"):
        check_streams(model, train.model_copy(update={"seq_len": native.max_context_length + 8}), streams)


@pytest.mark.parametrize("mode", ["scratch", "pretrain", "sft", "vision-sft"])
def test_preview_trainer_config(tmp_path, mode):
    import os
    from pathlib import Path

    from torchtitan.trainer import Trainer

    from examples.inkling2_loop import build_config, preview_config

    root = os.getenv("INKLING2_TOKENIZER", str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"))
    path = tmp_path / "source.jsonl"
    path.write_text('{"text":"hello","messages":[{"role":"assistant","content":"hi"}]}\n')
    out = tmp_path / "output"
    model, train, streams = build_config(
        mode, hf_path=root, data=str(path), output=str(out), check_data=True, seq_len=2048
    )
    cfg = preview_config(model, train, streams)
    assert isinstance(cfg, Trainer.Config)
    assert cfg.dataloader.steps == cfg.training.steps == train.steps
    assert cfg.dataloader.global_batch_size == -1
    assert cfg.training.num_tokens_per_microbatch_per_dp_rank == cfg.model.max_context_length == 2048
    assert cfg.training.num_tokens_per_train_step == -1 and cfg.training.disable_accelerator_graphs
    assert cfg.parallelism == model.to_torchtitan_parallelism_config()
    assert cfg.precision.dtype == model.torchtitan_param_dtype()
    assert cfg.loss.num_chunks == 8
    assert cfg.checkpointer.async_mode == "disabled"
    assert cfg.checkpointer.initial_load_path == (None if mode == "scratch" else root)
    assert cfg.checkpointer.initial_load_in_hf == cfg.checkpointer.initial_load_model_only == (mode != "scratch")
    assert not out.exists()


@pytest.mark.parametrize("mode,check", [("scratch", True), ("pretrain", True), ("scratch", False), ("pretrain", False)])
def test_cumulative_requires_grain_sft(mode, check):
    from examples.inkling2_loop import build_config

    with pytest.raises(ValueError, match="cumulative requires Grain"):
        build_config(mode, hf_path="mini", data="x", output="out", check_data=check, grain_budget_policy="cumulative")


@pytest.mark.parametrize("mode", ["sft", "vision-sft"])
def test_cumulative_sft_applies_the_same_policy_to_training_and_preflight(mode):
    from examples.inkling2_loop import build_config

    for check in (False, True):
        _, train, _ = build_config(
            mode, hf_path="mini", data="x.jsonl", output="out", check_data=check, grain_budget_policy="cumulative"
        )
        assert (train.grain_budget_policy, train.grain_end_policy, train.steps) == ("cumulative", "infinite", 15)


def test_resume_inherits_the_sealed_grain_shape_and_budget(monkeypatch, tmp_path):
    from examples.inkling2_loop import build_config
    from titaninfra.checkpointing import grain

    step = tmp_path / "step-1"
    step.mkdir()
    (step / ".metadata").touch()
    (step / "READY").touch()
    monkeypatch.setattr(grain, "verify", lambda path: None)
    saved = ({"size": 2048, "budget_policy": "cumulative"}, {"schedule": {"grain_trim_alignment": 128}})
    monkeypatch.setattr(grain, "header", lambda path: saved)
    args = dict(hf_path="mini", data="dataset", output=str(tmp_path / "next"), resume_step=str(step))
    _, train, _ = build_config("sft", **args)
    assert (train.seq_len, train.grain_budget_policy, train.grain_trim_alignment) == (2048, "cumulative", 128)
    with pytest.raises(ValueError, match="grain_trim_alignment conflicts"):
        build_config("sft", grain_trim_alignment=256, **args)
    with pytest.raises(ValueError, match="grain_budget_policy conflicts"):
        build_config("sft", grain_budget_policy="exact", **args)


def test_mini_input_budget():
    from examples.inkling2_loop import check_budget

    check_budget("exact", 2048, 8192, 2, 16384)
    check_budget("cumulative", 2048, 8192, 2, 15360)
    check_budget("cumulative", 2048, 8192, 2, 17407)
    for policy, total in [("exact", 16383), ("cumulative", 15359), ("cumulative", 17408)]:
        with pytest.raises(ValueError, match="input budget"):
            check_budget(policy, 2048, 8192, 2, total)

    # Two groups of two eight-token rows at width 10. The next group would tie at 48.
    layout = (2, 1, 1)
    check_budget("cumulative", 10, 20, 2, 32, group_layout=layout)
    check_budget("cumulative", 10, 20, 2, 30, group_layout=layout)
    for policy, total, group in [("cumulative", 32, ()), ("cumulative", 50, layout), ("exact", 32, layout)]:
        with pytest.raises(ValueError, match="input budget"):
            check_budget(policy, 10, 20, 2, total, group_layout=group)
