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
    assert (train.lr, train.steps) == (lr, steps)
    assert train.tokenizer_path == "mini"
    assert (train.initial_load_path, train.initial_load_in_hf) == (
        (None, False) if mode == "scratch" else ("mini", True)
    )
    assert train.seq_len == 2048 and train.global_batch_size == 4
    assert model.param_dtype == "fp32" and train.optimizer_state_dtype == "bf16"
    assert streams[0].family == streams[0].tokenizer_name == "inkling2_loop"
    assert (streams[0].resolution_policy is not None) == (mode == "vision-sft")
    assert streams[0].add_bos_eos == (expected_stage == "pretrain")
    assert streams[0].pack_strategy.value == ("full_sample" if expected_stage == "sft" else "hard_truncate")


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
    assert train.tokenizer_path == "mini" and train.steps == 20 and train.warmup_steps == 5
    assert train.exclude_from_loading == []
    existing = tmp_path / "resumed" / "checkpoints" / "step-20"
    existing.mkdir(parents=True)
    (existing / ".metadata").touch()
    with pytest.raises(FileExistsError, match="output"):
        build_config("pretrain", resume_step=str(step), **kwargs)


def test_sft_conversion_cli(tmp_path, monkeypatch):
    import json
    import sys

    from streaming import LocalDataset

    from scripts.data.convert_sft_to_mds import main
    from tests.multimodal.test_inkling2_loop import image
    from tests.sft.test_inkling2_loop import FAMILY, QA, ROOT

    if not (ROOT / "tokenizer.json").exists():
        pytest.skip("set INKLING2_TOKENIZER or download tokenizer fixtures")
    source, output = tmp_path / "messages.jsonl", tmp_path / "mds"
    vision = [{"role": "user", "blocks": [image(41, 43)]}, QA[1]]
    source.write_text("".join(json.dumps({"messages": messages}) + "\n" for messages in (QA, vision)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_sft_to_mds.py",
            "--family",
            FAMILY,
            "--source",
            str(source),
            "--output",
            str(output),
            "--tokenizer",
            str(ROOT),
            "--n-shards",
            "1",
        ],
    )
    main()
    stats = json.loads((output / "stream_stats.json").read_bytes())
    assert stats["default_tokenizer"] == FAMILY and stats["num_samples"] == 2
    rows = list(LocalDataset(local=str(output)))
    assert len(rows) == 2 and rows[0]["token_count"] == 24
    assert stats["tokenizer_stats"][FAMILY]["total_tokens"] == sum(r["token_count"] for r in rows)


@pytest.mark.parametrize("workers", [0, 1])
def test_packed_mds_resume_preserves_next_batch(tmp_path, workers):
    import gc
    import pickle
    import shutil

    import torch
    from streaming import MDSWriter

    from tests.sft.test_inkling2_loop import ROOT, native
    from titaninfra import StreamConfig
    from titaninfra.data.streaming_dataset import StreamingTextDataLoader

    if not (ROOT / "tokenizer.json").exists():
        pytest.skip("set INKLING2_TOKENIZER or download tokenizer fixtures")
    source = tmp_path / "source"
    with MDSWriter(out=str(source), columns={"text": "str"}) as writer:
        for i in range(60):
            writer.write({"text": f"doc {i} " + (" varied" * (1 + (i * 13) % 70))})

    def loader(path, *, seed=42, length=24):
        shutil.copytree(source, path)
        stream = StreamConfig(
            local=str(path),
            stream_id="train",
            tokenizer_name="inkling2_loop",
            add_bos_eos=True,
            pack_strategy="hard_truncate",
        )
        return StreamingTextDataLoader.Config(
            streams=[stream], shuffle=True, shuffle_seed=seed, num_workers=workers
        ).build(dp_world_size=1, dp_rank=0, tokenizer=native(), max_context_length=length, num_tokens_per_microbatch=48)

    original = loader(tmp_path / "original")
    it = iter(original)
    for _ in range(5):
        next(it)
    state = original.state_dict()
    baseline = [next(it) for _ in range(5)]
    with pytest.raises(RuntimeError, match="fresh"):
        original.load_state_dict(state)
    del it, original
    gc.collect()
    for change in ({"seed": 55}, {"length": 16}):
        incompatible = loader(tmp_path / next(iter(change)), **change)
        with pytest.raises(ValueError, match="replay"):
            incompatible.load_state_dict(state)
    restored = loader(tmp_path / "restored")
    restored.state_dict()
    saved = pickle.loads(state["dp_rank_0"])
    changed_index = {**saved, "_packed_config": {**saved["_packed_config"], "streams": []}}
    with pytest.raises(ValueError, match="streams"):
        restored.load_state_dict({**state, "dp_rank_0": pickle.dumps(changed_index)})
    restored.load_state_dict(state)
    assert pickle.loads(restored.state_dict()["dp_rank_0"]) == saved
    it = iter(restored)
    for expected in baseline:
        actual = next(it)
        for field in ("input", "labels", "positions"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
