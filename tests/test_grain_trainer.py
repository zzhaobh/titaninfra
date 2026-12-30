import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.config import StreamConfig
from titaninfra.config.data import validate_scheduling_combination


@pytest.mark.parametrize(
    "opts",
    [
        dict(global_batch_size=0),
        dict(global_batch_size=-2),
        dict(predownload=10),
        dict(shuffle_algo="py1e"),
        dict(shuffle_block_size=5),
        dict(chunked_loss=True, loss_num_chunks=3),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError, match=next(iter(opts))):
        recipe(**opts)


def test_finite():
    cfg = recipe()
    validate_scheduling_combination([StreamConfig(local="x", tokenizer_name="qwen3", repeat=4)], cfg)
    with pytest.raises(ValueError, match="epoch_size_margin"):
        StreamConfig(local="x", tokenizer_name="qwen3", repeat=4, epoch_size_margin=0.1)
    assert cfg.data_loading == "streaming"


def test_horizon():
    from types import SimpleNamespace as NS

    from titaninfra.engine.grain import bind_schedule

    cfg = NS(training=NS(), optim=NS(lr_scheduler=NS()))
    loader = NS(main_steps=4, cfg=NS(calibration=2))
    with pytest.raises(ValidationError, match="warmup_steps.*warmup_ratio"):
        recipe(scheduler={"warmup_ratio": 0.5, "warmup_steps": 1})
    bind_schedule(cfg, recipe(scheduler={"warmup_ratio": 0.5}), loader)
    assert cfg.training.steps == 6 and cfg.optim.lr_scheduler.warmup_steps == 2
    with pytest.raises(ValueError, match="steps"):
        bind_schedule(cfg, recipe(steps=100), loader)


def test_eval_weights():
    import torch

    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine.grain import eval_loss

    class Model:
        def preprocess_inputs(self, batch, **kw):
            return torch.zeros(3, 2), torch.tensor([0, 1, -100]), {}, dict(loss_weights=batch)

        def __call__(self, x):
            return x

    w = torch.tensor([0.25, 1.0, 0.0])
    loss, weight = eval_loss(Model(), w, WeightedCELoss(None), None, None)
    assert loss == pytest.approx(1.25 * 0.69314718)
    assert weight == 1.25


def test_failed_update():
    from types import SimpleNamespace as NS

    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.grain import update

    loader = NS(
        group=Group(), prepare_step=lambda: NS(step=0, gas=3), index=0, commit=lambda x: pytest.fail("early commit")
    )
    trainer = NS(
        dataloader=loader, engine=NS(num_completed_steps=0, optim=NS(lr_schedulers=NS(get_metrics=lambda: {})))
    )

    def fail(trainer, it, u, lr):
        assert trainer.gradient_accumulation_steps == 3
        raise RuntimeError("optimizer")

    with pytest.raises(RuntimeError, match="optimizer"):
        update(trainer, fail, iter([]))

    with pytest.raises(RuntimeError, match="failed attempt"):
        update(trainer, fail, iter([]))


def test_supervised_max():
    from titaninfra.engine import grain

    assert grain.loss_stats([(0.5, 2), (3.0, 6), (0.0, 0)], 8) == (3.5, 4.0)


def test_close_detaches(monkeypatch):
    from torchtitan.components.checkpointer import CheckpointManager

    from titaninfra.checkpointing.manager import TitanInfraCheckpointManager

    events = []
    obj = object.__new__(TitanInfraCheckpointManager)
    obj.event_observer = events.append
    monkeypatch.setattr(CheckpointManager, "close", lambda self: None)
    obj.close()
    obj.close()
    assert [e.stage for e in events] == ["started", "returned"]
    assert obj.event_observer is None


@pytest.mark.parametrize("drift", ["missing", "source", "assets"])
def test_frozen_validation(tmp_path, drift):
    import shutil
    from types import SimpleNamespace as NS

    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra.data.grain_workers import streams
    from titaninfra.engine.grain import loaders

    assets = tmp_path / "assets"
    shutil.copytree("tests/fixtures/tokenizers/qwen3", assets)
    t = tmp_path / "t.parquet"
    v = tmp_path / "v.parquet"
    pq.write_table(pa.table({"text": ["abc"]}), t)
    train = StreamConfig(local=str(t), tokenizer_name="qwen3")
    val = StreamConfig(local=str(v), tokenizer_name="qwen3", data_type="messages", family="qwen3")

    def setup():
        return loaders(
            [train],
            recipe(val_streams=[val], eval_steps=1, steps=1),
            make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal"),
            NS(layers=[], vocab_size=152064),
            assets,
        )

    if drift == "missing":
        with pytest.raises((ValueError, OSError)):
            setup()
        return

    def write(text):
        pq.write_table(pa.table({"messages": [[{"role": "assistant", "content": text}]]}), v)

    write("hello")
    dl, validator = setup()
    assert not dl.processors[0].messages and validator.dataloader.processors[0].messages
    streams(validator.dataloader)
    if drift == "source":
        write("different")
    else:
        with (assets / "chat_template.jinja").open("a") as f:
            f.write(" ")
    with pytest.raises(ValueError, match="identity"):
        streams(validator.dataloader)


def test_committed_occurrences(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.test_grain_loader import build, config
    from titaninfra.engine.grain import state

    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"text": ["", "abcdef", "abc", "xyzz"]}), path)
    stream = StreamConfig(
        local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack", repeat=2.5
    )
    cfg = config(stream, steps=None, mode="drop_last", calibration=1, lookahead=16, global_batch_size=1)
    dl = build(cfg)
    try:
        start = dl.state_dict()
        dl.prepare_step()
        assert dl.state_dict() == start
        dl.load_state_dict(start)
        it = iter(dl)
        for i in range(dl.main_steps + 1):
            u = dl.prepare_step()
            for _ in range(u.gas):
                next(it)
            dl.commit(i)
            c = state(dl)["occurrences"]["x"]
            assert c["admitted"] == c["trained"] + c["pending"] + c["dropped"]
            assert c["excluded"] == 1 and c["calibration"] == 1
            if i == 0:
                assert c["pending"] == 7
        assert c["pending"] == 0 and c["dropped"] == 1
    finally:
        dl.close()


def test_split_resize(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.test_grain_loader import build, config
    from titaninfra.engine.grain import state

    path = tmp_path / "split.parquet"
    pq.write_table(pa.table({"text": ["", "abcdefghijkl", "abc"]}), path)
    stream = StreamConfig(local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False)
    cfg = config(stream, steps=2, lookahead=16, global_batch_size=1)
    dl = build(cfg)
    try:
        dl.prepare_step()
        next(iter(dl))
        dl.commit(0)
        x = state(dl)["occurrences"]["x"]
        assert (x["admitted"], x["excluded"], x["pending"], x["trained"]) == (1, 1, 1, 0)
        saved = dl.state_dict()
    finally:
        dl.close()
    dl = build(cfg, m=2)
    try:
        dl.load_state_dict(saved)
        assert dl.state_dict() == saved
        dl.prepare_step()
        next(iter(dl))
        dl.commit(1)
        assert state(dl)["occurrences"]["x"]["trained"] == 1
    finally:
        dl.close()


@pytest.mark.parametrize("prefix", [1, 2])
@pytest.mark.parametrize("tensor", [False, True])
def test_calibration_metrics(prefix, tensor):
    from types import SimpleNamespace as NS

    import torch
    from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer

    from titaninfra.engine._pretrain_helpers import apply_calibration_schedule

    x = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.AdamW([x], lr=0.01)
    group = opt.param_groups[0]
    ref = torch.tensor(0.01) if tensor else 0.01
    group.update(initial_lr=0.01, lr=ref)
    sched = LRSchedulersContainer.Config(warmup_steps=1, min_lr_factor=0.1, decay_type="cosine").build(
        optimizers=[opt], training_steps=3
    )
    trainer = NS(config=NS(training=NS(steps=3)), engine=NS(optim=NS(lr_schedulers=sched)))
    apply_calibration_schedule(trainer, NS(moe_bias_schedule=NS(calibration_steps=prefix)))
    for i, expected in enumerate([0.0] * prefix + [0.01, 0.01, 0.0055]):
        assert sched.schedulers[0].last_epoch == i
        assert sched.get_metrics()["lr/AdamW"] == pytest.approx(expected)
        assert float(sched.schedulers[0].get_last_lr()[0]) == pytest.approx(expected)
        assert float(group["lr"]) == pytest.approx(expected)
        if tensor:
            assert group["lr"] is ref
        before = x.item()
        x.grad = torch.ones_like(x)
        opt.step()
        sched.step()
        assert (x.item() != before) == (i >= prefix)


@pytest.mark.parametrize("installed", [None, "0.2.18"])
def test_grain_runtime_guard(monkeypatch, installed):
    from importlib import metadata

    from titaninfra.engine.pretrain import run_train

    version = metadata.version

    def lookup(name):
        if name != "grain":
            return version(name)
        if installed is None:
            raise metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(metadata, "version", lookup)
    with pytest.raises(RuntimeError, match=r"grain==0\.2\.19.*train"):
        run_train(make_test_model_config(name="qwen3/8B"), recipe(), [])


@pytest.mark.parametrize("installed", [None, "0.5.0"])
def test_stock_engine_rejected(monkeypatch, installed):
    from importlib import metadata

    from titaninfra.engine.pretrain import run_train

    def lookup(name):
        if name == "grain":
            return "0.2.19"
        if installed is None:
            raise metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(metadata, "version", lookup)
    with pytest.raises(RuntimeError, match="torchtitan==.*grain019"):
        run_train(make_test_model_config(name="qwen3/8B"), recipe(), [])


def test_python_floor(monkeypatch):
    import sys

    from titaninfra.engine.pretrain import run_train

    cfg = recipe()
    monkeypatch.setattr(sys, "version_info", (3, 11))
    with pytest.raises(RuntimeError, match=r"Python >=3\.12"):
        run_train(make_test_model_config(name="qwen3/8B"), cfg, [])


@pytest.mark.parametrize("name", ["grain", "torchtitan"])
def test_shadowed_package(monkeypatch, tmp_path, name):
    import importlib.util

    from titaninfra.engine.pretrain import run_train

    original = importlib.util.find_spec
    spec = importlib.util.spec_from_file_location(name, tmp_path / "__init__.py")
    monkeypatch.setattr(importlib.util, "find_spec", lambda mod: spec if mod == name else original(mod))
    with pytest.raises(RuntimeError, match=f"shadowed {name}"):
        run_train(make_test_model_config(name="qwen3/8B"), recipe(), [])


@pytest.mark.parametrize("sharded", [True, False])
def test_validation_cleanup_on_failure(sharded):
    from types import SimpleNamespace as NS

    import torch
    from torch.distributed.fsdp import FSDPModule

    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.grain import DenseValidator

    class Shard(FSDPModule, torch.nn.Module):
        def __new__(cls):
            return object.__new__(cls)

        def _get_fsdp_state(self):
            return state

        def reshard(self):
            assert not state._modules_to_run_forward
            self.weight = original

    model = torch.nn.Sequential(Shard() if sharded else torch.nn.Module())
    state = NS(_modules_to_run_forward={model[0]}, _post_forward=lambda module, args, output: output)
    original = model[0].weight = torch.nn.Parameter(torch.ones(1))
    model[0].eval()
    closed = []

    class Loader:
        group = Group()

        def __iter__(self):
            assert not model.training
            if sharded:
                model[0].weight = torch.nn.Parameter(original.clone())
            raise RuntimeError("validation failed")

        def close(self):
            closed.append(True)

    validator = NS(
        dl_config=NS(build=lambda **kw: Loader()),
        parallelism_context=NS(),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=8,
        num_tokens_per_microbatch=8,
        vision_processor=None,
        metrics_processor=NS(reset=lambda: None),
    )
    with pytest.raises(RuntimeError, match="validation failed"):
        DenseValidator.validate(validator, [model], 1)
    assert model[0].weight is original
    assert model.training and not model[0].training and closed == [True]


@pytest.mark.parametrize("fail", [False, True])
def test_validation_finishes_fsdp_group_after_last_chunk(mtp_mesh, monkeypatch, fail):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    import torch
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.distributed import fsdp

    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.grain import DenseValidator

    events = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.head = torch.nn.Linear(4, 2)

        def preprocess_inputs(self, batch, **kwargs):
            events.append("batch")
            return batch, batch % 2, {}, {}

        def forward(self, x):
            return self.norm(self.embed(x))

    model = Model()
    mesh = mtp_mesh["dp"]
    fully_shard([model.norm, model.head], mesh=mesh)
    fully_shard(model, mesh=mesh)
    state = model.head._get_fsdp_state()
    assert state is model.norm._get_fsdp_state()
    wrapper = ChunkedLossWrapper.Config(num_chunks=2).build()
    wrapper.set_lm_head(model.head)
    ce = wrapper.loss_fn
    cleanup = fsdp.post_validate_fsdp_for_accelerator_graph

    def objective(*args, **kwargs):
        loss = ce(*args, **kwargs)
        events.append("ce")
        if fail and events.count("ce") == 4:
            raise RuntimeError("last chunk failed")
        return loss

    def finish(parts):
        assert not torch.is_grad_enabled() and not model.training
        # The outer root forward has finished. The standalone head calls
        # start a new partial forward with no matching norm or backward.
        assert state._modules_to_run_forward == {model.norm}
        cleanup(parts)
        assert not state._modules_to_run_forward
        assert all(isinstance(p, DTensor) for p in model.parameters())
        events.append("finish")

    wrapper.loss_fn = objective
    monkeypatch.setattr(fsdp, "post_validate_fsdp_for_accelerator_graph", finish)

    class Loader:
        group = Group()
        info = NS(global_loss_tokens=4, global_input_tokens=4)

        def __iter__(self):
            for self.index in (1, 2):
                yield NS(to_input_dict=lambda device: torch.arange(4, device=device))

        def close(self):
            events.append("close")

    validator = NS(
        dl_config=NS(build=lambda **kw: Loader()),
        parallelism_context=NS(activate_spmd=nullcontext),
        parallelism=NS(),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=4,
        num_tokens_per_microbatch=4,
        vision_processor=None,
        metrics_processor=NS(scalars_enabled=False),
        config=NS(steps=2),
        loss_fn=wrapper,
    )
    with pytest.raises(RuntimeError, match="last chunk failed") if fail else nullcontext():
        DenseValidator.validate(validator, [model], 1)
    assert events == ["batch", "ce", "ce", "finish"] * 2 + ["close"]
    assert model.training and all(p.grad is None for p in model.parameters())


def test_tokenizer_padding(tmp_path):
    from types import SimpleNamespace as NS

    from titaninfra.engine.grain import loaders

    path = tmp_path / "x.jsonl"
    path.write_text('{"text":"one two three"}\n')
    stream = StreamConfig(local=str(path), tokenizer_name="qwen3", add_bos_eos=False)
    args = (
        [stream],
        recipe(val_streams=[stream], eval_steps=1, steps=1),
        make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal"),
        NS(layers=[], vocab_size=152064),
        "tests/fixtures/tokenizers/qwen3",
    )
    cfg, val = loaders(*args)
    assert cfg.pad_id == val.dataloader.pad_id == 151643
    dl = val.dataloader.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=16,
        num_tokens_per_microbatch=16,
        vision_processor=None,
    )
    dummy, labels = dl._dummy()
    assert dummy["input"].eq(151643).all() and labels.eq(-100).all()
    (batch,) = list(dl)
    assert batch.padding_mask.any() and batch.input[batch.padding_mask].eq(151643).all()
    assert batch.labels[batch.padding_mask].eq(-100).all()
    cfg, val = loaders(*args, saved_pad=0)
    assert cfg.pad_id == val.dataloader.pad_id == 0
    for bad in (None, 1, False, -1, 152064, "0"):
        with pytest.raises(ValueError, match="pad"):
            loaders(*args, saved_pad=bad)


def test_text_objective(tmp_path):
    from types import SimpleNamespace as NS

    from titaninfra.engine.grain import loaders

    path = tmp_path / "text.jsonl"
    path.write_text('{"text":"one two three four"}\n')
    text = StreamConfig(local=str(path), tokenizer_name="qwen3", add_bos_eos=False)
    args = (
        [text],
        recipe(steps=2, val_streams=[text], eval_steps=1),
        make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal"),
        NS(layers=[], vocab_size=152064),
        "tests/fixtures/tokenizers/qwen3",
    )
    train, val = loaders(*args)
    assert not train.weighted and not val.dataloader.weighted
    dl = val.dataloader.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=16,
        num_tokens_per_microbatch=16,
        vision_processor=None,
    )
    (batch,) = list(dl)
    assert "loss_weights" not in batch.to_input_dict("cpu").get("loss_kwargs", {})
    legacy, validation = loaders(*args, saved_weighted=True)
    assert legacy.weighted and not validation.dataloader.weighted


@pytest.mark.parametrize("training, validation", [("messages", "text"), ("mixed", "text"), ("text", "messages")])
def test_validation_weights_on_resume(tmp_path, training, validation):
    from types import SimpleNamespace as NS

    from titaninfra.engine.grain import loaders

    text = tmp_path / "text.jsonl"
    text.write_text('{"text":"one two three four"}\n')
    chat = tmp_path / "chat.jsonl"
    chat.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n')
    plain = StreamConfig(local=str(text), stream_id="text", tokenizer_name="qwen3", add_bos_eos=False)
    messages = StreamConfig(local=str(chat), stream_id="chat", tokenizer_name="qwen3", data_type="messages")
    groups = {"text": [plain], "messages": [messages], "mixed": [plain, messages]}
    args = (
        groups[training],
        recipe(steps=2, val_streams=groups[validation], eval_steps=1),
        make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal"),
        NS(layers=[], vocab_size=152064),
        "tests/fixtures/tokenizers/qwen3",
    )
    train, val = loaders(*args)
    assert train.weighted is (training != "text")
    assert val.dataloader.weighted is (validation == "messages")
    resumed, check = loaders(*args, saved_weighted=train.weighted)
    assert resumed.weighted is train.weighted
    assert check.dataloader.weighted is val.dataloader.weighted
    if training == "text":
        legacy, check = loaders(*args, saved_weighted=True)
        assert legacy.weighted and check.dataloader.weighted
        with pytest.raises(ValueError, match="invalid checkpoint weighted flag"):
            loaders(*args, saved_weighted=1)
    else:
        with pytest.raises(ValueError, match="message training requires weighted loss"):
            loaders(*args, saved_weighted=False)


@pytest.mark.parametrize("family", [None, "qwen3"])
def test_inherit_processor(tmp_path, family):
    import json
    from dataclasses import replace
    from types import SimpleNamespace as NS

    from titaninfra.engine.grain import loaders

    path = tmp_path / "text.jsonl"
    path.write_text('{"text":"one two three four five six seven eight nine ten"}\n' * 2)
    chat = tmp_path / "chat.jsonl"
    chat.write_text('{"messages":[{"role":"assistant","content":"hello"}]}\n')
    opts = {"family": family} if family else {}
    text = StreamConfig(local=str(path), add_bos_eos=False, **opts)
    val = StreamConfig(local=str(chat), data_type="messages", **opts)
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")

    def setup(t, v, **kw):
        return loaders(
            [t],
            recipe(steps=2, val_streams=[v], eval_steps=1),
            model,
            NS(layers=[], vocab_size=152064),
            "tests/fixtures/tokenizers/qwen3",
            **kw,
        )

    both = {"family": "qwen3", "tokenizer_name": "qwen3"}
    implicit, check = setup(text, val.model_copy(update={"tokenizer_name": "qwen3"}))
    explicit, ref = setup(text.model_copy(update=both), val.model_copy(update=both))
    assert implicit.pinned == explicit.pinned and check.dataloader.pinned == ref.dataloader.pinned
    for original, cfg in ((text, implicit), (val, check.dataloader)):
        assert original.tokenizer_name is None and "tokenizer_name" not in original.model_fields_set
        assert cfg.streams[0].model_fields_set == original.model_fields_set | set(both)
        assert cfg.streams[0].family == cfg.streams[0].tokenizer_name == "qwen3"
    kwargs = dict(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=4,
        num_tokens_per_microbatch=4,
        vision_processor=None,
    )

    def advance(dl, step):
        update = dl.prepare_step()
        it = iter(dl)
        for _ in range(update.gas):
            next(it)
        dl.commit(step)
        return dl.state_dict()

    historical = replace(explicit, streams=[text.model_copy(update={"tokenizer_name": "qwen3"})], pinned=())
    old = historical.build(**kwargs)
    saved = advance(old, 0)
    ids = json.loads(saved["data_plan"])["streams"]
    assert (tuple(ids) == explicit.pinned) == bool(family)
    restored, validation = setup(text.model_copy(update={"family": None}), val, saved_streams=ids)
    assert restored.pinned == tuple(ids) and validation.dataloader.pinned == ref.dataloader.pinned
    new = restored.build(**kwargs)
    new.load_state_dict(saved)
    assert new.state_dict() == saved
    assert advance(new, 1) == advance(old, 1)
    old.close()
    new.close()
    with pytest.raises(ValueError, match="identity drift"):
        setup(text.model_copy(update={"add_bos_eos": True}), val, saved_streams=ids)
    for field in ("family", "tokenizer_name"):
        with pytest.raises(ValueError, match=field):
            setup(text.model_copy(update={"local": "missing.jsonl"}), val.model_copy(update={field: "other"}))


@pytest.mark.parametrize(
    "opts,reason",
    [
        (dict(data_loading="mds", steps=2), "data_loading"),
        (dict(steps=2, grain_end_policy="drop_last"), "grain_end_policy"),
        (dict(steps=2, moe_bias_schedule=dict(calibration_steps=1)), "calibration"),
    ],
)
def test_cumulative_config(opts, reason):
    with pytest.raises(ValueError, match=reason):
        recipe(grain_budget_policy="cumulative", **opts)


@pytest.mark.parametrize(
    "opts", [dict(data_type="text"), dict(pack_strategy="no_pack"), dict(choose=1), dict(repeat=1)]
)
def test_cumulative_streams(opts):
    train = recipe(steps=2, grain_budget_policy="cumulative")
    stream = StreamConfig(**(dict(local="x", family="qwen3", data_type="messages", pack_strategy="full_sample") | opts))
    with pytest.raises(ValueError, match="cumulative"):
        validate_scheduling_combination([stream], train)


def test_cumulative_training(tmp_path):
    import json
    from contextlib import closing
    from types import SimpleNamespace as NS

    from titaninfra.engine import grain

    path = tmp_path / "chat.jsonl"
    path.write_text(
        json.dumps(dict(messages=[dict(role="user", content="hello"), dict(role="assistant", content=" yes" * 25)]))
        + "\n"
    )
    stream = StreamConfig(
        local=str(path),
        stream_id="chat",
        tokenizer_name="qwen3",
        family="qwen3",
        data_type="messages",
        pack_strategy="full_sample",
    )
    val_path = tmp_path / "val.jsonl"
    val_path.write_text('{"text":"hello world"}\n')
    val = StreamConfig(local=str(val_path), stream_id="val", tokenizer_name="qwen3", add_bos_eos=False)
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = recipe(
        steps=3,
        seq_len=64,
        global_batch_size=1,
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
        val_streams=[val],
        eval_steps=1,
    )
    validate_scheduling_combination([stream], train)
    cfg, validator = grain.loaders(
        [stream], train, model, NS(layers=[], vocab_size=152064), "tests/fixtures/tokenizers/qwen3"
    )
    assert cfg.budget_policy == "cumulative" and validator.dataloader.budget_policy == "exact"
    with closing(
        cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=64, num_tokens_per_microbatch=64)
    ) as dl:
        total = 0
        it = iter(dl)
        for i in range(3):
            u = dl.prepare_step()
            bs = [next(it) for _ in range(u.gas)]
            assert sum(int(b.labels.ne(-100).sum()) for b in bs) == u.global_loss_tokens > 0
            total += sum(int((~b.padding_mask).sum()) for b in bs)
            if i == 0:
                assert total != dl.target
            assert grain._tokens_seen(dl) == total - u.global_input_tokens
            dl.commit(i)
            assert grain._tokens_seen(dl) == total
            assert grain.state(dl)["planner"]["trained"]["chat"][0] == total


def test_cumulative_schedule_boundaries():
    from titaninfra.config import PackStrategy

    t = recipe(grain_budget_policy="cumulative")
    chat = StreamConfig(local="chat", family="qwen3", data_type="messages", pack_strategy="full_sample")
    quota = chat.model_copy(update={"repeat": 3})
    for streams in ([chat], [chat.model_copy(update={"proportion": 1.0})]):
        with pytest.raises(ValueError, match="steps"):
            validate_scheduling_combination(streams, t)
        validate_scheduling_combination(streams, recipe(steps=2, grain_budget_policy="cumulative"))
    for invalid in (
        chat,
        StreamConfig(local="text"),
        chat.model_copy(update={"pack_strategy": PackStrategy.NO_PACK}),
        chat.model_copy(update={"choose": 1}),
    ):
        with pytest.raises(ValueError):
            validate_scheduling_combination([quota, invalid.model_copy(update={"stream_id": "other"})], t)
    with pytest.raises(ValueError, match="strict"):
        validate_scheduling_combination([quota], recipe(grain_budget_policy="cumulative", grain_end_policy="infinite"))
    validate_scheduling_combination([quota], recipe())


@pytest.mark.parametrize("quota", [dict(repeat=3), dict(choose=3)])
def test_finite_cumulative_training(tmp_path, quota):
    import json
    from contextlib import closing
    from types import SimpleNamespace as NS

    from titaninfra.engine import grain

    path = tmp_path / "chat.jsonl"
    row = dict(messages=[dict(role="user", content="hello"), dict(role="assistant", content=" yes" * 25)])
    path.write_text((json.dumps(row) + "\n") * (3 if "choose" in quota else 1))
    chat = StreamConfig(
        local=str(path), stream_id="chat", family="qwen3", data_type="messages", pack_strategy="full_sample", **quota
    )
    t = recipe(seq_len=64, global_batch_size=1, grain_budget_policy="cumulative")
    validate_scheduling_combination([chat], t)
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    cfg, _ = grain.loaders([chat], t, model, NS(layers=[], vocab_size=152064), "tests/fixtures/tokenizers/qwen3")
    assert cfg.steps is None and cfg.mode == "strict" and cfg.budget_policy == "cumulative"

    def build():
        return closing(
            cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=64, num_tokens_per_microbatch=64)
        )

    with build() as dl, build() as restored:
        schedule = NS(training=NS(), optim=NS(lr_scheduler=NS()))
        grain.bind_schedule(schedule, t, dl)
        assert schedule.training.steps == dl.main_steps == 2 and schedule.optim.lr_scheduler.warmup_steps == 1
        assert grain.state(dl)["finite_budget"] == [117, 39]
        for i in range(2):
            u = dl.prepare_step()
            it = iter(dl)
            batches = [next(it) for _ in range(u.gas)]
            assert sum(int((~b.padding_mask).sum()) for b in batches) == u.global_input_tokens
            assert sum(int(b.labels.ne(-100).sum()) for b in batches) == u.global_loss_tokens
            if i:
                assert restored.prepare_step() == u
                other = iter(restored)
                for _ in batches:
                    next(other)
                restored.commit(i)
            dl.commit(i)
            if not i:
                restored.load_state_dict(dl.state_dict())
        assert restored.state_dict() == dl.state_dict()
        assert dl.terminal_audit["totals"]["trained"] == [117, 84, 3]


@pytest.mark.parametrize("opts,expected", [({}, "待规划"), ({"steps": 100}, "100")])
def test_startup_steps(opts, expected, monkeypatch):
    from types import SimpleNamespace

    from titaninfra.engine import pretrain

    logs = []
    monkeypatch.setattr(pretrain.logger, "info", logs.append)
    pretrain._log_training_start(SimpleNamespace(name="qwen3/0.6B"), recipe(**opts))
    assert len(logs) == 1 and f"步数={expected}，" in logs[0]


@pytest.mark.parametrize("flavor", ["debugmodel", "7B-Instruct"])
def test_qwen25_grain(tmp_path, flavor):
    import json
    from contextlib import closing
    from pathlib import Path

    from titaninfra.config import ModelConfig
    from titaninfra.engine.grain import loaders
    from titaninfra.models import load_model_spec

    root = Path("tests/fixtures/tokenizers/qwen2_5")
    if not (root / "tokenizer.json").is_file():
        pytest.skip("requires local Qwen2.5 assets")
    model = ModelConfig(
        name=f"qwen2_5/{flavor}",
        param_dtype="fp32",
        dtype="bf16",
        ac_mode="full",
        compile=False,
        attn_backend="flex",
        attn_mask_type="block_causal",
        dp_shard=1,
    )
    spec = load_model_spec(model.family, flavor)
    text = tmp_path / "text.jsonl"
    text.write_text(json.dumps(dict(text="hello" + " hello" * 63)) + "\n")
    train = recipe(steps=1, seq_len=64, global_batch_size=1)
    stream = StreamConfig(local=str(text), family=model.family)
    cfg, _ = loaders([stream], train, model, spec, root)
    assert cfg.streams[0].tokenizer_name == cfg.processors[0].family == "qwen2_5"

    def build(cfg):
        return closing(
            cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=64, num_tokens_per_microbatch=64)
        )

    with build(cfg) as dl:
        u = dl.prepare_step()
        b = next(iter(dl))
        assert u.global_input_tokens == u.global_loss_tokens == 64
        assert b.labels.tolist() == b.input.tolist()[1:] + [151645]
        dl.commit(0)
    chat = tmp_path / "chat.jsonl"
    chat.write_text(
        json.dumps(dict(messages=[dict(role="user", content="hello"), dict(role="assistant", content="world")])) + "\n"
    )
    messages = StreamConfig(
        local=str(chat), family=model.family, data_type="messages", pack_strategy="full_sample", choose=1
    )
    cfg, _ = loaders(
        [messages], recipe(seq_len=64, global_batch_size=1, grain_budget_policy="cumulative"), model, spec, root
    )
    with build(cfg) as dl:
        u = dl.prepare_step()
        b = next(iter(dl))
        assert (
            u.global_trajectories == 1
            and 0 < u.global_loss_tokens == int(b.labels.ne(-100).sum()) < u.global_input_tokens
        )
        assert b.model_kwargs["loss_kwargs"]["loss_weights"].eq(b.labels.ne(-100)).all()
        dl.commit(0)
    with pytest.raises(ValidationError, match="ep=2 requires a MoE model.*qwen2_5/.*Set ep=1"):
        model.model_copy(update={"ep": 2})
    assert model.ep == 1
    with pytest.raises(ValidationError, match="attn_backend") as error:
        model.model_copy(update={"attn_backend": "sdpa"})
    assert error.value.errors()[0]["loc"] == ("attn_backend",)
    # The request must agree with the actual layer configs supplied to the loader.
    with pytest.raises(ValueError, match="attn_backend"):
        loaders([stream], train, model.model_copy(update={"attn_backend": "varlen"}), spec, root)
    for change in (dict(tp=2), dict(pp=2, num_pp_microbatches=2)):
        parallel = model.model_copy(update=change)
        cfg, _ = loaders([stream], train, parallel, spec, root)
        assert (cfg.tp, cfg.pp, cfg.num_pp_microbatches) == (parallel.tp, parallel.pp, parallel.num_pp_microbatches)
    with pytest.raises(ValueError, match="dense Qwen3"):
        loaders([stream], train, model.model_copy(update={"cp": 2}), spec, root)
    with pytest.raises(ValueError, match="family"):
        loaders([stream.model_copy(update={"family": "qwen3"})], train, model, spec, root)
