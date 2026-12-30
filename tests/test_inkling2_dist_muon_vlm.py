"""CPU checks for Mini's frozen-vision DistMuon recipes and complete image rows."""

import io
import runpy
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from torchtitan.components.optim import AdamW

from titaninfra.config import DistMuonConfig, TrainConfig, preflight
from titaninfra.data.elastic_plan import place_rows
from titaninfra.data.grain_plan import Planner, bind_target
from titaninfra.data.grain_workers import streams as open_streams
from titaninfra.engine import grain
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.optimizers import inkling2_dist_muon as backend
from titaninfra.optimizers import inkling2_dist_muon_container as container
from titaninfra.optimizers.resume import LRSchedulersContainer

_RECIPES = Path(__file__).resolve().parents[1] / "recipes/inkling2_mini"
_MINI = Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"
_REPLY = "a" + " b" * 1200


@pytest.mark.parametrize(
    ("stage", "control", "rates"),
    [
        ("pretrain", "pretrain_adamw", (1e-5, 1e-5)),
        ("sft", "sft_adamw", (5e-6, 5e-6)),
        ("grpo", "grpo_muon_adamw", (1e-6, 5e-6)),
    ],
)
def test_production_uses_dist_muon_and_separate_checkpoint_roots(stage, control, rates):
    recipe = runpy.run_path(str(_RECIPES / f"{stage}.py"))
    legacy = runpy.run_path(str(_RECIPES / f"{control}.py"))["train"]
    train, model = recipe["train"], recipe["model"]
    assert train.dump_folder != legacy.dump_folder
    for config in (train, legacy):
        assert not {"num_workers", "worker_cpu_cores", "multimodal_worker_cpu_ratio"} & config.model_dump().keys()
    assert legacy.optimizer.name == ("MuonAdamW" if stage == "grpo" else "AdamW")
    assert train.freeze_params == ["vision_encoder"]
    assert (model.dp_replicate, model.dp_shard, model.ep) == (1, 8, 8)
    opt = train.optimizer
    assert isinstance(opt, DistMuonConfig)
    assert (opt.lr, opt.muon_lr) == rates
    assert opt.muon_gather_mode and opt.muon_scale_factor == 0.2 and not opt.muon_include_router
    assert opt.dist_muon_compile_ns is False and opt.muon_ns_dtype == "bf16"
    if stage == "grpo":
        assert legacy.optimizer.muon_lr == 1e-4 and not legacy.optimizer.muon_gather_mode
        cfg = recipe["config"]
        assert not cfg.generator.image_inputs and cfg.train.global_batch_size == 16
        with pytest.raises(ValueError, match="image"):
            cfg.model_copy(update={"generator": {"image_inputs": True}})
    else:
        assert (train.seq_len, train.local_batch_size, train.global_batch_size, train.loss_num_chunks) == (
            2048,
            2,
            16,
            8,
        )
        assert train.uses_grain and train.optimizer.state_dtype == "bf16"


@pytest.mark.parametrize("stage", ["pretrain", "sft", "grpo"])
def test_unqualified_launch_does_not_change_optimizers(stage, monkeypatch):
    import titaninfra
    import titaninfra.rl as rl

    monkeypatch.setattr(sys, "argv", ["recipe.py"])
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("NPROC_PER_NODE", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1" if stage == "grpo" else "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    launch = Mock(side_effect=AssertionError("unsupported layout reached the trainer"))
    monkeypatch.setitem(vars(titaninfra), "OfflineTrainer", launch)
    monkeypatch.setattr(rl, "RLTrainer", launch)
    with pytest.raises(ValueError, match="DistMuon"):
        runpy.run_path(str(_RECIPES / f"{stage}.py"), run_name="__main__")
    launch.assert_not_called()


@pytest.mark.parametrize("scratch", [False, True])
def test_pretrain_from_weights_or_scratch_keeps_one_optimizer_recipe(tmp_path, monkeypatch, scratch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    recipe = runpy.run_path(str(_RECIPES / "pretrain.py"))
    train, model = recipe["train"], recipe["model"]
    if scratch:
        train = train.model_copy(update={"initial_load_path": None, "initial_load_in_hf": False})
    assert train.initial_load_path == (None if scratch else recipe["hf"])
    assert train.initial_load_in_hf is not scratch
    preflight(model=model, train=train, cluster=recipe["cluster"]).require_valid()
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text":"example input"}\n')
    stream = recipe["streams"][0].model_copy(update={"local": str(path)})
    spec = build_model_spec(model, train)
    cfg, _ = grain.loaders([stream], train, model, spec, _MINI)
    assert not cfg.weighted and (cfg.budget_policy, cfg.mode) == ("exact", "strict")
    optim = _build_optimizer_config(train, [], model, spec, streams=[stream], stage="pretrain")
    assert isinstance(optim.full_matrix_optimizer, container.Inkling2DistMuonContainer.Config)


def _image_example(index):
    image = io.BytesIO()
    Image.new("RGB", (80, 40), ("red", "blue", "green")[index]).save(image, format="PNG")
    prompt = [
        {"type": "image", "source": {"type": "bytes", "data": image.getvalue()}},
        {"type": "text", "text": f"Question {index}"},
    ]
    # Each document occupies more than half a row, forcing three distinct rows.
    reply = [{"type": "text", "text": _REPLY}]
    return {
        "sample_id": str(index),
        "messages": [{"role": "user", "blocks": prompt}, {"role": "assistant", "blocks": reply}],
    }


def test_three_image_quota_keeps_labels_and_stops_without_duplicating_examples(tmp_path, monkeypatch):
    """Exercise the real Chat processor and planner, then simulate the eight-rank placement."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    recipe = runpy.run_path(str(_RECIPES / "sft.py"))
    model, train = recipe["model"], recipe["train"]
    fields = train.model_dump(exclude_unset=True, exclude={"steps"})
    train = TrainConfig.model_validate({**fields, "grain_end_policy": "strict"})
    path = tmp_path / "vision.parquet"
    pq.write_table(pa.Table.from_pylist([_image_example(i) for i in range(3)]), path)
    source = recipe["streams"][0]
    with pytest.raises(ValueError, match="full_sample"):
        source.model_copy(update={"pack_strategy": "no_pack"})
    stream = source.model_copy(update={"local": str(path), "repeat": 1})
    assert stream.pack_strategy.value == "full_sample"
    assert stream.model_copy(update={"pack_strategy": "no_pack"}).repeat == 1
    cfg, _ = grain.loaders([stream], train, model, build_model_spec(model, train), _MINI)
    assert cfg.prefetch == train.prefetch_depth == 2
    assert cfg.weighted and cfg.steps is None and cfg.mode == "strict"
    assert (cfg.pad_id, cfg.spatial_merge_size, cfg.label_vocab_size) == (199999, 1, 200058)
    (opened,) = open_streams(cfg).values()
    dp, local = 8, train.local_batch_size
    target = bind_target(train.seq_len, cfg.global_batch_size, dp=dp, local_batch_size=local)
    planner = Planner(
        [opened],
        seq_len=train.seq_len,
        target=target,
        steps=cfg.steps,
        mode=cfg.mode,
        budget_policy=cfg.budget_policy,
        shuffle=cfg.shuffle,
        seed=cfg.seed,
    )
    step = planner.advance()
    assert planner.main_steps == 1 and step.global_trajectories == 3
    assert [span.occurrence.index for ref in planner.refs for span in ref.spans] == [0, 1, 2]
    grid = place_rows(step, dp=dp, local_batch_size=local)
    slots = [slot for rank in grid for wave in rank for slot in wave]
    assert slots.count(None) == 13 and sorted(i for i in slots if i is not None) == [0, 1, 2]
    supervised = 0
    pixels = []
    answer = opened.tokenizer.encode(
        f"<|message_model|><|content_text|>{_REPLY}<|end_message|>", add_special_tokens=False
    )
    for ref in planner.refs:
        row, labels = opened.materialize(ref, train.seq_len, pad_id=cfg.pad_id)
        assert torch.as_tensor(row["grid_thw"]).tolist() == [[1, 1, 2]]
        assert row["pixel_values"].shape == (2, 40, 40, 3)
        pixels.append(row["pixel_values"])
        assert int(row["input"].eq(200054).sum()) == 2
        assert (labels[row["padding_mask"] | row["input"].eq(200054)] == -100).all()
        assert labels[labels.ne(-100)].tolist() == [*answer, 200006]
        assert int(labels.eq(200006).sum()) == 1
        assert labels[ref.row.input_tokens - 1] == 200006
        supervised += int(labels.ne(-100).sum())
    assert supervised == step.global_loss_tokens > 3
    assert all(not torch.equal(a, b) for a, b in pairwise(pixels))
    planner.ack(step)
    assert planner.advance() is None


class _MetaMuon(torch.optim.Optimizer):
    """Capture groups at the CUDA transport boundary without emulating an update."""

    def __init__(self, entries, *, lr, **kwargs):
        self.dist_muon_layout = "loop"
        self.ns_backend = kwargs["ns_backend"]
        self.compile_ns = kwargs["compile_ns"]
        names, parameters = zip(*entries, strict=True)
        super().__init__([{"params": parameters, "param_names": names}], {"lr": lr})


@pytest.mark.parametrize("ep", [4, 8])
def test_image_optimizer_owns_each_physical_weight_once_and_schedules_both_groups(ep, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    recipe = runpy.run_path(str(_RECIPES / "sft.py"))
    model = recipe["model"].model_copy(update={"ep": ep, "dp_shard": ep, "dp_replicate": 8 // ep})
    # Separate the two rates to catch accidental reuse of the AdamW group rate.
    train = recipe["train"].model_copy(update={"optimizer": {"muon_lr": 7e-6}})
    spec = build_model_spec(model, train)
    assert (len(spec.layers), spec.effective_layers) == (24, 48)
    with torch.device("meta"):
        mini = spec.build()
    config = _build_optimizer_config(train, [], model, spec, streams=recipe["streams"], stage="sft")
    assert config.full_matrix_optimizer.ep == ep
    monkeypatch.setattr(container, "Inkling2DistMuon", _MetaMuon)
    optim = config.build(model_parts=[mini])
    assert not any(p.requires_grad for p in mini.vision_encoder.parameters())
    expected = {name for name, p in mini.named_parameters() if p.requires_grad}
    assigned = {}
    owners = set()
    for optimizer in optim:
        assert isinstance(optimizer, (_MetaMuon, AdamW))
        (group,) = optimizer.param_groups
        for name, param in zip(group["param_names"], group["params"], strict=True):
            assert name not in assigned and id(param) not in owners
            owners.add(id(param))
            assigned[name] = (type(optimizer), group["lr"])
    assert set(assigned) == expected
    assert Counter(assigned.values()) == {
        (_MetaMuon, 7e-6): 116,
        (_MetaMuon, 3.5e-6): 116,
        (AdamW, 5e-6): 149,
        (AdamW, 2.5e-6): 288,
    }
    for name in ("tok_embeddings.weight", "lm_head.weight", "norm.weight", "message_query"):
        assert assigned[name] == (AdamW, 5e-6)
    for layer in range(24):
        scale = 0.5 if 6 <= layer < 18 else 1.0
        for projection in ("attention.wq", "feed_forward.routed_experts.w13", "feed_forward.routed_experts.w2"):
            assert assigned[f"layers.{layer}.{projection}.weight"] == (_MetaMuon, 7e-6 * scale)
        assert assigned[f"layers.{layer}.feed_forward.router.gate.weight"] == (AdamW, 5e-6 * scale)
    scheduler = LRSchedulersContainer.Config(warmup_steps=train.scheduler.warmup_steps)
    schedulers = scheduler.build(optimizers=optim, training_steps=train.steps)
    for item in schedulers.schedulers:
        (group,) = item.optimizer.param_groups
        (base,) = item.base_lrs
        assert base == assigned[group["param_names"][0]][1]
        assert group["lr"] == pytest.approx(base / train.scheduler.warmup_steps)


@pytest.mark.parametrize("ep", [4, 8])
def test_repeated_visit_cannot_register_the_same_parameter_twice(ep, monkeypatch):
    monkeypatch.setattr(backend, "is_initialized", lambda: True)
    monkeypatch.setattr(backend, "get_world_size", lambda: 8)

    def gather(reports, local):
        reports[:] = [local] * len(reports)

    monkeypatch.setattr(backend, "all_gather_object", gather)
    shared = torch.nn.Parameter(torch.ones(1))
    entries = [(f"layers.{index}.attention.wq.weight", shared) for index in (6, 7)]
    with pytest.raises(ValueError, match="unique physical parameters"):
        backend.Inkling2DistMuon(entries, lr=5e-6, ep=ep)
