"""Mini LoRA keeps the ordered two-update text control on native Grain."""

import json
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from examples.inkling2_loop import build_config
from titaninfra.config import ClusterConfig, LoRAConfig, TrainConfig, preflight
from titaninfra.config._grain import validate_mini_grain
from titaninfra.data.elastic_plan import place_rows
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.engine import grain
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.models.inkling2_loop.training import layer_lr_overrides

_ASSETS = Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    model, train, (stream,) = build_config(
        "sft",
        hf_path=str(_ASSETS),
        data=str(tmp_path / "train.parquet"),
        output=str(tmp_path / "run"),
        seq_len=512,
        dp_shard=8,
        ep=8,
        global_batch_size=8,
        grain_budget_policy="cumulative",
    )
    lora = LoRAConfig(rank=16, alpha=32.0, target_modules=[f"attention.{key}" for key in ("wq", "wk", "wv", "wo")])
    model = model.model_copy(update={"lora": lora})
    fields = {key: getattr(train, key) for key in train.model_fields_set - {"steps"}}
    fields.update(
        grain_end_policy="strict",
        scheduler=train.scheduler.model_copy(update={"warmup_steps": 1}),
        deterministic_training=True,
        shuffle=False,
    )
    return model, TrainConfig.model_validate(fields), stream.model_copy(update={"choose": 208})


def _control(path):
    """Recreate the ordered W826 conversations independently of any retired loader."""
    rows, docs = [], []
    tokenizer = grain.Processor(str(_ASSETS), True)()
    for i in range(320):
        value = i + 11
        question = f"Convert {value} kilometers to meters. Give the exact integer and the unit."
        sample = dict(
            messages=[dict(role="user", content=question), dict(role="assistant", content=f"{1000 * value} meters.")],
            thinking_intent={"effort": 0.1},
        )
        docs.append(tokenize_sample(sample, tokenizer, "inkling2_loop"))
        rows.append({"id": f"router-train-{i:04d}", **{k: json.dumps(v) for k, v in sample.items()}})
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert {len(doc.input_ids) for doc in docs} == {38}
    assert {sum(label != -100 for label in doc.labels) for doc in docs} == {8}
    return docs


def _open(cfg):
    # Collect all eight rows locally. Check the actual DP8 placement separately.
    return closing(
        cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=512, num_tokens_per_microbatch=8 * 512)
    )


def _consume(reader, docs, step):
    update = reader.prepare_step()
    assert (update.step, update.gas, update.dummy_slots) == (step, 1, 0)
    assert (update.global_input_tokens, update.global_loss_tokens, update.global_trajectories) == (3944, 832, 104)
    grid = place_rows(reader.pending, dp=8, local_batch_size=1)
    assert grid == tuple(((rank,),) for rank in range(8))
    batch = next(iter(reader))
    weights = batch.model_kwargs["loss_kwargs"]["loss_weights"]
    assert torch.equal(weights, batch.labels.ne(-100).float())
    for rank, ref in enumerate(reader.planner.refs):
        start = 104 * step + rank * 13
        assert [s.occurrence.index for s in ref.spans] == list(range(start, start + 13))
        selected = docs[start : start + 13]
        # The old packed row shifted once. Shifting every document separately
        # would discard twelve additional routed positions per rank.
        inputs = [token for d in selected for token in d.input_ids][:-1]
        targets = [label for d in selected for label in d.labels][1:]
        part = slice(rank * 512, (rank + 1) * 512)
        assert batch.input[part].tolist() == inputs + [199999] * 19
        assert batch.labels[part].tolist() == targets + [-100] * 19
        assert batch.positions[part].tolist() == (list(range(38)) * 13)[:-1] + [-1] * 19
        assert batch.padding_mask[part].tolist() == [False] * 493 + [True] * 19
        assert int(batch.labels[part].ne(-100).sum()) == 104
    reader.commit(step)
    return update


def test_finite_grain_replays_two_packed_updates_and_the_next_draw_after_restore(recipe):
    model, train, stream = recipe
    docs = _control(stream.local)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8)).require_valid()
    assert (plan.mesh.dp, plan.mesh.ep, plan.inputs.token_target) == (8, 8, 4096)
    spec = build_model_spec(model, train)
    cfg, _ = grain.loaders([stream], train, model, spec, _ASSETS)
    assert cfg.weighted and cfg.steps is None and not cfg.shuffle
    with _open(cfg) as reader:
        assert reader.main_steps == 2
        _consume(reader, docs, 0)
        state = reader.state_dict()
        second = _consume(reader, docs, 1)
        assert reader.prepare_step() is None
    with _open(cfg) as resumed:
        resumed.load_state_dict(state)
        assert _consume(resumed, docs, 1) == second
        assert resumed.prepare_step() is None


def test_mini_lora_rejects_conflicting_freeze_and_empty_router_group(recipe):
    model, train, _ = recipe
    validate_mini_grain(model, train)
    rules = layer_lr_overrides("Mini", router_lr_multiplier=0.25)
    with pytest.raises(ValueError, match="layer_lr_overrides"):
        validate_mini_grain(model, train.model_copy(update={"optimizer": {"layer_lr_overrides": rules}}))
    with pytest.raises(ValueError, match="Grain LoRA"):
        validate_mini_grain(model, train.model_copy(update={"freeze_params": ["vision_encoder"]}))
    with pytest.raises(ValueError, match="Grain LoRA"):
        validate_mini_grain(model.model_copy(update={"freeze_expert_bias": False}), train)
    extra = model.lora.model_copy(update={"trainable_modules": ["lm_head"]})
    with pytest.raises(ValueError, match="Grain LoRA"):
        validate_mini_grain(model.model_copy(update={"lora": extra}), train)


def test_mini_lora_does_not_inherit_infinite_or_unbounded_sft(recipe):
    model, train, stream = recipe
    with pytest.raises(ValueError, match="Grain LoRA"):
        validate_mini_grain(model, train.model_copy(update={"grain_end_policy": "infinite", "steps": 2}))
    spec = build_model_spec(model, train)
    for update in ({"choose": None}, {"pack_strategy": "no_pack"}):
        with pytest.raises(ValueError, match="full_sample"):
            grain.loaders([stream.model_copy(update=update)], train, model, spec, _ASSETS)
