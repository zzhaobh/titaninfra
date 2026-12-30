"""Bind real Grain recipes to the existing CPU model-parallel controls.

The decoder supplies its native layout and vocabulary. The Gloo workers
measure a small projection and a sharded MLP, not a full decoder update.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_grain_unified_layout_gloo import _ROWS, _SIZE, _pipeline_worker, _tensor_worker
from titaninfra.config import StreamConfig
from titaninfra.config._grain import validate_grain_decoder
from titaninfra.config._pipeline import validate_pipeline_batch, validate_pipeline_stages
from titaninfra.engine import grain
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.planning.inputs import plan_inputs


def _model(*, tp=1, pp=1):
    return make_test_model_config(
        name="qwen3/8B",
        attn_mask_type="block_causal",
        tp=tp,
        pp=pp,
        num_pp_microbatches=pp,
        pipeline_parallel_schedule="GPipe" if pp > 1 else "1F1B",
        enable_sequence_parallel=False,
    )


@pytest.fixture
def source(tmp_path):
    # Preserve the independent workers' literal character-ID references
    # through the production fast tokenizer without fetching any assets.
    vocab = {"[UNK]": 0} | {str(i): i for i in range(1, 128)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.save_pretrained(tmp_path)
    path = tmp_path / "train.jsonl"
    with path.open("w") as out:
        for text in _ROWS:
            out.write(json.dumps({"text": " ".join(str(ord(c)) for c in text)}) + "\n")
    return StreamConfig(local=str(path), stream_id="x", family="qwen3", add_bos_eos=False, pack_strategy="no_pack")


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize(("tp", "pp", "worker"), [(2, 1, _tensor_worker), (1, 2, _pipeline_worker)])
def test_native_recipe_reaches_sharded_gradient_and_pipeline_tail_controls(tmp_path, source, tp, pp, worker):
    model = _model(tp=tp, pp=pp)
    train = recipe(seq_len=_SIZE, global_batch_size=3, steps=2, shuffle=False)
    validate_pipeline_batch(model, train, world_size=2, dp_degree=1)
    assert validate_grain_decoder(model, train, world_size=2) == "dense"
    plan = plan_inputs(model, train, dp=1)
    assert plan.token_target == 24 and plan.gradient_accumulation_steps is None
    spec = build_model_spec(model, train)
    validate_pipeline_stages(model, spec)
    cfg, validator = grain.loaders([source], train, model, spec, tmp_path)
    assert validator is None and not cfg.weighted
    assert (cfg.tp, cfg.pp, cfg.num_pp_microbatches) == (tp, pp, model.num_pp_microbatches)
    torch.multiprocessing.spawn(worker, args=((tmp_path / "store").as_uri(), cfg), nprocs=2, join=True)


def test_combined_layout_binds_only_dp_and_pipeline_width_to_automatic_budget(tmp_path, source):
    model = _model(tp=2, pp=2).model_copy(update={"num_pp_microbatches": 4})
    train = recipe(seq_len=_SIZE, global_batch_size=-1, steps=2, shuffle=False)
    validate_pipeline_batch(model, train, world_size=8, dp_degree=2)
    assert plan_inputs(model, train, dp=2).token_target == _SIZE * 2 * 4
    saved = plan_inputs(model, train, dp=2, saved_target=24)
    assert saved.token_target == 24 and saved.target_source == "saved"
    cfg, _ = grain.loaders([source], train, model, build_model_spec(model, train), tmp_path, saved_target=24)
    assert (cfg.tp, cfg.pp, cfg.num_pp_microbatches, cfg.saved_target) == (2, 2, 4, 24)
    with pytest.raises(ValueError, match="DP degree"):
        validate_pipeline_batch(model, train, world_size=8, dp_degree=4)


def test_schedule_rejects_unbound_weighted_loss_before_opening_assets(tmp_path):
    model, train = _model(pp=2), recipe()
    spec = build_model_spec(model, train)
    text = StreamConfig(local="missing", family="qwen3")
    chat = StreamConfig(local="missing", family="qwen3", data_type="messages", pack_strategy="full_sample")
    for inputs, weighted in (([text], True), ([chat], False), ([text, chat], False)):
        with pytest.raises(ValueError, match="unweighted text"):
            grain.loaders(inputs, train, model, spec, tmp_path, saved_weighted=weighted)
    with pytest.raises(ValueError, match="stage-aware"):
        validate_pipeline_batch(model, recipe(val_streams=[text], eval_steps=1))
    with pytest.raises(ValueError, match="HF export"):
        validate_pipeline_batch(model, recipe(last_save_model_only=True, last_save_in_hf=True))


def test_unqualified_layouts_and_modified_engine_fail_closed():
    train = recipe()
    model = _model(tp=2)
    for other in (
        model.model_copy(update={"cp": 2}),
        make_test_model_config(name="qwen3/30B-A3B", tp=2, ep=2),
        model.model_copy(update={"lora": {"rank": 8}}),
    ):
        with pytest.raises(ValueError, match="dense AdamW"):
            validate_pipeline_batch(other, train)
    with pytest.raises(ValueError, match="divisible by 2"):
        validate_pipeline_batch(model.model_copy(update={"enable_sequence_parallel": True}), recipe(seq_len=17))
    tied = make_test_model_config(name="qwen3/0.6B", pp=2, num_pp_microbatches=2)
    with pytest.raises(ValueError, match="tied"):
        validate_pipeline_stages(tied, build_model_spec(tied, train))
    with pytest.raises(ValueError, match="TP layout"):
        grain.build(SimpleNamespace(parallelism=model.to_torchtitan_parallelism_config()), train, None)
