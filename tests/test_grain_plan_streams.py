"""Ordinary preflight can reject a stream recipe before binding any assets."""

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from titaninfra.config import ClusterConfig, DSparkConfig, StreamConfig, TrainConfig, preflight
from titaninfra.planning.inputs import place_record_rows


def _plan(train, streams=None, **options):
    return preflight(
        model=make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal"),
        cluster=ClusterConfig(gpus_per_node=1), train=train, streams=streams, **options,
    )


def test_unbound_bundle_ids_stay_pending_and_do_not_change_v2_admission():
    streams = [StreamConfig(local=f"{folder}/private-source", proportion=0.5) for folder in ("a", "b")]
    train = recipe(steps=4, mix_unit="input_tokens", val_streams=streams, eval_steps=1)
    plan = _plan(train, streams)
    assert any("stream metadata" in check.reason for check in plan.require_valid().pending)
    assert plan.to_json() == _plan(train).to_json()
    assert "private-source" not in plan.to_json()
    assert all(stream.stream_id is None for stream in streams)


@pytest.mark.parametrize("validation", [False, True])
def test_duplicate_explicit_ids_are_known_before_binding(validation):
    group = [StreamConfig(local=folder, stream_id="private-id") for folder in ("a", "b")]
    train = recipe(steps=4, val_streams=group, eval_steps=1) if validation else recipe(steps=4)
    plan = _plan(train, group[:1] if validation else group)
    with pytest.raises(ValueError, match="duplicate Grain stream identity"):
        plan.require_valid()
    assert "private-id" not in plan.to_json()


@pytest.mark.parametrize(
    "settings,quotas,error",
    [
        ({}, [{"proportion": 1}], "steps"),
        ({"steps": 3}, [{"proportion": 0}], "proportion"),
        ({}, [{"choose": 2}, {"repeat": 1}], "proportion / repeat / choose"),
        ({"mix_unit": "input_tokens"}, [{"choose": 3}], "explicit proportion"),
    ],
)
def test_schedule_rejections_do_not_publish_source_details(settings, quotas, error):
    train = recipe(**settings)
    streams = [StreamConfig(local=f"private-{i}", **quota) for i, quota in enumerate(quotas)]
    plan = _plan(train, streams)
    with pytest.raises(ValueError, match=error):
        plan.require_valid()
    assert "private-" not in plan.to_json()


@pytest.mark.parametrize("finite", [True, False])
def test_no_pack_uses_each_candidate_mesh(finite):
    train = recipe(
        grain_budget_policy="cumulative", shuffle=False, global_batch_size=2,
        **({} if finite else {"steps": 4, "grain_end_policy": "infinite"}),
    )
    stream = StreamConfig(
        local="unopened", pack_strategy="no_pack",
        **({"data_type": "messages", "repeat": 1} if finite else {}),
    )
    plan = _plan(train, [stream], node_counts=(1, 2, 4))
    # One rank accumulates both records. Two ranks consume one apiece.
    expected = {1: (((0,), (1,)),), 2: (((0,),), ((1,),))}
    assert plan.valid_node_counts == tuple(expected)
    for nodes, grid in expected.items():
        mesh = plan.require_valid(nodes).mesh
        assert place_record_rows(
            train.global_batch_size, dp=mesh.dp, local_batch_size=train.local_batch_size, repeating=not finite,
        ) == grid
    assert plan.invalid_node_counts == (4,)
    for nodes in plan.invalid_node_counts:
        with pytest.raises(ValueError, match="no_pack requires"):
            plan.require_valid(nodes)


def test_training_and_validation_must_share_the_input_adapter():
    train = recipe(steps=4, val_streams=[StreamConfig(local="val", tokenizer_name="qwen3")], eval_steps=1)
    _plan(train, [StreamConfig(local="train")]).require_valid()
    with pytest.raises(ValueError, match="tokenizer_name"):
        _plan(train, [StreamConfig(local="train", tokenizer_name="llama3")]).require_valid()


def test_capture_and_pipeline_validate_real_stream_kinds():
    chat = [StreamConfig(local="chat", data_type="messages")]
    text = [StreamConfig(local="text", pack_strategy="no_pack")]
    train = recipe(steps=4, seq_len=128, accelerator_graph="all_groups")
    _plan(train, text).require_valid()
    with pytest.raises(ValueError, match="accelerator_graph requires dense unweighted no_pack"):
        _plan(train, chat).require_valid()

    model = make_test_model_config(
        name="qwen3/8B", attn_mask_type="block_causal", pp=2, num_pp_microbatches=2, pipeline_parallel_schedule="GPipe",
    )
    options = dict(model=model, cluster=ClusterConfig(gpus_per_node=2), train=recipe(steps=4))
    preflight(streams=text, **options).require_valid()
    with pytest.raises(ValueError, match="unweighted text"):
        preflight(streams=chat, **options).require_valid()


def test_draft_anchor_constraint_is_checked_without_repacking():
    from recipes.inkling2_mini import sft

    draft = DSparkConfig(raw_model_path="/unopened/draft", anchors_per_document=2)
    train = sft.train.model_copy(update={"speculative": draft})
    options = dict(model=sft.model, train=train, cluster=sft.cluster)
    preflight(**options).require_valid()
    with pytest.raises(ValueError, match="anchors_per_document requires no_pack"):
        preflight(streams=sft.streams, **options).require_valid()
    assert sft.streams[0].pack_strategy == "full_sample"


def test_historical_cursor_keeps_its_unresolved_unit_and_budget():
    train = TrainConfig.from_manifest(recipe(global_batch_size=-1).model_dump() | {"mix_unit": "loss_tokens"})
    archived = _plan(train, [StreamConfig(local="old-source")])
    candidate = archived.require_valid()
    assert candidate.inputs.token_target is None
    assert any("loss_tokens cursor" in check.reason for check in candidate.pending)
    assert archived.to_json() == _plan(train).to_json()
