"""Compilation choices must stay independent of batch accounting and graph capture."""

import pytest

from examples.rl.kimi_fixed_math import make_kimi_fixed_math_config
from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _generator, _make_config, _resources
from tests.test_preflight_mini_grain import _model, _train
from titaninfra.config import ClusterConfig, RendererConfig, preflight
from titaninfra.planning.resolution import RuntimeReceipt


def test_kimi_trim_describes_candidate_shapes_without_changing_the_update_or_plan():
    rl = make_kimi_fixed_math_config(
        dump_folder="runs/test", ckpt_subdir="checkpoints", max_prompt_tokens=384,
        packed_trim_alignment=8192, dispatch="early",
    )
    cluster = ClusterConfig(gpus_per_node=8)
    plan = preflight(rl=rl, cluster=cluster)
    wire = plan.to_json()
    info = plan.explain(rl=rl)
    comp = info.compilation
    assert tuple(comp.aligned_widths) == (8192, 16384, 24576, 32768)
    assert comp.token_capacity == info.rl_batch.tokens_per_microbatch_per_dp_rank
    assert [width // comp.loss_chunks for width in comp.aligned_widths] == [512, 1024, 1536, 2048]
    assert comp.trainer_graph.mode == "off" and comp.generator_enforce_eager is True
    assert comp.flex_attention_autotune is False and comp.local_compile_regions.resolved is None
    assert plan.to_json() == wire
    fixed = rl.model_copy(update={"packed_trim_alignment": None, "flex_attention_autotune": True})
    other = preflight(rl=fixed, cluster=cluster).explain(rl=fixed)
    assert tuple(other.compilation.aligned_widths) == (32768,)
    assert other.compilation.flex_attention_autotune is True
    assert other.rl_batch == info.rl_batch


def test_varlen_document_bound_does_not_create_a_flex_policy():
    rl = _make_config(
        model=make_test_model_config(
            name="qwen3/0.6B", dp_shard=1, attn_backend="varlen", attn_mask_type="block_causal"
        ),
        resources=_resources(trainer_gpus=1, generator_gpus=1, max_concurrent_rollouts=4),
        renderer=RendererConfig(family="qwen3"),
        generator=_generator(
            stop_token_ids=(151645, 151643), enforce_eager=True, enable_prefix_caching=False, async_scheduling=False
        ),
        max_num_documents=16,
    )
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=2))
    comp = plan.explain(rl=rl).compilation
    assert comp.max_num_documents == 16 and comp.requested_attention_backend == "varlen"
    assert comp.flex_attention_autotune is None
    assert comp.trainer_graph.mode == "off"


@pytest.mark.parametrize("name", ["qwen3/8B", "llama3/8B"])
def test_explicit_dense_regions_are_checked_against_the_observed_binding(name):
    model = make_test_model_config(name=name, attn_mask_type="block_causal", compile=True, local_compile_regions=("rope",))
    train = make_test_train_config(local_batch_size=2)
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    report = plan.explain(model=model, train=train)
    assert report.compilation.local_compile_regions.status == "pending"
    assert tuple(report.compilation.aligned_widths) == (8192,)
    assert report.compilation.generator_enforce_eager is None
    good = RuntimeReceipt(rank=0, local_compile_regions=("rope",))
    assert plan.explain(model=model, train=train, observed=good).compilation.local_compile_regions.status == "verified"
    for names in ((), ("loss",), ("rope", "rope"), ("",)):
        with pytest.raises(ValueError, match="local_compile_regions"):
            plan.explain(model=model, train=train, observed=RuntimeReceipt(rank=0, local_compile_regions=names))


def test_omitted_regions_distinguish_loop_and_unknown_factory_defaults():
    model, train = _model(), _train()
    cluster = ClusterConfig(nodes=2, gpus_per_node=8)
    mini = preflight(model=model, train=train, cluster=cluster)
    actual = RuntimeReceipt(rank=0, local_compile_regions=())
    bound = mini.explain(model=model, train=train, observed=actual).compilation
    assert bound.local_compile_regions.resolved == () and bound.local_compile_regions.status == "verified"
    assert bound.loss_chunks == train.loss_num_chunks
    hybrid = make_test_model_config(name="qwen3_5/35B-A3B", attn_mask_type="block_causal")
    train = make_test_train_config()
    plan = preflight(model=hybrid, train=train, cluster=cluster)
    receipt = RuntimeReceipt(rank=0, local_compile_regions=("partial_rope", "gated_rmsnorm"))
    info = plan.explain(model=hybrid, train=train, observed=receipt).compilation
    assert info.local_compile_regions.observed == receipt.local_compile_regions
    assert info.local_compile_regions.resolved is None and info.local_compile_regions.status == "pending"
