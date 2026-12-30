"""CPU inspection of packed rollout settings, without observing a worker."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _dense, _make_config
from titaninfra.config import ClusterConfig, DrGRPOConfig, GSPOConfig, preflight
from titaninfra.planning.resolution import RuntimeReceipt


def test_rl_execution_uses_admitted_limits_and_keeps_runtime_counts_separate():
    rl = _make_config()
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=3))
    wire = plan.to_json()
    report = plan.explain(rl=rl)
    execution = report.rl_execution
    inputs = plan.require_valid().inputs
    assert execution.rollout_capacity is inputs.rollout_capacity
    assert execution.rollout_capacity.request_limit == rl.resources.max_concurrent_rollouts
    assert execution.nonempty_update_groups is None
    assert execution.loss_reduction == "token_mean"
    assert execution.denominator == "global_eligible_action_tokens"
    assert report.rl_batch.effective_loss_tokens is None
    assert execution.max_num_documents_source == execution.trim_alignment_source == "default"
    assert report.compilation.max_num_documents is report.compilation.trim_alignment is None
    observed = RuntimeReceipt(rank=0, update_step=1, effective_loss_tokens=19)
    traced = plan.explain(rl=rl, observed=observed)
    assert traced.rl_execution == execution and traced.rl_batch.effective_loss_tokens == 19
    assert plan.to_json() == wire


def test_trim_reports_graph_blocker_and_the_recipe_document_cap():
    rl = _make_config().model_copy(
        update={"model": {"attn_mask_type": "block_causal"}, "max_num_documents": 1, "packed_trim_alignment": 128}
    )
    report = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=3)).explain(rl=rl)
    execution, comp = report.rl_execution, report.compilation
    assert execution.max_num_documents_source == execution.trim_alignment_source == "recipe"
    assert execution.attn_mask_type == "block_causal" and not execution.balance_packed_rows
    assert comp.max_num_documents == 1 and comp.trim_alignment == 128
    assert comp.aligned_widths == range(128, 2049, 128)
    assert execution.requested_graph == "auto" and comp.trainer_graph.mode == "off"
    assert "packed_trim_alignment" in comp.trainer_graph.reason
    with pytest.raises(ValueError, match="packed_trim_alignment"):
        rl.model_copy(update={"train": {"accelerator_graph": "all_groups"}})
    disabled = rl.model_copy(update={"train": {"accelerator_graph": "off"}})
    report = preflight(rl=disabled, cluster=ClusterConfig(gpus_per_node=3)).explain(rl=disabled)
    assert report.rl_execution.requested_graph == "off"
    assert report.compilation.trainer_graph.reason == "train.accelerator_graph='off'"


@pytest.mark.parametrize(
    "algorithm,denominator",
    [
        (DrGRPOConfig(num_prompts_per_step=2, group_size=2, token_normalizer=256), 1024),
        (GSPOConfig(num_prompts_per_step=2, group_size=2), "global_nonempty_sequences"),
    ],
)
def test_other_objectives_do_not_use_the_observed_action_count(algorithm, denominator):
    # These objectives require a policy without expert replay.
    rl = _make_config(model=_dense(), algorithm=algorithm)
    plan = preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=3))
    report = plan.explain(rl=rl, observed=RuntimeReceipt(rank=0, update_step=1, effective_loss_tokens=73))
    assert report.rl_batch.effective_loss_tokens == 73
    assert report.rl_execution.loss_reduction == algorithm.loss_reduction
    assert report.rl_execution.denominator == denominator


def test_ordinary_training_has_no_rollout_execution():
    model = make_test_model_config(name="qwen3/8B")
    train = make_test_train_config(data_loading="full_preload")
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2))
    assert plan.explain(model=model, train=train).rl_execution is None
