from dataclasses import replace

import pytest

from titaninfra.config import BaseCompactionConfig, PartialRolloutConfig
from titaninfra.rl.agent.trajectory import version_counts
from titaninfra.rl.types import Completion, Turn


def turn(version):
    return Turn(
        Completion(
            (1, 2),
            (-1.0, -2.0),
            "stop",
            version,
            {"role": "assistant", "content": "x"},
            str(version),
            weight_version_spans=((0, 1, version), (1, 2, version)),
        ),
        (3,),
    )


def test_partial_versions():
    turns = (turn(1), turn(2))
    with pytest.raises(ValueError, match="mixed"):
        version_counts(turns)
    assert version_counts(turns, PartialRolloutConfig(mixed_version_policy="audit")) == {1: 2, 2: 2}


@pytest.mark.parametrize("spans", [((1, 2, 1),), ((0, 1, 1),), ((0, 2, 2),), ((0, 1, 1), (0, 2, 1)), ((False, 2, 1),)])
def test_span_integrity(spans):
    with pytest.raises(ValueError):
        replace(turn(1).completion, weight_version_spans=spans)


@pytest.mark.parametrize("value", [True, 0, 1.0, "1"])
def test_strict_budget(value):
    with pytest.raises(ValueError):
        BaseCompactionConfig(trigger_tokens=value)


def test_summary_receipt_masks_entire_child_prompt():
    from titaninfra.rl.agent.compaction import CompactionEvent
    from titaninfra.rl.training import rollout_to_training_documents
    from titaninfra.rl.types import BridgeAction, Rollout, RolloutStatus

    event = CompactionEvent((3, 1, 2, 4, 5), 5, 3, (1, 4), (5,), (99,))
    child = replace(turn(1), prompt_token_ids=event.after_tokens, prompt_prefix_len=0,
                    bridge_action=BridgeAction.FULL_RENDER, compaction_event=event)
    rollout = Rollout("s", 1, RolloutStatus.COMPLETED, (turn(1), child))
    _, doc = rollout_to_training_documents(rollout, 2.0, group_index=0, rollout_index=0)
    assert doc.token_ids.tolist() == [3, 99, 5, 1, 2]
    assert doc.loss_mask.tolist() == [False, False, False, True, True]
    assert doc.logprobs.tolist() == [0, 0, 0, -1, -2]


def test_history_policy_rewrite_splits_and_masks_historical_prompt_copy():
    from titaninfra.data.schema import HistoryPolicy
    from titaninfra.rl.agent.trajectory import HistoryRewriteProof
    from titaninfra.rl.training import rollout_to_training_documents
    from titaninfra.rl.types import BridgeAction, Rollout, RolloutStatus

    parent = replace(turn(1), prompt_token_ids=(3,), query_start=0)
    child_prompt = (9, 1, 2, 7)
    proof = HistoryRewriteProof.create(
        before_tokens=parent.prompt_token_ids + parent.completion.token_ids,
        after_tokens=child_prompt,
        policy=HistoryPolicy(keep_last_n=1),
    )
    child = replace(
        turn(1),
        prompt_token_ids=child_prompt,
        prompt_prefix_len=0,
        bridge_action=BridgeAction.FULL_RENDER,
        history_rewrite=proof,
        query_start=1,
    )
    rollout = Rollout("s", 1, RolloutStatus.COMPLETED, (parent, child))

    first, rewritten = rollout_to_training_documents(rollout, 2.0, group_index=0, rollout_index=0)

    assert first.token_ids.tolist() == [3, 1, 2]
    assert first.loss_mask.tolist() == [False, True, True]
    assert rewritten.token_ids.tolist() == [9, 1, 2, 7, 1, 2]
    # The rewritten prompt carries historical copies of the old completion.
    # They remain context and the new sampled completion is supervised once.
    assert rewritten.loss_mask.tolist() == [False, False, False, False, True, True]
    assert rewritten.logprobs.tolist() == [0, 0, 0, 0, -1, -2]
    assert rewritten.rollout_id.turn_id == 1


def test_history_policy_rewrite_rejects_missing_or_divergent_proof():
    from dataclasses import replace

    from titaninfra.data.schema import HistoryPolicy
    from titaninfra.rl.agent.trajectory import HistoryRewriteProof
    from titaninfra.rl.types import BridgeAction, Rollout, RolloutStatus

    parent = replace(turn(1), prompt_token_ids=(3,), query_start=0)
    child_prompt = (9, 1, 2, 7)
    proof = HistoryRewriteProof.create(
        before_tokens=parent.prompt_token_ids + parent.completion.token_ids,
        after_tokens=child_prompt,
        policy=HistoryPolicy(keep_last_n=1),
    )
    child = replace(
        turn(1), prompt_token_ids=child_prompt, prompt_prefix_len=0,
        bridge_action=BridgeAction.FULL_RENDER, query_start=1,
    )
    with pytest.raises(ValueError, match="history rewrite proof"):
        _ = Rollout("s", 1, RolloutStatus.COMPLETED, (parent, child)).segments

    with pytest.raises(ValueError, match="changed_span"):
        replace(proof, changed_span=((1, 3), (1, 4)))
    forged = proof
    child = replace(child, history_rewrite=forged)
    with pytest.raises(ValueError, match="after_tokens"):
        forged = HistoryRewriteProof.create(
            before_tokens=proof.before_tokens,
            after_tokens=(9, 1, 2, 8),
            policy=HistoryPolicy(keep_last_n=1),
        )
        child = replace(child, history_rewrite=forged)
        _ = Rollout("s", 1, RolloutStatus.COMPLETED, (parent, child)).segments
