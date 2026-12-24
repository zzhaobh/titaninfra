from dataclasses import replace

import pytest

from titaninfra.config import BaseCompactionConfig
from titaninfra.config import PartialRolloutConfig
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
