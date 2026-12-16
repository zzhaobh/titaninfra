from dataclasses import replace

import numpy as np
import pytest

from titaninfra.rl.agent.compaction import CompactionEvent
from titaninfra.rl.agent.config import PartialRolloutConfig
from titaninfra.rl.agent.tree import Branch, TrajectoryTree
from titaninfra.rl.training import rollout_to_training_documents
from titaninfra.rl.types import BridgeAction, Completion, RolloutStatus, Turn


def turn(name, prompt, tokens, version=2):
    return Turn(Completion(tokens, (-0.25,) * len(tokens), 'stop', version,
                           {'role': 'assistant', 'content': ''}, name), prompt)


def test_persisted_fork_realign_and_version_masks(tmp_path):
    from titaninfra.rl.agent.ledger import TurnLedger
    from titaninfra.rl.types import TreeRollout

    old = turn('old', (1,), (2,), 1)
    new = replace(turn('new', (1, 2, 3), (4, 5)), bridge_action=BridgeAction.EXTEND, prompt_prefix_len=2)
    root = Branch('root', None, (old, new), weight=0.25)
    a = Branch('a', 'old:seg-0', (turn('a', (1, 2, 3, 4, 5), (6, 7)),), weight=0.5)
    b = Branch('b', 'old:seg-0', (turn('b', (1, 2, 3, 4, 5), (8,)),))
    c = Branch('c', 'a:seg-0', (turn('c', (1, 2, 3, 4, 5, 6, 9), (10,)),), mode='REALIGN')
    tree = TrajectoryTree((root, a, b, c), max_realign_tokens=1)
    rollout = TreeRollout.from_tree('sample', 2, RolloutStatus.COMPLETED, tree)
    kwargs = dict(group_index=3, rollout_index=4)
    with pytest.raises(ValueError, match='mixed'):
        rollout_to_training_documents(rollout, 2, **kwargs)
    rollout = replace(rollout, partial_rollout=PartialRolloutConfig(mixed_version_policy='latest_only'))
    docs = rollout_to_training_documents(rollout, 2, **kwargs)
    assert [d.token_ids[d.loss_mask].tolist() for d in docs] == [[4, 5], [6], [8], [10]]
    assert [d.advantage.sum() for d in docs] == [1, 1, 2, 2]
    assert [d.rollout_id.turn_id for d in docs] == [0, 1, 2, 3]
    path = tmp_path / 'ledger.db'
    ledger = TurnLedger(path)
    ledger.record_tree('episode', rollout)
    restored = TurnLedger.resume(path, {'turn_ledger': ledger.identity, 'policy_version': 2}).load('episode')
    assert restored == rollout
    for x, y in zip(docs, rollout_to_training_documents(restored, 2, **kwargs), strict=True):
        assert x.rollout_id == y.rollout_id
        for field in ('token_ids', 'loss_mask', 'logprobs', 'advantage'):
            np.testing.assert_array_equal(getattr(x, field), getattr(y, field))
        assert not y.logprobs[~y.loss_mask].any() and not y.advantage[~y.loss_mask].any()


def test_tree_compaction_rejects_cache_hits_and_infra(tmp_path):
    from titaninfra.rl.agent.ledger import TurnLedger
    from titaninfra.rl.types import TreeRollout

    event = CompactionEvent((1, 2, 3, 4), 4, 2, (1, 3), (4,))
    first = turn('first', (1,), (2,))
    child = replace(turn('child', event.after_tokens, (5,)), bridge_action=BridgeAction.FULL_RENDER,
                    prompt_prefix_len=0, compaction_event=event)

    def make(cached):
        second = replace(child, completion=replace(child.completion, cached_tokens=cached, cache_salt='new'))
        tree = TrajectoryTree((Branch('root', None, (first, second)),))
        return TreeRollout.from_tree('sample', 2, RolloutStatus.COMPLETED, tree)

    def pack(rollout):
        return rollout_to_training_documents(rollout, 1, group_index=0, rollout_index=0)

    ledger = TurnLedger(tmp_path / 'ledger.db')
    ledger.record_tree('episode', make(0))
    docs = pack(ledger.load('episode'))
    assert [d.token_ids.tolist() for d in docs] == [[1, 2], [1, 4, 5]]
    with pytest.raises(ValueError, match='cache'):
        pack(make(1))
    with pytest.raises(ValueError, match='trainable'):
        pack(replace(make(0), status=RolloutStatus.ERROR_INFRA))
