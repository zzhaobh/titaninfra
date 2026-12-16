import pytest

from titaninfra.rl.agent.tree import Branch, TrajectoryTree, iter_training_documents
from titaninfra.rl.types import BridgeAction, Completion, Turn


def turn(name, prompt=(1,), output=(2, 3), prefix=None):
    c = Completion(output, (-0.1,) * len(output), 'stop', 1, {'role': 'assistant', 'content': ''}, name)
    return Turn(c, prompt, prefix, BridgeAction.EXTEND if prefix is not None else None)


def test_clean_single_document():
    branch = Branch('a', None, (turn('a'), turn('b', (1, 2, 3, 4), (5,), 3)))
    doc, = iter_training_documents(TrajectoryTree((branch,)))
    assert doc.token_ids == (1, 2, 3, 4, 5)
    assert doc.loss_mask == (False, True, True, False, True)
    assert doc.weight == 1.0
    with pytest.raises(ValueError, match='EXTEND'):
        Branch('a', None, (turn('a'), turn('b', (1, 2, 7), prefix=3)))


def test_fork_ownership_independent_of_input_order():
    root = Branch('r', None, (turn('r'),), weight=0.25)
    a = Branch('a', 'r:seg-0', (turn('a', (1, 2, 3, 4), (5,)),), weight=0.75)
    b = Branch('b', 'r:seg-0', (turn('b', (1, 2, 3, 6), (7,)),))
    rewrite = Branch('c', 'b:seg-0', (turn('c', (1, 9), (8,)),))
    tree = TrajectoryTree((b, rewrite, a, root))
    docs = {doc.branch_id: doc for doc in iter_training_documents(tree)}
    assert docs['a'].weight == 0.75 and docs['r'].weight == 0.25
    assert docs['a'].loss_mask == docs['b'].loss_mask == (False,) * 4 + (True,)
    assert docs['c'].loss_mask == (False, False, True)
    assert sum(sum(d.loss_mask) for d in docs.values()) == 5
    with pytest.raises(ValueError, match='duplicate'):
        list(iter_training_documents(tree, dedup_shared_prefix=False))


def test_realign_is_bounded_and_explicit():
    root = Branch('r', None, (turn('r'),))
    child = Branch('b', 'r:seg-0', (turn('b', (1, 2, 8), (9,)),), mode='REALIGN')
    with pytest.raises(ValueError, match='REALIGN'):
        TrajectoryTree((root, child))
    docs = list(iter_training_documents(TrajectoryTree((root, child), max_realign_tokens=1)))
    assert docs[0].loss_mask == (False, True, False)
    assert docs[1].loss_mask == (False, False, False, True)
    long = Branch('b', 'r:seg-0', (turn('b', (1, 8)),), mode='REALIGN')
    with pytest.raises(ValueError, match='REALIGN'):
        TrajectoryTree((root, long), max_realign_tokens=1)
    with pytest.raises(ValueError, match='ambiguous'):
        TrajectoryTree((root, child, Branch('s', 'r:seg-0', (turn('s'),))), max_realign_tokens=1)


def test_invalid_graph():
    a = Branch('a', 'b:seg-0', (turn('a'),))
    with pytest.raises(ValueError, match='parent'):
        TrajectoryTree((a,))
    with pytest.raises(ValueError, match='cycle'):
        TrajectoryTree((a, Branch('b', 'a:seg-0', (turn('b'),))))
    with pytest.raises(ValueError, match='duplicate'):
        TrajectoryTree((Branch('root', None, (turn('r'),)), a, Branch('b', 'r:seg-0', (turn('a'),))))
    with pytest.raises(ValueError, match='weight'):
        Branch('a', None, (turn('a'),), weight=float('nan'))


def test_compaction_preserves_identity_and_masks_rendered_tokens():
    from dataclasses import replace

    from titaninfra.rl.agent.compaction import CompactionEvent

    event = CompactionEvent((1, 2, 3, 4, 5), 5, 3, (1, 4), (5,), (99,))
    first = turn('a')
    first = replace(first, completion=replace(first.completion, provenance='rendered', rollout_id='episode'))
    child = replace(turn('b', event.after_tokens), prompt_prefix_len=0,
                    bridge_action=BridgeAction.FULL_RENDER, compaction_event=event)
    tree = TrajectoryTree((Branch('root', None, (first, child)),))
    old, new = iter_training_documents(tree)
    assert old.rollout_id == new.rollout_id == 'episode'
    assert not any(old.loss_mask)
    assert new.loss_mask == (False, False, False, True, True)
    assert new.segment.parent_segment_id == old.segment.segment_id


def test_fork_rejects_unrelated_prefix():
    with pytest.raises(ValueError, match='prefix'):
        TrajectoryTree((Branch('r', None, (turn('r'),)), Branch('a', 'r:seg-0', (turn('a', (9,)),))))


def test_explicit_clean_disallows_rewrites_and_unverified_extensions():
    root = Branch('r', None, (turn('r'),), mode='CLEAN')
    assert root.mode == 'CLEAN'
    with pytest.raises(ValueError, match='CLEAN'):
        Branch('c', 'r:seg-0', (turn('c', (1, 2, 4)),), mode='CLEAN')
    with pytest.raises(ValueError, match='EXTEND'):
        TrajectoryTree((root, Branch('c', 'r:seg-0', (turn('c', (1, 2, 4), prefix=3),))))
