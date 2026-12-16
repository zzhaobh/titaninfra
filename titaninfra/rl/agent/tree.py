"""Branch-local sampled turns. Parent outputs belong to their original segment only."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Literal

from .trajectory import Segment, sampled_prefix_length, segments

if TYPE_CHECKING:
    from titaninfra.rl.types import Turn


@dataclass(frozen=True, slots=True)
class Branch:
    """Only new turns, including full sampled prompts. EXTEND runs are CLEAN."""

    branch_id: str
    parent_segment_id: str | None
    turns: tuple[Turn, ...]
    weight: float = 1.0
    mode: Literal['CLEAN', 'FORK', 'REALIGN'] | None = None
    segments: tuple[Segment, ...] = field(init=False)

    def __post_init__(self):
        if self.mode is None:
            object.__setattr__(self, 'mode', 'CLEAN' if self.parent_segment_id is None else 'FORK')
        if not self.branch_id or not self.turns or self.mode not in ('CLEAN', 'FORK', 'REALIGN'):
            raise ValueError('invalid branch identity, turns or mode')
        if self.mode == 'CLEAN' and self.parent_segment_id is not None:
            raise ValueError('CLEAN continuations belong in the same branch')
        if self.mode == 'FORK' and self.parent_segment_id is None:
            raise ValueError('FORK requires a parent')
        if type(self.weight) not in (float, int) or not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError('invalid branch weight')
        object.__setattr__(self, 'turns', tuple(self.turns))
        first, *rest = segments(self.turns)
        first = replace(first, parent_segment_id=self.parent_segment_id)
        object.__setattr__(self, 'segments', (first, *rest))


@dataclass(frozen=True, slots=True)
class TrainingDocument:
    rollout_id: str
    branch_id: str
    segment: Segment
    turns: tuple[Turn, ...]
    weight: float
    token_ids: tuple[int, ...]
    loss_mask: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class TrajectoryTree:
    branches: tuple[Branch, ...]
    max_realign_tokens: int = 0
    rollout_id: str = field(init=False)
    _cuts: tuple[tuple[str, int], ...] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, 'branches', tuple(self.branches))
        if type(self.max_realign_tokens) is not int or self.max_realign_tokens < 0:
            raise ValueError('invalid REALIGN budget')
        if len({b.branch_id for b in self.branches}) != len(self.branches):
            raise ValueError('duplicate branch id')
        requests = [t.completion.request_id for b in self.branches for t in b.turns]
        if len(set(requests)) != len(requests):
            raise ValueError('duplicate assistant output ownership')
        nodes = {s.segment_id: (b, s) for b in self.branches for s in b.segments}
        parents = Counter(s.parent_segment_id for _, s in nodes.values())
        graph = TopologicalSorter()
        for key, (_, segment) in nodes.items():
            parent = segment.parent_segment_id
            if parent is not None and parent not in nodes:
                raise ValueError('missing parent segment')
            graph.add(key, *(() if parent is None else (parent,)))
        try:
            graph.prepare()
        except CycleError as exc:
            raise ValueError('trajectory cycle') from exc
        if parents[None] != 1:
            raise ValueError('ambiguous prefix ownership: expected one root')
        ids = {t.completion.rollout_id for b in self.branches for t in b.turns if t.completion.rollout_id}
        if len(ids) > 1:
            raise ValueError('ambiguous rollout identity')
        root = next(b for b in self.branches if b.parent_segment_id is None)
        object.__setattr__(self, 'rollout_id', next(iter(ids), root.turns[0].completion.request_id))
        cuts = []
        for branch in self.branches:
            parent = branch.parent_segment_id
            if branch.mode == 'REALIGN' and (parent is None or not self.max_realign_tokens):
                raise ValueError('REALIGN requires a parent and explicit token budget')
            first = branch.turns[0]
            if parent is None:
                if first.bridge_action is not None or first.prompt_prefix_len not in (None, 0):
                    raise ValueError('unexpected bridge at tree root')
                continue
            owner, segment = nodes[parent]
            old = owner.turns[segment.turn_end - 1]
            cut = sampled_prefix_length(old, first.prompt_token_ids)
            if first.bridge_action == 'extend':
                if cut != len(old.prompt_token_ids) + len(old.completion.token_ids) or first.prompt_prefix_len != cut:
                    raise ValueError('invalid EXTEND prefix at branch boundary')
            elif first.bridge_action is not None or first.prompt_prefix_len not in (None, 0):
                raise ValueError('unexpected bridge at branch boundary')
            if not cut:
                raise ValueError('branch must share a prefix with its parent')
            if branch.mode != 'REALIGN':
                continue
            if parents[parent] != 1:
                raise ValueError('ambiguous REALIGN of shared parent')
            removed = len(old.prompt_token_ids) + len(old.completion.token_ids) - cut
            if cut < len(old.prompt_token_ids) or not 0 < removed <= self.max_realign_tokens:
                raise ValueError('REALIGN must replace a bounded suffix of the last completion')
            cuts.append((parent, cut))
        object.__setattr__(self, '_cuts', tuple(cuts))


def iter_training_documents(tree: TrajectoryTree, *, dedup_shared_prefix: bool = True) -> Iterator[TrainingDocument]:
    """Emit unshifted masks. Independent draws with equal token values remain independent."""
    if not dedup_shared_prefix and any(n > 1 for n in Counter(
        s.parent_segment_id for b in tree.branches for s in b.segments
    ).values()):
        raise ValueError('duplicate ancestor gradients require explicit per-path weights')
    cuts = dict(tree._cuts)
    for branch in tree.branches:
        for segment in branch.segments:
            turns = branch.turns[segment.turn_start:segment.turn_end]
            last = turns[-1]
            tokens = last.prompt_token_ids + last.completion.token_ids
            mask = [False] * len(tokens)
            for turn, (start, end) in zip(turns, segment.completion_spans, strict=True):
                if turn.completion.provenance != 'behavior':
                    continue
                stop = min(end, cuts.get(segment.segment_id, end))
                mask[start:stop] = [True] * (stop - start)
            yield TrainingDocument(
                tree.rollout_id, branch.branch_id, segment, turns, branch.weight, tokens, tuple(mask)
            )
