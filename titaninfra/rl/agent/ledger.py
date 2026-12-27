"""Run-scoped SQLite journal. A turn claim precedes any environment side effect."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

import msgspec
from msgspec.msgpack import decode, encode

from titaninfra.config import PartialRolloutConfig
from titaninfra.data.schema import Block
from titaninfra.data.sft.history import HistoryWindow
from titaninfra.rl.agent.compaction import CompactionEvent
from titaninfra.rl.agent.policy_compactor import PolicyCompactionReceipt
from titaninfra.rl.agent.trajectory import HistoryRewriteProof
from titaninfra.rl.agent.tree import Branch, TrajectoryTree
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, RubricOutput, TreeRollout, Turn


def _event(data):
    if not data:
        return None
    receipt = data.pop('policy_receipt')
    if receipt:
        receipt['completion'] = Completion(**receipt['completion'])
        receipt = PolicyCompactionReceipt(**{k: tuple(v) if isinstance(v, list) else v for k, v in receipt.items()})
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    return CompactionEvent(policy_receipt=receipt, **fields)


def _history_rewrite(data):
    if not data:
        return None
    fields = dict(data)
    fields['before_tokens'] = tuple(fields['before_tokens'])
    fields['after_tokens'] = tuple(fields['after_tokens'])
    fields['changed_span'] = tuple(tuple(span) for span in fields['changed_span'])
    fields['policy_json'] = bytes(fields['policy_json'])
    return HistoryRewriteProof(**fields)


def _turn(blob):
    data = decode(blob)
    data['completion'] = Completion(**data['completion'])
    data['compaction_event'] = _event(data['compaction_event'])
    data['history_rewrite'] = _history_rewrite(data.get('history_rewrite'))
    return Turn(**data)


class TurnLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, identity TEXT)')
            db.execute('INSERT OR IGNORE INTO run VALUES (1, ?)', (uuid4().hex,))
            self.identity = db.execute('SELECT identity FROM run').fetchone()[0]
            db.execute('''CREATE TABLE IF NOT EXISTS episodes (
                session_id TEXT PRIMARY KEY, sample_id TEXT, version INTEGER,
                outcome TEXT, reward BLOB, boundary BLOB, tree BLOB)''')
            db.execute('''CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT, turn_id INTEGER, status TEXT, idempotency_key TEXT UNIQUE,
                policy_version INTEGER, spans BLOB, prompt_tokens INTEGER, completion_tokens INTEGER,
                branch_id TEXT, compaction INTEGER, record BLOB, reason TEXT,
                PRIMARY KEY(session_id, turn_id))''')

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            yield db

    @classmethod
    def resume(cls, path, checkpoint):
        """Called once before workers receive requests, never on ordinary worker opens."""
        expected = checkpoint.get('turn_ledger')
        if not path or (expected and not Path(path).is_file()):
            raise ValueError('missing checkpoint turn ledger')
        ledger = cls(path)
        if expected != ledger.identity and (expected is not None or checkpoint['policy_version']):
            raise ValueError('checkpoint turn ledger identity mismatch')
        with ledger._transaction() as db:
            db.execute("UPDATE episodes SET outcome=? WHERE session_id IN "
                       "(SELECT session_id FROM turns WHERE status='in_flight')", (RolloutStatus.ERROR_INFRA.value,))
            db.execute("UPDATE turns SET status='excluded', reason='interrupted' WHERE status='in_flight'")
        return ledger

    def counts(self):
        with self._transaction() as db:
            counts = dict(db.execute('SELECT status, count(*) FROM turns GROUP BY status'))
            return {s: counts.get(s, 0) for s in ('pending', 'in_flight', 'completed', 'excluded')}

    def plan(self, session, sample_id, version, *, latest_only=False):
        if not session:
            raise ValueError('missing session id')
        with self._transaction() as db:
            db.execute('INSERT OR IGNORE INTO episodes(session_id,sample_id,version) VALUES (?,?,?)',
                       (session, sample_id, version))
            if db.execute('SELECT sample_id FROM episodes WHERE session_id=?', (session,)).fetchone() != (sample_id,):
                raise ValueError('session sample mismatch')
            db.execute("INSERT OR IGNORE INTO turns(session_id,turn_id,status,policy_version,branch_id) "
                       "VALUES (?,0,'pending',?,'root')", (session, version))

            if latest_only:
                db.execute("UPDATE episodes SET version=? WHERE session_id=? AND version<? AND outcome IS NULL "
                           "AND session_id IN (SELECT session_id FROM turns WHERE status='pending')",
                           (version, session, version))
                db.execute("UPDATE turns SET policy_version=? WHERE session_id=? AND status='pending' "
                           "AND policy_version<?", (version, session, version))

    def claim(self, session, index, key):
        if not isinstance(key, str) or not key.strip():
            raise ValueError('explicit idempotency key required')
        with self._transaction() as db:
            try:
                changed = db.execute("UPDATE turns SET status='in_flight', idempotency_key=? "
                                     "WHERE session_id=? AND turn_id=? AND status='pending'", (key, session, index))
            except sqlite3.IntegrityError as exc:
                raise ValueError('duplicate idempotency key') from exc
            if not changed.rowcount:
                raise ValueError('turn is not pending')

    def exclude(self, session, reason, status=RolloutStatus.ERROR_INFRA):
        with self._transaction() as db:
            changed = db.execute("UPDATE turns SET status='excluded', reason=? WHERE session_id=? "
                                 "AND status IN ('pending','in_flight')", (reason, session))
            if changed.rowcount:
                db.execute('UPDATE episodes SET outcome=? WHERE session_id=?', (status.value, session))

    @staticmethod
    def _complete(db, session, turn, branch):
        c = turn.completion
        if c.routed_experts is not None:
            raise ValueError('turn ledger does not support routed experts')
        spans = c.weight_version_spans or ((0, len(c.token_ids), c.policy_version),)
        row = db.execute("UPDATE turns SET status='completed', policy_version=?, spans=?, prompt_tokens=?, "
                         "completion_tokens=?, branch_id=?, compaction=?, record=? WHERE session_id=? "
                         "AND idempotency_key=? AND status='in_flight' RETURNING turn_id",
                         (c.policy_version, encode(spans), len(turn.prompt_token_ids), len(c.token_ids), branch,
                          turn.compaction_event is not None, encode(turn), session, c.request_id)).fetchone()
        if not row:
            raise ValueError('missing matching turn claim')
        return row[0]

    def commit(self, session, turn, *, status=None, reward=None, boundary=None):
        if (status is None) == (boundary is None) or (status and not status.is_trainable):
            raise ValueError('expected a continuation boundary or trainable outcome')
        with self._transaction() as db:
            index = self._complete(db, session, turn, 'root')
            if boundary is not None:
                db.execute("INSERT INTO turns(session_id,turn_id,status,policy_version,branch_id) "
                           "SELECT session_id,?,'pending',version,'root' FROM episodes WHERE session_id=?",
                           (index + 1, session))
            db.execute('UPDATE episodes SET outcome=?, reward=?, boundary=? WHERE session_id=?',
                       (status and status.value, encode(reward), encode(boundary), session))

    def record_tree(self, session, rollout: TreeRollout):
        if not rollout.status.is_trainable:
            raise ValueError('tree must be trainable')
        branches = []
        with self._transaction() as db:
            index = 0
            for b in rollout.tree.branches:
                branches.append((b.branch_id, b.parent_segment_id, len(b.turns), b.weight, b.mode))
                for turn in b.turns:
                    db.execute("INSERT INTO turns(session_id,turn_id,status,idempotency_key) "
                               "VALUES (?,?,'in_flight',?)",
                               (session, index, turn.completion.request_id))
                    self._complete(db, session, turn, b.branch_id)
                    index += 1
            db.execute('INSERT INTO episodes VALUES (?,?,?,?,?,NULL,?)',
                       (session, rollout.sample_id, rollout.policy_version, rollout.status.value,
                        encode(rollout.reward), encode((branches, rollout.tree.max_realign_tokens,
                                                        rollout.partial_rollout.model_dump()))))

    def read(self, session):
        with self._transaction() as db:
            sample, version, outcome, reward, boundary, tree = db.execute(
                'SELECT sample_id,version,outcome,reward,boundary,tree FROM episodes WHERE session_id=?',
                (session,)).fetchone()
            turns = tuple(_turn(blob) for blob, in db.execute(
                "SELECT record FROM turns WHERE session_id=? AND status='completed' ORDER BY turn_id", (session,)))
        if not outcome:
            data = decode(boundary) if boundary else None
            if data:
                data['event'] = _event(data['event'])
                data['history_rewrite'] = _history_rewrite(data.get('history_rewrite'))
                data['history'] = msgspec.convert(data['history'], type=HistoryWindow | None)
                for message in data['messages']:
                    if 'blocks' in message:
                        message['blocks'] = msgspec.convert(message['blocks'], type=list[Block])
            return None, turns, data, version
        score = decode(reward) if reward else None
        score = RubricOutput(**score) if score else None
        if tree:
            specs, budget, partial = decode(tree)
            iterator = iter(turns)
            branches = tuple(Branch(name, parent, tuple(next(iterator) for _ in range(n)), weight, mode)
                             for name, parent, n, weight, mode in specs)
            result = TreeRollout.from_tree(sample, version, outcome, TrajectoryTree(branches, budget), score,
                                           partial_rollout=PartialRolloutConfig(**partial))
        else:
            result = Rollout(sample, version, outcome, turns, score)
        return result, turns, None, version

    def load(self, session):
        return self.read(session)[0]
