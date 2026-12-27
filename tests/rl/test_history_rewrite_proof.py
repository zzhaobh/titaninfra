import sqlite3
from contextlib import closing
from dataclasses import replace

import msgspec
import pytest

from titaninfra.data.schema import HistoryPolicy
from titaninfra.rl.agent.ledger import TurnLedger
from titaninfra.rl.agent.trajectory import HistoryRewriteProof
from titaninfra.rl.types import BridgeAction, Completion, Turn


@pytest.mark.parametrize(
    "snapshot",
    [
        b'{"keep_last_n":0}',
        b'{"keep_last_n":1,"insert_summary":true}',
        b'{"per_type":{"tool":{"action":"drop"}}}',
        b'{"per_type":{"text":{"action":"keep","summary_template":"unused"}}}',
        b'{"per_type":{"text":{"action":"drop","unknown":true}}}',
        b'{"unknown":true}',
        b'null',
    ],
)
def test_history_rewrite_rejects_invalid_policy_snapshots(snapshot):
    proof = HistoryRewriteProof.create(
        before_tokens=(1, 2), after_tokens=(1, 3), policy=HistoryPolicy(keep_last_n=1),
    )
    with pytest.raises(ValueError, match="requires a valid HistoryPolicy snapshot"):
        replace(proof, policy_json=snapshot)


def test_history_rewrite_pending_resume_revalidates_policy_snapshot(tmp_path):
    path = tmp_path / "turns.sqlite"
    ledger = TurnLedger(path)
    parent = Turn(
        Completion((2,), (-0.5,), "stop", 1, {"role": "assistant", "content": "answer"}, "parent"),
        prompt_token_ids=(1,),
        query_start=0,
    )
    proof = HistoryRewriteProof.create(
        before_tokens=(1, 2),
        after_tokens=(1, 3),
        policy=HistoryPolicy(keep_last_n=1),
    )
    ledger.plan("session", "sample", 1)
    ledger.claim("session", 0, "parent")
    ledger.commit(
        "session",
        parent,
        boundary=dict(
            messages=[{"role": "user", "content": "next"}], starts=[0], prompt_ids=[1, 3], images=(),
            query_start=1, prefix_len=0, bridge_action=BridgeAction.FULL_RENDER.value, history=None,
            event=None, history_rewrite=proof, epoch=0, salt=None,
        ),
    )
    checkpoint = {"turn_ledger": ledger.identity, "policy_version": 1}
    saved_proof = TurnLedger.resume(path, checkpoint).read("session")[2]["history_rewrite"]
    assert saved_proof == proof

    with closing(sqlite3.connect(path)) as db, db:
        (stored,) = db.execute("SELECT boundary FROM episodes WHERE session_id=?", ("session",)).fetchone()
        boundary = msgspec.msgpack.decode(stored)
        boundary["history_rewrite"]["policy_json"] = b'{"keep_last_n":0}'
        db.execute(
            "UPDATE episodes SET boundary=? WHERE session_id=?",
            (msgspec.msgpack.encode(boundary), "session"),
        )

    resumed = TurnLedger.resume(path, checkpoint)
    with pytest.raises(ValueError, match="requires a valid HistoryPolicy snapshot"):
        resumed.read("session")
