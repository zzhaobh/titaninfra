import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.config import MessageRolloutConfig
from titaninfra.rl.environments.message import LocalToolEnv, run_message_rollout
from titaninfra.rl.types import BridgeAction, Completion, RolloutStatus, Sample, Turn


def test_atomic_claim_and_joint_resume(tmp_path):
    from titaninfra.rl.agent.ledger import TurnLedger

    path = tmp_path / 'run.db'
    ledger = TurnLedger(path)
    identity = ledger.identity
    for name in ('lost', 'ready', 'done', 'failed'):
        ledger.plan(name, 'sample', 1)
    with pytest.raises(ValueError, match='key'):
        ledger.claim('ready', 0, '')
    ledger.claim('lost', 0, 'action')
    with pytest.raises(ValueError, match='key'):
        TurnLedger(path).claim('ready', 0, 'action')
    ledger.claim('done', 0, 'ok')
    turn = Turn(Completion((3,), (-0.5,), 'stop', 1, {'role': 'assistant', 'content': '3'}, 'ok'), (1, 2))
    ledger.commit('done', turn, status=RolloutStatus.COMPLETED)
    ledger.claim('failed', 0, 'bad')
    ledger.exclude('failed', 'infra')
    assert ledger.counts() == dict(completed=1, excluded=1, pending=1, in_flight=1)
    with pytest.raises(ValueError, match='identity'):
        TurnLedger.resume(path, {'turn_ledger': 'other', 'policy_version': 1})
    resumed = TurnLedger.resume(path, {'turn_ledger': identity, 'policy_version': 1})
    assert resumed.counts() == dict(completed=1, excluded=2, pending=1, in_flight=0)
    with pytest.raises(ValueError, match='pending'):
        resumed.claim('done', 0, 'new')
    with pytest.raises(ValueError, match='pending'):
        resumed.claim('lost', 0, 'new')
    assert resumed.load('done').turns == (turn,)
    assert resumed.load('lost').reward is None


@pytest.mark.parametrize('resume_version', [1, 2])
def test_runner_restart_no_side_effect_replay(tmp_path, monkeypatch, resume_version):
    from titaninfra.rl.agent.ledger import TurnLedger

    path = tmp_path / 'run.db'
    ledger = TurnLedger(path)
    sample = Sample('sample', ({'role': 'user', 'content': 'go'},))
    calls = []
    scores = []
    generated = []
    version = 1

    async def generate(request, prompt):
        generated.append(request)
        text = '{"name":"write","arguments":{}}' if len(prompt) == 1 else 'done'
        return Completion((2,), (-0.1,), 'stop', version, {'role': 'assistant', 'content': text}, request)

    renderer = SimpleNamespace(
        parse_completion=lambda *_: SimpleNamespace(content='{"name":"write","arguments":{}}'),
        bridge=lambda *a, **kw: SimpleNamespace(action=BridgeAction.EXTEND, prefix_len=2,
                                                prompt=SimpleNamespace(token_ids=(1, 2, 4))),
    )

    def run(session='episode', tool=lambda _: calls.append(1) or 'ok'):
        return asyncio.run(run_message_rollout(
            sample, environment=LocalToolEnv('write', tool), renderer=renderer,
            generate_ids_fn=generate, reward_fn=lambda *_: scores.append(1) or 1,
            request_id_prefix=session, policy_version=version, prompt_token_ids=(1,),
            config=MessageRolloutConfig(turn_ledger=str(path), partial_rollout={'mixed_version_policy': 'latest_only'}),
        ))

    original = TurnLedger.claim

    def crash(self, session, index, key):
        if index == 1:
            raise SystemExit
        original(self, session, index, key)

    with monkeypatch.context() as m:
        m.setattr(TurnLedger, 'claim', crash)
        with pytest.raises(SystemExit):
            run()
    assert ledger.counts() == dict(completed=1, excluded=0, pending=1, in_flight=0)
    version = resume_version
    TurnLedger.resume(path, {'turn_ledger': ledger.identity, 'policy_version': version})
    result = run()
    assert [t.completion.policy_version for t in result.turns] == [1, version]
    assert result.status == RolloutStatus.COMPLETED and len(result.turns) == 2
    assert run() == result
    assert generated == ['episode-turn-0', 'episode-turn-1'] and calls == scores == [1]

    def fail(_):
        calls.append(2)
        raise RuntimeError('network')

    assert run('broken', fail).reward is None
    assert run('broken').status == RolloutStatus.ERROR_INFRA
    assert calls == [1, 2] and scores == [1]


def test_barrier_identity_and_interrupted_effect(tmp_path):
    from titaninfra.rl.agent.ledger import TurnLedger
    from titaninfra.rl.scheduling.controller import SyncController

    saved = {}

    async def save(state, **kwargs):
        saved.update(state)

    path = tmp_path / 'run.db'
    ledger = TurnLedger(path)
    totals = dict(accepted=2, excluded=0, pending=0)
    state = dict(policy_version=1, data_cursor=1, step_serial=1, totals=totals, turn_ledger=ledger.identity)
    controller = SyncController(None, SimpleNamespace(save_checkpoint=save), None, None, initial_state=state)
    asyncio.run(controller._save_barrier(version=1, data_cursor=1, totals=totals, optimizer_updated=True))
    assert saved['turn_ledger'] == ledger.identity
    ledger.plan('g2-0-s0', 'sample', 1)
    ledger.claim('g2-0-s0', 0, 'g2-0-s0-turn-0')
    restored = TurnLedger.resume(path, saved)
    assert restored.counts()['excluded'] == 1
    assert saved['totals'] == totals
    result = asyncio.run(run_message_rollout(
        Sample('sample', ({'role': 'user', 'content': 'go'},)),
        environment=LocalToolEnv('write', lambda _: pytest.fail('tool replay')),
        renderer=None, generate_ids_fn=lambda *_: pytest.fail('generation replay'),
        reward_fn=lambda *_: pytest.fail('infrastructure reward'),
        request_id_prefix='g2-0-s0', policy_version=1, config=MessageRolloutConfig(turn_ledger=str(path)),
    ))
    assert result.status is RolloutStatus.ERROR_INFRA and result.reward is None
