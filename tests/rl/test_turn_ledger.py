import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.config import MessageRolloutConfig
from titaninfra.rl.environments.message import EnvInit, EnvStep, LocalToolEnv, run_message_rollout
from titaninfra.rl.types import BridgeAction, Completion, RolloutStatus, RubricOutput, Sample, Turn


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


def test_turn_ledger_roundtrips_explicit_false_success(tmp_path):
    from titaninfra.rl.agent.ledger import TurnLedger

    ledger = TurnLedger(tmp_path / 'success.db')
    turn = Turn(
        Completion((3,), (-0.5,), 'stop', 1, {'role': 'assistant', 'content': 'partial'}, 'success-turn'),
        (1, 2),
    )
    ledger.plan('success', 'sample', 1)
    ledger.claim('success', 0, 'success-turn')
    ledger.commit(
        'success',
        turn,
        status=RolloutStatus.COMPLETED,
        reward=RubricOutput(reward=0.25, breakdown={'solved': True}, success=False),
    )

    restored = ledger.load('success')

    assert restored.reward == RubricOutput(reward=0.25, breakdown={'solved': True}, success=False)


def test_turn_ledger_roundtrips_history_rewrite_and_pending_boundary(tmp_path):
    from titaninfra.data.schema import HistoryPolicy
    from titaninfra.rl.agent.ledger import TurnLedger
    from titaninfra.rl.agent.trajectory import HistoryRewriteProof

    ledger = TurnLedger(tmp_path / 'rewrite.db')
    proof = HistoryRewriteProof.create(
        before_tokens=(1, 2, 3), after_tokens=(1, 9, 3), policy=HistoryPolicy(keep_last_n=1),
    )
    turn = Turn(
        Completion((4,), (-0.5,), 'stop', 1, {'role': 'assistant', 'content': 'answer'}, 'rewrite-turn'),
        prompt_token_ids=(1, 2, 3),
        history_rewrite=proof,
    )
    ledger.plan('rewrite', 'sample', 1)
    ledger.claim('rewrite', 0, 'rewrite-turn')
    ledger.commit(
        'rewrite', turn,
        boundary=dict(
            messages=[{'role': 'user', 'content': 'next'}], starts=[0], prompt_ids=[1, 9, 3], images=(),
            query_start=1, prefix_len=0, bridge_action='full_render', history=None, event=None,
            history_rewrite=proof, epoch=1, salt='rewrite-salt',
        ),
    )

    cached, turns, boundary, _ = ledger.read('rewrite')

    assert cached is None
    assert turns[0].history_rewrite == proof
    assert boundary['history_rewrite'] == proof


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



def test_runner_restart_preserves_pending_tool_correction(tmp_path, monkeypatch):
    from titaninfra.rl.agent.ledger import TurnLedger
    from titaninfra.rl.environments.message import ToolCallError

    path = tmp_path / 'correction.db'
    ledger = TurnLedger(path)
    sample = Sample('sample', ({'role': 'user', 'content': 'Compute 2+2'},))
    actions = (
        '{"name":"calc","arguments":{"expression":"2+3"}}',
        '{"name":"calc","arguments":{"expression":"2+2"}}',
        '4',
    )
    calls = []
    generated = []

    def factory():
        def tool(arguments):
            expression = arguments['expression']
            calls.append(expression)
            if expression != '2+2':
                raise ToolCallError('Use the requested expression')
            return '4'
        return tool

    async def generate(request, prompt):
        index = int(request.rsplit('-', 1)[1])
        generated.append(index)
        return Completion((10 + index,), (-0.1,), 'stop', 1,
                          {'role': 'assistant', 'content': actions[index]}, request)

    def bridge(prompt, completion, messages, **kwargs):
        prefix = (*prompt, *completion)
        return SimpleNamespace(action=BridgeAction.EXTEND, prefix_len=len(prefix),
                               prompt=SimpleNamespace(token_ids=(*prefix, 30)))

    renderer = SimpleNamespace(
        parse_completion=lambda tokens, _: SimpleNamespace(content=actions[tokens[0] - 10]),
        bridge=bridge,
    )

    def run():
        return asyncio.run(run_message_rollout(
            sample, environment=LocalToolEnv('calc', tool_factory=factory), renderer=renderer,
            generate_ids_fn=generate, reward_fn=lambda *_: 1,
            request_id_prefix='correction', policy_version=1, prompt_token_ids=(1,),
            config=MessageRolloutConfig(max_turns=3, turn_ledger=str(path)),
        ))

    original_claim = TurnLedger.claim

    def crash_before_correction(self, session, index, key):
        if index == 1:
            raise SystemExit
        original_claim(self, session, index, key)

    with monkeypatch.context() as patch:
        patch.setattr(TurnLedger, 'claim', crash_before_correction)
        with pytest.raises(SystemExit):
            run()
    assert calls == ['2+3'] and generated == [0]
    assert ledger.counts() == dict(completed=1, excluded=0, pending=1, in_flight=0)
    TurnLedger.resume(path, {'turn_ledger': ledger.identity, 'policy_version': 1})

    result = run()
    assert result.status is RolloutStatus.COMPLETED
    assert [turn.completion.message['content'] for turn in result.turns] == list(actions)
    assert [turn.query_start for turn in result.turns] == [0, 0, 0]
    assert run() == result
    assert calls == ['2+3', '2+2'] and generated == [0, 1, 2]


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


@pytest.mark.parametrize('legacy_boundary', [False, True])
def test_restart_preserves_query_start_for_pending_turn(tmp_path, monkeypatch, legacy_boundary):
    from titaninfra.rl.agent.ledger import TurnLedger

    path = tmp_path / 'query-start.db'
    ledger = TurnLedger(path)
    sample = Sample('sample', ({'role': 'user', 'content': 'first query'},))
    version = 1

    class QueryEnv:
        async def init(self, _sample):
            self.n = 0
            return EnvInit(({'role': 'user', 'content': 'first query'},))

        async def resume_turn(self, _sample, _messages, index):
            self.n = index

        async def step(self, _message):
            self.n += 1
            if self.n == 1:
                return EnvStep(({'role': 'user', 'content': 'second query'},), user_query=True)
            if self.n == 2:
                return EnvStep(({'role': 'user', 'content': 'follow-up observation'},), user_query=False)
            return EnvStep(done=True)

        async def close(self):
            pass

    renderer = SimpleNamespace(
        parse_completion=lambda *_: SimpleNamespace(content='answer'),
        bridge=lambda *args, **kwargs: SimpleNamespace(
            action=BridgeAction.EXTEND, prefix_len=1,
            prompt=SimpleNamespace(token_ids=(1, 2, 3)),
        ),
    )

    async def generate(request, prompt):
        return Completion((2,), (-0.1,), 'stop', version, {'role': 'assistant', 'content': 'answer'}, request)

    run = lambda: asyncio.run(run_message_rollout(
        sample, environment=QueryEnv(), renderer=renderer, generate_ids_fn=generate,
        request_id_prefix='query', policy_version=version, prompt_token_ids=(1,),
        config=MessageRolloutConfig(max_turns=3, turn_ledger=str(path)),
    ))
    original = TurnLedger.claim

    def crash_before_third(self, session, index, key):
        if index == 2:
            raise SystemExit
        original(self, session, index, key)

    with monkeypatch.context() as m:
        m.setattr(TurnLedger, 'claim', crash_before_third)
        with pytest.raises(SystemExit):
            run()
    assert [t.query_start for t in ledger.read('query')[1]] == [0, 1]
    if legacy_boundary:
        import sqlite3

        import msgspec

        with sqlite3.connect(path) as db:
            (encoded,) = db.execute('SELECT boundary FROM episodes WHERE session_id=?', ('query',)).fetchone()
            old_boundary = msgspec.msgpack.decode(encoded)
            del old_boundary['query_start']
            db.execute('UPDATE episodes SET boundary=? WHERE session_id=?',
                       (msgspec.msgpack.encode(old_boundary), 'query'))
    TurnLedger.resume(path, {'turn_ledger': ledger.identity, 'policy_version': version})
    result = run()
    assert [t.query_start for t in result.turns] == [0, 1, 1]


def test_restart_preserves_history_rewrite_and_pending_tool_turn(tmp_path, monkeypatch):
    from tests.rl.test_message_env import _make_renderer, _ScriptedGenerateIds
    from titaninfra.data.schema import HistoryAction, HistoryPolicy
    from titaninfra.rl.agent.ledger import TurnLedger

    path = tmp_path / 'history-restart.db'
    ledger = TurnLedger(path)
    renderer, tokenizer = _make_renderer()
    sample = Sample('rewrite-resume', ({'role': 'user', 'content': 'Calculate 2+2.'},))
    policy = HistoryPolicy(per_type={'text': HistoryAction(action='drop')})
    config = MessageRolloutConfig(max_turns=3, history_policy=policy, turn_ledger=str(path))
    generate = _ScriptedGenerateIds(
        tokenizer, [('first answer 4', 'stop'), ('calculate 3+4', 'stop'), ('answer 7', 'stop')],
        policy_version=1,
    )
    tool_calls = []
    actions = []
    restored_messages = []

    class QueryToolEnv:
        async def init(self, env_input):
            assert not actions
            self.index = 0
            return EnvInit(env_input.messages)

        async def resume_turn(self, _sample, messages, index):
            assert len(actions) == index
            self.index = index
            restored_messages.append(messages)

        async def step(self, message):
            actions.append(message['content'])
            self.index += 1
            if self.index == 1:
                return EnvStep(({'role': 'user', 'content': 'Calculate 3+4.'},), user_query=True)
            if self.index == 2:
                tool_calls.append(message['content'])
                return EnvStep(({'role': 'user', 'content': 'Observation: 7'},), user_query=False)
            return EnvStep(done=True)

        async def close(self):
            pass

    def run():
        return asyncio.run(run_message_rollout(
            sample, environment=QueryToolEnv(), renderer=renderer, generate_ids_fn=generate,
            request_id_prefix='rewrite-resume', policy_version=1, config=config,
        ))

    original_claim = TurnLedger.claim

    def interrupt_before(pending_index):
        def claim(self, session, index, key):
            if index == pending_index:
                raise SystemExit
            return original_claim(self, session, index, key)

        with monkeypatch.context() as patch:
            patch.setattr(TurnLedger, 'claim', claim)
            with pytest.raises(SystemExit):
                run()
        TurnLedger.resume(path, {'turn_ledger': ledger.identity, 'policy_version': 1})
        assert ledger.counts() == dict(completed=pending_index, excluded=0, pending=1, in_flight=0)
        cached, turns, boundary, version = ledger.read('rewrite-resume')
        assert cached is None and version == 1
        assert boundary['query_start'] == 1
        return turns, boundary

    (first,), query_boundary = interrupt_before(1)
    proof = query_boundary['history_rewrite']
    assert proof.policy == policy and query_boundary['prefix_len'] == 0
    proof.validate_for(
        (*first.prompt_token_ids, *first.completion.token_ids), tuple(query_boundary['prompt_ids']),
    )
    assert tool_calls == []

    (before, call), tool_boundary = interrupt_before(2)
    assert before == first and [first.query_start, call.query_start] == [0, 1]
    assert call.history_rewrite == proof and call.bridge_action is BridgeAction.FULL_RENDER
    assert call.prompt_token_ids == tuple(query_boundary['prompt_ids'])
    assert call.prompt_prefix_len == 0
    assert tool_boundary['history_rewrite'] is None
    assert tool_boundary['prefix_len'] == len(call.prompt_token_ids) + len(call.completion.token_ids)
    assert tool_boundary['messages'][-1] == {
        'role': 'user', 'content': 'Observation: 7', 'user_query': False,
    }
    assert tool_calls == ['calculate 3+4']

    result = run()
    assert result.status is RolloutStatus.COMPLETED and run() == result
    assert result.turns[:2] == (first, call)
    final = result.turns[-1]
    assert final.query_start == 1 and final.bridge_action is BridgeAction.EXTEND
    assert final.prompt_prefix_len == tool_boundary['prefix_len']
    assert final.prompt_token_ids == tuple(tool_boundary['prompt_ids'])
    assert final.prompt_token_ids[:final.prompt_prefix_len] == (*call.prompt_token_ids, *call.completion.token_ids)
    assert [(segment.turn_start, segment.turn_end) for segment in result.segments] == [(0, 1), (1, 3)]
    assert restored_messages == [tuple(query_boundary['messages']), tuple(tool_boundary['messages'])]
    assert [request for request, _ in generate.calls] == [f'rewrite-resume-turn-{i}' for i in range(3)]
    assert actions == ['first answer 4', 'calculate 3+4', 'answer 7']
    assert tool_calls == ['calculate 3+4']
    visible = renderer.detokenize(final.prompt_token_ids)
    assert 'Calculate 3+4.' in visible and 'Observation: 7' in visible
    assert 'first answer 4' not in visible and 'Calculate 2+2.' not in visible


def test_long_horizon_chain_requires_exact_expression_copy():
    from examples.rl.kimi_long_horizon_agent import CalculatorChain, dataset

    sample = next(dataset())
    requested = sample.metadata['expressions'][0]
    action = requested + '+0'
    env = CalculatorChain()
    asyncio.run(env.init(sample))
    step = asyncio.run(env.step({'role': 'assistant', 'content': action}))
    assert 'rejected' in step.messages[0]['content']


def test_invoice_chain_rejects_numeric_equivalent_123_times_17_plus_zero():
    from examples.rl.kimi_long_horizon_agent import CalculatorChain
    from titaninfra.rl.gym.tools import calculator

    requested = '123*17'
    action = '123*17+0'
    assert calculator({'expression': requested}) == calculator({'expression': action})
    sample = Sample(
        'invoice-exact-copy', ({'role': 'user', 'content': f'CALL 1: {requested}'},),
        {'expressions': [requested, '2091+91', '2182-37'], 'final': '*2+29', 'answer': '4367'},
    )
    env = CalculatorChain()
    asyncio.run(env.init(sample))
    step = asyncio.run(env.step({'role': 'assistant', 'content': action}))
    assert 'rejected' in step.messages[0]['content']
