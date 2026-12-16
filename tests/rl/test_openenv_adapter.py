import asyncio
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from titaninfra.rl.config import MessageEnvironmentConfig
from titaninfra.rl.environments import MessageRolloutConfig, run_message_rollout
from titaninfra.rl.environments.openenv_adapter import OpenEnvMessageEnv, make_openenv
from titaninfra.rl.types import Completion, RolloutStatus, Sample

SAMPLE = Sample('s', ({'role': 'user', 'content': 'start'},))
ACTION = {'role': 'assistant', 'content': 'go'}


@asynccontextmanager
async def server(mode='ok'):
    events = []
    stepped = asyncio.Event()
    release = asyncio.Event()

    async def handle(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        events.append(request.headers.get('X-Session-ID'))
        async for frame in socket:
            message = frame.json()
            events.append(message)
            op = message['type']
            if op == 'close':
                break
            if op == 'state':
                await socket.send_json({'type': 'state', 'data': {'step_count': 1}})
                continue
            if op == 'step':
                stepped.set()
                if mode == 'stall':
                    await release.wait()
                    break
                if mode == 'error':
                    await socket.send_json({'type': 'error', 'data': {'message': 'failed'}})
                    continue
            data = {'observation': {'text': 'start' if op == 'reset' else 'end'},
                    'done': op == 'step', 'reward': -1 if op == 'step' else None}
            await socket.send_json({'type': 'observation', 'data': data})
        return socket

    app = web.Application()
    app.router.add_get('/ws', handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, '127.0.0.1', 0).start()
    try:
        yield f'http://127.0.0.1:{runner.addresses[0][1]}', events, stepped
    finally:
        release.set()
        await runner.cleanup()


def test_factory_session_and_protocol(monkeypatch):
    async def run():
        async with server() as (url, events, _):
            monkeypatch.setenv('TITANINFRA_OPENENV_URL', url)
            cfg = MessageEnvironmentConfig(factory='titaninfra.rl.environments.openenv_adapter:make_openenv',
                                           max_context_tokens=256)
            assert cfg.factory.endswith(':make_openenv')
            env = make_openenv()
            env.bind_session('sibling')
            try:
                assert (await env.init(SAMPLE)).messages == SAMPLE.messages
                step = await env.step(ACTION)
                assert step.done and step.messages == ({'role': 'user', 'content': 'end'},)
                assert env.reward == -1 and await env.state() == {'step_count': 1}
            finally:
                await env.close()
                await env.close()
            assert events == ['sibling', {'type': 'reset', 'data': {}}, {'type': 'step', 'data': ACTION},
                              {'type': 'state'}, {'type': 'close'}]

    asyncio.run(run())


@pytest.mark.parametrize('mode', ['error', 'stall'])
def test_infra_failure_is_unscored(mode):
    async def generate(request_id, ids):
        return Completion((2,), (-0.1,), 'stop', 0, ACTION, request_id)

    class Renderer:
        def parse_completion(self, ids, reason):
            return type('Parsed', (), {'content': 'go'})()

    async def run():
        async with server(mode) as (url, _, stepped):
            result = await run_message_rollout(
                SAMPLE, environment=OpenEnvMessageEnv(url, timeout_seconds=0.3), renderer=Renderer(),
                generate_ids_fn=generate, reward_fn=lambda *_: pytest.fail('scored infrastructure error'),
                request_id_prefix='r', policy_version=0, config=MessageRolloutConfig(), prompt_token_ids=(1,),
            )
            assert stepped.is_set() and result.status is RolloutStatus.ERROR_INFRA and result.reward is None

    asyncio.run(run())


def test_cancellation():
    async def run():
        async with server('stall') as (url, _, stepped):
            env = OpenEnvMessageEnv(url, timeout_seconds=1)
            await env.init(SAMPLE)
            task = asyncio.create_task(env.step(ACTION))
            await asyncio.wait_for(stepped.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await env.close()

    asyncio.run(run())


def test_service_uses_independent_sibling_sessions(monkeypatch):
    from types import SimpleNamespace

    from titaninfra.rl.services.rollout import RolloutService

    class Renderer:
        def render(self, messages):
            return SimpleNamespace(token_ids=(1,))

        def parse_completion(self, ids, reason):
            return SimpleNamespace(content='go')

    class Generator:
        async def generate(self, request_id, ids):
            return Completion((2,), (-0.1,), 'stop', 0, ACTION, request_id)

    async def run():
        async with server() as (url, events, _):
            monkeypatch.setenv('TITANINFRA_OPENENV_URL', url)
            config = MessageEnvironmentConfig(factory='titaninfra.rl.environments.openenv_adapter:make_openenv',
                                              max_context_tokens=256)
            service = RolloutService(Renderer(), Generator(), config=config, max_concurrent_rollouts=2,
                                     environment_factory=make_openenv, reward_fn=lambda *_: -1.0)
            group = await service.run_group(SAMPLE, 'g', 2, 0)
            assert all(r.status is RolloutStatus.COMPLETED and r.reward.reward == -1.0 for r in group.rollouts)
            assert len({e for e in events if isinstance(e, str)}) == 2
            wrong = Sample('wrong', ({'role': 'user', 'content': 'other'},))
            rejected = await service.run_group(wrong, 'bad', 1, 0)
            assert rejected.rollouts[0].status is RolloutStatus.ERROR_INFRA
            assert rejected.rollouts[0].reward is None
            await service.close()

    asyncio.run(run())
