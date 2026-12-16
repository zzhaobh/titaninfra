"""OpenEnv persistent /ws sessions using aiohttp from the data extra."""

from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Any
from uuid import uuid4

import msgspec

from titaninfra.rl.environments.message import EnvInit, EnvStep, Message, MessageEnv
from titaninfra.rl.types import Sample


class OpenEnvError(RuntimeError):
    """The remote session or protocol failed; the rollout must be excluded."""


def _observation(data: dict) -> Message:
    obs = data.get('observation')
    if isinstance(obs, dict):
        if obs.get('role') == 'user':
            obs = obs.get('content')
        elif set(obs) == {'text'}:
            obs = obs['text']
        else:
            obs = json.dumps(obs, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if not isinstance(obs, str) or type(data.get('done')) is not bool:
        raise OpenEnvError('invalid observation or done flag')
    return {'role': 'user', 'content': obs}


class OpenEnvMessageEnv(MessageEnv):
    """A single episode with canonical assistant actions and user observations.

    RolloutService pre-renders the sample before binding each sibling. Its last
    message must match reset. Direct runners can instead render the live reset.
    The external rubric owns scoring; reward is the latest server measurement.
    """

    def __init__(self, base_url: str, *, timeout_seconds: float = 30.0, session_id: str | None = None):
        if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('timeout_seconds must be finite and positive')
        self._url = base_url.rstrip('/')
        if not self._url.endswith('/ws'):
            self._url += '/ws'
        self._timeout = timeout_seconds
        self.session_id = session_id or uuid4().hex
        self.reward: float | None = None
        self._bound = False
        self._client = None
        self._ws = None
        self._closed = False
        self._done = False
        self._lock = asyncio.Lock()

    def bind_session(self, session_id: str) -> None:
        if not session_id or self._bound or self._client is not None or self._closed:
            raise OpenEnvError('expected a fresh OpenEnv session')
        self.session_id = session_id
        self._bound = True

    async def _exchange(self, op: str, payload: dict | None) -> dict:
        if self._closed:
            raise OpenEnvError('session is closed')
        if op == 'reset':
            from aiohttp import ClientSession

            if self._client is not None:
                raise OpenEnvError('already initialized')
            self._client = ClientSession()
            self._ws = await self._client.ws_connect(self._url, headers={'X-Session-ID': self.session_id})
        if self._ws is None or (op == 'step' and self._done):
            raise OpenEnvError('no active episode')
        frame = {'type': op}
        if payload is not None:
            frame['data'] = payload
        await self._ws.send_json(frame)
        reply = await self._ws.receive_json()
        expected = 'state' if op == 'state' else 'observation'
        if not isinstance(reply, dict) or reply.get('type') != expected or not isinstance(reply.get('data'), dict):
            raise OpenEnvError(f'unexpected OpenEnv response to {op}')
        return reply['data']

    async def _request(self, op: str, payload: dict | None = None) -> dict[str, Any]:
        async with self._lock:
            try:
                return await asyncio.wait_for(self._exchange(op, payload), self._timeout)
            except asyncio.CancelledError:
                await self.close()
                raise
            except Exception as exc:
                await self.close()
                raise OpenEnvError(f'OpenEnv {op} failed') from exc

    async def init(self, env_input: Sample) -> EnvInit:
        data = await self._request('reset', dict(env_input.metadata.get('openenv_reset', {})))
        message = _observation(data)
        if data['done'] or (self._bound and env_input.messages[-1] != message):
            raise OpenEnvError('reset ended the episode or disagrees with the pre-rendered prompt')
        return EnvInit((*env_input.messages[:-1], message))

    async def step(self, assistant_message: Message) -> EnvStep:
        data = await self._request('step', msgspec.to_builtins(dict(assistant_message)))
        message = _observation(data)
        reward = data.get('reward')
        if reward is not None and (type(reward) not in (int, float) or not math.isfinite(reward)):
            raise OpenEnvError('invalid reward')
        self.reward = reward
        self._done = data['done']
        return EnvStep((message,), done=self._done)

    async def state(self) -> dict[str, Any]:
        return await self._request('state')

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._ws is not None and not self._ws.closed:
                budget = min(self._timeout, 0.25)
                await asyncio.wait_for(self._ws.send_json({'type': 'close'}), budget)
                await asyncio.wait_for(self._ws.close(), budget)
        except (OSError, asyncio.TimeoutError):
            # An unresponsive peer cannot acknowledge close; release the transport locally.
            pass
        finally:
            if self._client is not None:
                await self._client.close()


def make_openenv() -> OpenEnvMessageEnv:
    """Zero-argument MessageEnvironmentConfig.factory, resolved on the rollout worker."""
    return OpenEnvMessageEnv(os.environ['TITANINFRA_OPENENV_URL'],
                             timeout_seconds=float(os.environ.get('TITANINFRA_OPENENV_TIMEOUT_SECONDS', '30')))
