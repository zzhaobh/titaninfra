import logging
from dataclasses import dataclass

from titaninfra.monitoring.lifecycle import RunIdentity
from titaninfra.rl.services.worker_logging import configure_worker_logging


@dataclass(frozen=True)
class WorkerFactory:
    run_identity: RunIdentity | None = None
    fail_build: bool = False
    fail_close: bool = False
    replica_index: int | None = None
    native_markers: bool = False

    def build(self):
        if self.native_markers:
            import os

            os.write(1, f'NATIVE_ROLE_STDOUT pid={os.getpid()}\n'.encode())
            os.write(2, f'NATIVE_ROLE_STDERR pid={os.getpid()}\n'.encode())
        if self.fail_build:
            raise RuntimeError("fixture-build-failure")
        return WorkerService(self.fail_close)


class WorkerService:
    def __init__(self, fail_close=False):
        self.fail_close = fail_close
        self.logger = logging.getLogger("titaninfra.rl.services.environment")
        configure_worker_logging(self.logger)

    async def initialize(self):
        self.logger.info("rl_env ready pid=fixture")
        from torchtitan.observability import structured_logger as sl

        sl.log_trace_instant("fixture-trainer-initialized")

    async def start_session(self, session_id, env_input):
        self.logger.info("rl_env started session=%s", session_id)
        from torchtitan.observability import structured_logger as sl

        sl.log_trace_instant("fixture-env-started")
        return session_id

    async def step_session(self, session_id, message):
        raise ValueError("fixture-step-failure")

    async def close_session(self, session_id):
        self.logger.info("rl_env closed session=%s", session_id)

    async def close_all_sessions(self):
        self.logger.info("rl_env closed_all remaining=0")
        if self.fail_close:
            raise RuntimeError("fixture-close-failure")
        return 0

    async def close(self):
        await self.close_all_sessions()
