import json
import os
import subprocess
import sys
import time

import pytest

from tests.conftest import make_test_train_config
from titaninfra.monitoring.lifecycle import resolve_lifecycle

_SCRIPT = '''
import asyncio,json,os,subprocess,sys
from pathlib import Path
from titaninfra.monitoring.lifecycle import RunIdentity
from titaninfra.monitoring.workers import WorkerLoggingOutput
identity=RunIdentity.from_json(Path(sys.argv[1]).read_text())
mode=sys.argv[2]
before=os.fstat(1)
output=WorkerLoggingOutput(identity,role='generator',rank=0,replica_index=2)
try:
 if mode.startswith('server'):
  from titaninfra.rl.runtime.actors import VLLMServerProcess
  async def run_server():
   async def probe(url):
    files=list(identity.paths.workers.rglob('native.stderr'))
    ready=bool(files and files[0].stat().st_size >= 2097152)
    if ready and mode == 'server_cancel':
     raise asyncio.CancelledError('cancel-readiness')
    return ready and mode != 'server_timeout'
   server=VLLMServerProcess([sys.executable,'-c',"import os,time;os.write(1,b'O'*2097152);os.write(2,b'E'*2097152);time.sleep(60)"],port=12345,probe=probe,readiness_timeout_seconds=2,readiness_interval_seconds=0.01,terminate_grace_seconds=0.2)
   try:
    await server.start()
   finally:
    output.server_ownership(pid=server._process.pid,pgid=server._pgid,owned=True)
    await server.close()
    assert server._process.returncode is not None
    try:
     os.killpg(server._pgid,0)
    except ProcessLookupError:
     pass
    else:
     raise AssertionError('owned server group survived')
  asyncio.run(run_server())
 elif mode == 'large':
  subprocess.run([sys.executable,'-c',"import os;os.write(1,b'O'*2097152);os.write(2,b'E'*2097152)"],check=True,timeout=15)
 elif mode == 'cancel':
  raise asyncio.CancelledError('native-cancel')
 elif mode == 'startup':
  subprocess.run(['/missing-native-server'],check=True)
 else:
  os.write(1,b'O'*2097152)
  os.write(2,b'E'*2097152)
except BaseException as error:
 output.failure(error)
finally:
 output.close()
 output.close()
after=os.fstat(1)
assert (before.st_dev,before.st_ino)==(after.st_dev,after.st_ino)
if mode != 'blocked':
 os.write(1,b'RESTORED_STDOUT')
 os.write(2,b'RESTORED_STDERR')
'''


def _launch(tmp_path, mode, *, blocked=False):
    identity = resolve_lifecycle(make_test_train_config(dump_folder=str(tmp_path)), inferred_task='rl')
    identity_file = tmp_path / 'identity.json'
    identity_file.write_text(identity.to_json())
    command = [sys.executable, '-c', _SCRIPT, str(identity_file), mode]
    if blocked:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            process.wait(timeout=20)
            stdout, stderr = process.communicate(timeout=2)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        assert process.returncode == 0, stderr
    else:
        result = subprocess.run(command, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        stdout, stderr = result.stdout, result.stderr
    state = json.loads(next(identity.paths.workers.rglob('run.json')).read_text())
    return identity, state, stdout, stderr


def test_large_subprocess_native_streams_tee_and_restore(tmp_path):
    identity, state, stdout, stderr = _launch(tmp_path, 'large')
    assert stdout == b'O' * 2097152 + b'RESTORED_STDOUT'
    assert stderr.endswith(b'E' * 2097152 + b'RESTORED_STDERR')
    files = list((identity.paths.attempt_root / 'console').rglob('*.stdout'))
    assert len(files) == 1, 'native stdout must have one attempt-local writer'
    assert files[0].read_bytes() == b'O' * 2097152
    assert files[0].with_suffix('.stderr').read_bytes() == b'E' * 2097152
    assert next(identity.paths.workers.rglob('native.stdout')).read_bytes() == files[0].read_bytes()
    assert state['native_console']['forwarding_complete'] is True
    assert state['native_console']['sigkill_flush_guaranteed'] is False


def test_undrained_original_stream_does_not_block_capture_or_close(tmp_path):
    started = time.monotonic()
    identity, state, _, _ = _launch(tmp_path, 'blocked', blocked=True)
    assert time.monotonic() - started < 20
    assert next((identity.paths.attempt_root / 'console').rglob('*.stdout')).stat().st_size == 2097152
    assert state['native_console']['forwarding_complete'] is False
    assert state['native_console']['pending_bytes'] > 0


@pytest.mark.parametrize('mode,status', [('cancel', 'cancelled'), ('startup', 'failed')])
def test_native_cleanup_on_cancel_and_launch_failure(tmp_path, mode, status):
    identity, state, stdout, stderr = _launch(tmp_path, mode)
    assert stdout.endswith(b'RESTORED_STDOUT')
    assert stderr.endswith(b'RESTORED_STDERR')
    assert state['status'] == status
    assert state['native_console']['closed'] is True
    assert list(identity.paths.failures.glob('*.json'))


def test_identity_free_actor_does_not_replace_native_fds():
    from tests.rl.worker_logging_fixture import WorkerFactory
    from titaninfra.rl.runtime.actors import EnvironmentActor

    before = [os.fstat(fd) for fd in (1, 2)]
    actor = EnvironmentActor(WorkerFactory())
    assert actor._worker_output is None
    assert before == [os.fstat(fd) for fd in (1, 2)]


def test_driver_native_fds_share_attempt_without_competing_console_writer(tmp_path):
    script = '''
import os,sys
from tests.conftest import make_test_train_config
from titaninfra.monitoring.output import RunOutput
with RunOutput(make_test_train_config(dump_folder=sys.argv[1]),lambda:{},inferred_task='rl',role='driver',rank=0):
 os.write(1,b'DRIVER_NATIVE_OUT')
 os.write(2,b'DRIVER_NATIVE_ERR')
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert b'DRIVER_NATIVE_OUT' in result.stdout
    files = list(tmp_path.rglob('native.stdout'))
    assert files, 'driver fd output must be persisted before runtime provisioning'
    assert all(file.read_bytes() == b'DRIVER_NATIVE_OUT' for file in files)
    state = json.loads(next(tmp_path.rglob('attempt-0001/run.json')).read_text())
    assert state['native_console']['forwarding_complete'] is True


@pytest.mark.parametrize('direct', [False, True])
def test_server_kill_reap_has_its_own_shutdown_budget(direct):
    import asyncio
    from types import SimpleNamespace

    from titaninfra.rl.runtime.actors import VLLMServerProcess

    async def stuck():
        await asyncio.Event().wait()

    async def main():
        server = VLLMServerProcess(['fake'], port=12345, terminate_grace_seconds=0.02)
        process = SimpleNamespace(wait=stuck, returncode=None, terminate=lambda: None, kill=lambda: None)
        server._process = process
        server._pgid = None
        started = time.monotonic()
        with pytest.raises(asyncio.TimeoutError):
            close = server._terminate_direct_child(process) if direct else server.close()
            await asyncio.wait_for(close, 0.5)
        assert time.monotonic() - started < 0.3, 'SIGKILL reap cannot wait without a deadline'
        assert not server._closed

    asyncio.run(main())


@pytest.mark.parametrize('mode,status', [('server', 'closed'), ('server_cancel', 'cancelled'),
                                        ('server_timeout', 'failed')])
def test_real_owned_server_native_capture_and_readiness_cleanup(tmp_path, mode, status):
    identity, state, stdout, stderr = _launch(tmp_path, mode)
    assert state['status'] == status
    assert state['server']['owned'] is True
    assert state['server']['pid'] == state['server']['pgid']
    assert state['native_console']['forwarding_complete'] is True
    assert next((identity.paths.attempt_root / 'console').rglob('*.stdout')).read_bytes() == b'O' * 2097152
    assert next((identity.paths.attempt_root / 'console').rglob('*.stderr')).read_bytes() == b'E' * 2097152
    assert stdout == b'O' * 2097152 + b'RESTORED_STDOUT'
    assert stderr.endswith(b'E' * 2097152 + b'RESTORED_STDERR')


def test_original_regular_file_position_is_not_rewound_on_restore(tmp_path):
    identity = resolve_lifecycle(make_test_train_config(dump_folder=str(tmp_path)), inferred_task='rl')
    identity_file = tmp_path / 'identity.json'
    identity_file.write_text(identity.to_json())
    with (tmp_path / 'original.stdout').open('w+b') as stdout, (tmp_path / 'original.stderr').open('w+b') as stderr:
        result = subprocess.run([sys.executable, '-c', _SCRIPT, str(identity_file), 'large'],
                                stdout=stdout, stderr=stderr, timeout=30)
        assert result.returncode == 0
        stdout.seek(0)
        stderr.seek(0)
        assert stdout.read() == b'O' * 2097152 + b'RESTORED_STDOUT'
        assert stderr.read().endswith(b'E' * 2097152 + b'RESTORED_STDERR')


def test_native_owner_releases_fds_threads_and_original_flags_on_init_failure_and_repeat(tmp_path):
    script = '''
import fcntl,os,sys,threading
from pathlib import Path
from titaninfra.monitoring.console import NativeConsoleCapture
root=Path(sys.argv[1])
os.set_inheritable(1,False)
inherit=[os.get_inheritable(fd) for fd in (1,2)]
flags=[fcntl.fcntl(fd,fcntl.F_GETFL) for fd in (1,2)]
fds=set(os.listdir('/proc/self/fd'))
for i in range(3):
 directory=root/str(i);directory.mkdir()
 capture=NativeConsoleCapture(directory)
 try:
  try:
   NativeConsoleCapture(directory)
  except RuntimeError:
   pass
  else:
   raise AssertionError('competing owner accepted')
  os.write(1,b'PASS')
 finally:
  capture.close();capture.close()
 assert [fcntl.fcntl(fd,fcntl.F_GETFL) for fd in (1,2)]==flags
 assert [os.get_inheritable(fd) for fd in (1,2)]==inherit
 assert set(os.listdir('/proc/self/fd'))==fds
 assert not any(t.name=='native-console-forward' for t in threading.enumerate())
try:
 NativeConsoleCapture(root/'missing')
except FileNotFoundError:
 pass
else:
 raise AssertionError('missing capture directory accepted')
assert set(os.listdir('/proc/self/fd'))==fds
assert [fcntl.fcntl(fd,fcntl.F_GETFL) for fd in (1,2)]==flags
with_dir=root/'recovered';with_dir.mkdir()
capture=NativeConsoleCapture(with_dir);capture.close()
print('RECOVERED')
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout == b'PASSPASSPASSRECOVERED\n'


def test_resource_close_failure_still_restores_console_and_preserves_error(tmp_path):
    script = '''
import os,sys,threading
from types import SimpleNamespace
from tests.conftest import make_test_train_config
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.monitoring.workers import WorkerLoggingOutput
identity=resolve_lifecycle(make_test_train_config(dump_folder=sys.argv[1]),inferred_task='rl')
before=os.fstat(1)
output=WorkerLoggingOutput(identity,role='environment',rank=0)
primary=OSError('resource-close-primary')
def fail():
 raise primary
output.monitor=SimpleNamespace(close=fail)
try:
 try:
  output.close()
 except OSError as error:
  assert error is primary
 else:
  raise AssertionError('close error swallowed')
 assert os.fstat(1)==before
 assert not any(t.name=='native-console-forward' for t in threading.enumerate())
finally:
 output.monitor=None
 output.close()
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_forwarder_timeout_does_not_claim_all_worker_resources_closed(tmp_path):
    script = '''
import os,sys
from tests.conftest import make_test_train_config
from titaninfra.monitoring.lifecycle import resolve_lifecycle
from titaninfra.monitoring.workers import WorkerLoggingOutput
identity=resolve_lifecycle(make_test_train_config(dump_folder=sys.argv[1]),inferred_task='rl')
before=os.fstat(1)
output=WorkerLoggingOutput(identity,role='environment',rank=0)
thread=output.native_console.thread
is_alive=thread.is_alive
thread.is_alive=lambda:True
try:
 try:
  output.close()
 except TimeoutError:
  pass
 else:
  raise AssertionError('forwarder timeout swallowed')
 assert os.fstat(1)==before
 assert not output.resources_closed
finally:
 thread.is_alive=is_alive
 output.close()
assert output.resources_closed
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('timeout', [False, True])
def test_flush_failure_still_restores_stops_and_releases_owner(tmp_path, timeout):
    script = '''
import os,sys,threading
from pathlib import Path
from titaninfra.monitoring.console import NativeConsoleCapture
root=Path(sys.argv[1]); timeout=sys.argv[2]=='True'
before=os.fstat(1); fds=set(os.listdir('/proc/self/fd'))
capture=NativeConsoleCapture(root)
primary=OSError('flush-primary')
class BrokenFlush:
 def __init__(self,error):
  self.error=error
 def flush(self):
  raise self.error
original=sys.stdout; original_stderr=sys.stderr
sys.stdout=BrokenFlush(primary); sys.stderr=BrokenFlush(ValueError('flush-secondary'))
thread=capture.thread; is_alive=thread.is_alive
if timeout:
 thread.is_alive=lambda:True
try:
 try:
  capture.close()
 except OSError as error:
  assert error is primary
 else:
  raise AssertionError('flush error swallowed')
 assert os.fstat(1)==before
 assert capture.stop.is_set()
 if timeout:
  assert not capture.closed
  assert all(e['spool'] is not None for e in capture.streams)
 else:
  assert capture.closed
finally:
 sys.stdout=original; sys.stderr=original_stderr
 thread.is_alive=is_alive
 capture.close()
capture.close()
assert capture.closed
assert set(os.listdir('/proc/self/fd'))==fds
assert not any(t.name=='native-console-forward' for t in threading.enumerate())
next_dir=root/'next'; next_dir.mkdir()
next_capture=NativeConsoleCapture(next_dir); next_capture.close()
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path), str(timeout)],
                            capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_driver_native_timeout_retains_explicit_retry_cleanup(tmp_path):
    script = '''
import os,sys,threading
from tests.conftest import make_test_train_config
from titaninfra.monitoring.output import RunOutput
from titaninfra.monitoring.console import NativeConsoleCapture
output=RunOutput(make_test_train_config(dump_folder=sys.argv[1]),lambda:{},inferred_task='rl',role='driver',rank=0)
capture=output.native_console; thread=capture.thread; is_alive=thread.is_alive
before=set(os.listdir('/proc/self/fd'))
thread.is_alive=lambda:True
try:
 try:
  output.__exit__(None,None,None)
 except TimeoutError:
  pass
 else:
  raise AssertionError('timeout swallowed')
 assert not capture.closed
 assert all(e['spool'] is not None and e['saved'] is not None for e in capture.streams)
 try:
  NativeConsoleCapture(capture.directory)
 except RuntimeError:
  pass
 else:
  raise AssertionError('live owner replaced')
finally:
 thread.is_alive=is_alive
 try:
  output.close()
 finally:
  capture.close()
assert capture.closed
assert not any(t.name=='native-console-forward' for t in threading.enumerate())
output.close()
assert output.state['status']=='failed'
assert output.state['native_console']['closed'] is True
assert len(set(os.listdir('/proc/self/fd')))<len(before)
next_dir=capture.directory/'next'; next_dir.mkdir()
NativeConsoleCapture(next_dir).close()
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_unproven_group_reap_timeout_retains_direct_child_for_close_retry(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from titaninfra.rl.runtime.actors import VLLMServerProcess, VLLMServerProcessError

    calls = []
    ready_to_reap = False

    async def wait():
        if ready_to_reap:
            process.returncode = -9
            return -9
        await asyncio.Event().wait()

    process = SimpleNamespace(pid=998877, returncode=None, wait=wait,
                              terminate=lambda: calls.append('terminate'), kill=lambda: calls.append('kill'))

    async def spawn(*args, **kwargs):
        return process

    monkeypatch.setattr('os.getpgid', lambda pid: 12345)
    monkeypatch.setattr('os.killpg', lambda *args: pytest.fail('unproven process group signalled'))

    async def main():
        nonlocal ready_to_reap
        server = VLLMServerProcess(['fake'], port=12345, spawn=spawn, terminate_grace_seconds=0.01)
        with pytest.raises(asyncio.TimeoutError):
            await server.start()
        assert server._process is process
        assert server._pgid is None
        assert not server._closed
        with pytest.raises(VLLMServerProcessError):
            await server.start()
        assert calls == ['terminate', 'kill']
        ready_to_reap = True
        await server.close()
        await server.close()
        assert server._closed
        assert process.returncode == -9
        assert calls == ['terminate', 'kill', 'terminate']

    asyncio.run(main())


@pytest.mark.parametrize('release_fails', [False, True])
def test_init_failure_attempts_all_cleanup_and_preserves_primary(monkeypatch, tmp_path, release_fails):
    from titaninfra.monitoring import console

    primary = OSError('initialization')
    calls = []

    def fail_dup(fd):
        raise primary

    def restore(self):
        calls.append('restore')
        raise RuntimeError('restore')

    original_release = console.NativeConsoleCapture._release

    def release(self):
        calls.append('release')
        original_release(self)
        if release_fails:
            raise RuntimeError('release')

    monkeypatch.setattr(console.os, 'dup', fail_dup)
    monkeypatch.setattr(console.NativeConsoleCapture, '_restore', restore)
    monkeypatch.setattr(console.NativeConsoleCapture, '_release', release)
    with pytest.raises(OSError) as raised:
        console.NativeConsoleCapture(tmp_path)
    assert raised.value is primary
    assert calls == ['restore', 'release']
    assert console._owner is None
