import os
import stat
import sys
import threading
import time
from pathlib import Path

_owner_lock = threading.Lock()
_owner = None


class NativeConsoleCapture:
    def __init__(self, directory, *, close_timeout=1.0):
        global _owner
        self.directory = Path(directory)
        self.close_timeout = close_timeout
        self.streams = []
        self.closed = False
        self.restored = False
        self.errors = []
        self.stop = threading.Event()
        self.deadline = None
        self.thread = None
        with _owner_lock:
            if _owner is not None:
                raise RuntimeError('native console already owned in this process')
            _owner = self
        try:
            for stream in (sys.stdout, sys.stderr):
                stream.flush()
            for fd, name in ((1, 'stdout'), (2, 'stderr')):
                saved = os.dup(fd)
                entry = {'fd': fd, 'saved': saved, 'mirror': None, 'spool': None, 'offset': 0,
                         'inheritable': os.get_inheritable(fd), 'redirected': False}
                self.streams.append(entry)
                if stat.S_ISREG(os.fstat(saved).st_mode):
                    entry['mirror'] = os.dup(saved)
                else:
                    entry['mirror'] = os.open(f'/proc/self/fd/{saved}', os.O_WRONLY | os.O_NONBLOCK)
                entry['spool'] = os.open(self.directory / f'native.{name}',
                                         os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_APPEND, 0o600)
            for entry in self.streams:
                os.dup2(entry['spool'], entry['fd'], inheritable=entry['inheritable'])
                entry['redirected'] = True
            self.thread = threading.Thread(target=self._forward, name='native-console-forward', daemon=True)
            self.thread.start()
        except BaseException:
            for cleanup in (self._restore, self._release):
                try:
                    cleanup()
                except BaseException:
                    pass
            raise

    def _restore(self):
        if self.restored:
            return
        primary = None
        for entry in self.streams:
            if entry['redirected']:
                try:
                    os.dup2(entry['saved'], entry['fd'], inheritable=entry['inheritable'])
                    entry['redirected'] = False
                except BaseException as error:
                    if primary is None:
                        primary = error
        self.restored = not any(entry['redirected'] for entry in self.streams)
        if primary is not None:
            raise primary

    def _release(self):
        global _owner
        primary = None
        for entry in self.streams:
            for key in ('saved', 'mirror', 'spool'):
                if entry[key] is not None:
                    try:
                        os.close(entry[key])
                        entry[key] = None
                    except BaseException as error:
                        if primary is None:
                            primary = error
        if primary is None:
            with _owner_lock:
                if _owner is self:
                    _owner = None
        else:
            raise primary

    def _pending(self):
        return sum(max(0, os.fstat(e['spool']).st_size - e['offset'])
                   for e in self.streams if e['spool'] is not None)

    def _forward(self):
        try:
            while True:
                progressed = False
                for entry in self.streams:
                    chunk = os.pread(entry['spool'], 65536, entry['offset'])
                    if not chunk:
                        continue
                    try:
                        count = os.write(entry['mirror'], chunk)
                    except BlockingIOError:
                        continue
                    entry['offset'] += count
                    progressed = progressed or count > 0
                if self.stop.is_set() and (not self._pending() or time.monotonic() >= self.deadline):
                    return
                if not progressed:
                    time.sleep(0.005)
        except OSError as error:
            self.errors.append(str(error))

    def close(self):
        if self.closed:
            return self.result
        primary = None

        def attempt(operation):
            nonlocal primary
            try:
                return operation()
            except BaseException as error:
                if primary is None:
                    primary = error

        if not self.restored:
            for stream in (sys.stdout, sys.stderr):
                attempt(stream.flush)
        attempt(self._restore)
        if not self.stop.is_set():
            self.deadline = time.monotonic() + self.close_timeout
        self.stop.set()
        attempt(lambda: self.thread.join(self.close_timeout + 0.1))
        if self.thread.is_alive():
            if primary is None:
                primary = TimeoutError('native console forwarding did not stop; filesystem I/O may be stalled')
        elif self.restored:
            pending = attempt(self._pending)
            self.result = {'closed': False, 'forwarding_complete': pending == 0 and not self.errors,
                           'pending_bytes': pending, 'errors': self.errors,
                           'sigkill_flush_guaranteed': False,
                           'coverage': ('fd 1/2 and inherited child fds; '
                                        'Python stream replacements remain upstream-owned'),
                           'stdout': str(self.directory / 'native.stdout'),
                           'stderr': str(self.directory / 'native.stderr')}
            attempt(self._release)
            self.closed = all(e[key] is None for e in self.streams for key in ('saved', 'mirror', 'spool'))
            self.result['closed'] = self.closed
        if self.errors and primary is None:
            primary = OSError('native console forwarding failed: ' + '; '.join(self.errors))
        if primary is not None:
            raise primary
        return self.result
