"""Bound a Linux batch process without claiming to stop Kaggle GPU billing."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


def _processes():
    result = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            result[int(path.name)] = (int(fields[1]), int(fields[19]), fields[0])
        except (OSError, ValueError, IndexError):
            continue
    return result


def _descendants(root, known):
    processes = _processes()
    parents = {root} | {pid for pid, start in known.items()
                        if pid in processes and processes[pid][1] == start}
    changed = True
    while changed:
        changed = False
        for pid, (parent, start, _) in processes.items():
            if parent in parents and pid not in parents:
                known[pid] = start
                parents.add(pid)
                changed = True
    return processes


def _signal_known(known, sig):
    processes = _processes()
    for pid, start in reversed(list(known.items())):
        if pid in processes and processes[pid][1] == start and processes[pid][2] != 'Z':
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass


def supervise(command, *, env, heartbeat, overall_seconds, task_seconds=660, poll_seconds=.25,
              interrupt_grace=5, terminate_grace=2, stdout=None, stderr=None):
    """Run one process tree; bound active tasks and total wall time on Linux.

    Descendant cleanup is best effort, including children that create sessions.
    This process cannot stop a Kaggle GPU session or guarantee its billing limit.
    """
    if os.name != 'posix' or not Path('/proc').is_dir():
        raise RuntimeError('The batch watchdog requires Linux /proc')
    durations = (overall_seconds, task_seconds, poll_seconds, interrupt_grace, terminate_grace)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in durations):
        raise ValueError('Watchdog deadlines must be positive')
    process = subprocess.Popen(command, env=env, start_new_session=True, stdout=stdout, stderr=stderr)
    root = process.pid
    known = {}
    deadline = time.monotonic() + overall_seconds
    reason = None
    cleanup_errors = []
    def inventory():
        try:
            return _descendants(root, known)
        except OSError as error:
            cleanup_errors.append(f'process inventory: {error}')
            return None
    def signal_descendants(sig):
        try:
            _signal_known(known, sig)
        except OSError as error:
            cleanup_errors.append(f'descendant cleanup: {error}')
    try:
        while process.poll() is None:
            if inventory() is None:
                reason = 'process_inventory_error'
                break
            now = time.monotonic()
            if now >= deadline:
                reason = 'overall_deadline'
                break
            try:
                active = json.loads(Path(heartbeat).read_text(encoding='utf-8'))
            except FileNotFoundError:
                active = {}
            except (OSError, ValueError):
                reason = 'invalid_heartbeat'
                break
            started = active.get('started_monotonic') if active.get('status') == 'running' else None
            if active.get('status') == 'running' and (type(started) not in (int, float)
                    or not math.isfinite(started) or started > now):
                reason = 'invalid_heartbeat'
                break
            if type(started) in (int, float) and now - started > task_seconds:
                reason = 'task_deadline'
                break
            time.sleep(min(poll_seconds, max(0, deadline-now)))
    except BaseException:
        reason = 'interrupted'
        raise
    finally:
        if process.poll() is None:
            inventory()
            try:
                os.kill(root, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=interrupt_grace)
            except subprocess.TimeoutExpired:
                inventory()
                signal_descendants(signal.SIGTERM)
                try:
                    os.killpg(root, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=terminate_grace)
                except subprocess.TimeoutExpired:
                    signal_descendants(signal.SIGKILL)
                    try:
                        os.killpg(root, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
        # A parent may exit while a detached descendant is still alive.
        signal_descendants(signal.SIGKILL)
    time.sleep(.1)
    try:
        remaining = [pid for pid, (parent, start, state) in _processes().items()
                     if pid in known and known[pid] == start and state != 'Z']
    except OSError as error:
        cleanup_errors.append(f'cleanup verification: {error}')
        remaining = []
    return {'exit_code': process.returncode, 'stop_reason': reason,
            'tracked_descendants': len(known),
            'cleanup_complete': not cleanup_errors and not remaining,
            'cleanup_errors': cleanup_errors, 'remaining_tracked_pids': remaining,
            'warning': 'End the Kaggle GPU session; terminating processes does not stop billing.'}
