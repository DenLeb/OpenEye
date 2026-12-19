# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Subprocesses in their own process group, so a timeout or Ctrl-C also ends make's and Vivado's children."""
import os
import signal
import subprocess
import threading

_active = set()
_lock = threading.Lock()


def run(cmd, timeout=None, **kw):
    """subprocess.run in a new session; on timeout the whole group is killed and 124 returned."""
    p = subprocess.Popen(cmd, start_new_session=True, **kw)
    with _lock:
        _active.add(p)
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(p)
        return 124
    finally:
        with _lock:
            _active.discard(p)


def _kill(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except PermissionError:
        pass


def kill_all():
    """End every process group started here (Ctrl-C of the orchestrator)."""
    with _lock:
        procs = list(_active)
    for p in procs:
        _kill(p)
