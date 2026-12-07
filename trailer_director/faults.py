"""Test-only fault injection. Inert unless TD_KILL_AT='<stage>:<n>' is set in the env."""
import os
import signal
import threading
from collections import defaultdict

_lock = threading.Lock()
_count: dict[str, int] = defaultdict(int)


def point(name: str, stage: str) -> None:
    spec = os.environ.get("TD_KILL_AT")
    if not spec or name != "claimed":
        return
    target, _, n = spec.partition(":")
    if target != stage:
        return
    with _lock:
        _count[stage] += 1
        hit = _count[stage] == int(n)
    if hit:
        os.kill(os.getpid(), signal.SIGKILL)   # simulates crash/OOM-kill: no cleanup runs
