"""Start and kill an evaluation process together with the workers it spawned.

POSIX: the child leads a new session, so its whole process group can be killed.
Windows: the child gets a new process group and `taskkill /T` removes its tree. This path
is written to the documented behaviour of taskkill and has not been run in this repository's
Linux test environment.
"""

import contextlib
import os
import signal
import subprocess
import sys
from typing import Any


def popen_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined,unused-ignore]
    return {"start_new_session": True}


def kill_tree(pid: int) -> None:
    """Kill `pid` and its descendants. Safe to call for a process that has already exited."""
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                check=False,
                timeout=30,
            )
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def kill_is_blocking() -> bool:
    """True where `kill_tree` waits on an external program (Windows `taskkill`).

    Such a call must not run on the asyncio event loop thread: while it waits, no other
    job's exit or timeout can be handled. POSIX `killpg` returns at once and stays inline.
    """
    return sys.platform == "win32"
