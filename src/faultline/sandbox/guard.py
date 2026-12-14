"""Wrapper that runs inside the container and reports the kernel's OOM-kill count.

Docker's OOMKilled flag can be false when the killed process is a child of the
container's init. The counter must be read before the container's cgroup is removed.

The host passes this file's source to `python -I -S -c`, so it may import only the
standard library and needs nothing from the image except Python.
"""

import contextlib
import os
import subprocess
import sys
from pathlib import Path

PREFIX = "faultline-guard"
COUNTERS = (
    "/sys/fs/cgroup/memory.events",  # cgroup v2
    "/sys/fs/cgroup/memory/memory.oom_control",  # cgroup v1
)


def parse_oom_kills(text: str) -> int | None:
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == "oom_kill" and fields[1].isdigit():
            return int(fields[1])
    return None


def read_oom_kills() -> int | None:
    for path in COUNTERS:
        with contextlib.suppress(OSError):
            count = parse_oom_kills(Path(path).read_text())
            if count is not None:
                return count
    return None


def _prefer_as_oom_victim() -> None:
    """Make the kernel kill the command rather than this wrapper."""
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000")


def main(argv: list[str]) -> int:
    nonce, command = argv[0], argv[1:]
    try:
        code = subprocess.run(command, preexec_fn=_prefer_as_oom_victim, check=False).returncode
    except OSError as error:
        print(f"cannot execute {command[0]!r}: {error}", file=sys.stderr)
        code = 127
    count = read_oom_kills()
    os.write(2, f"\n{PREFIX} {nonce} oom_kill={'unknown' if count is None else count}\n".encode())
    return code if code >= 0 else 128 - code  # shell convention for signals


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
