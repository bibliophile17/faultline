"""Declared faults that a worker applies to itself at a named point (test facility)."""

import os
import time
from enum import StrEnum
from pathlib import Path

from faultline.core.models import Model

CRASH_EXIT_CODE = 23


class Point(StrEnum):
    BEFORE_START = "before_start"  # nothing claimed
    AFTER_RECEIVE = "after_receive"  # claimed, no write lock held
    BEFORE_COMMIT = "before_commit"  # effect written, transaction open
    AFTER_COMMIT = "after_commit"  # committed, not acknowledged


class Mode(StrEnum):
    EXIT = "exit"  # die immediately, no cleanup
    HANG = "hang"  # stay alive until the parent kills it
    PAUSE = "pause"  # wait for a release file, then carry on


class ProcessFault(Model):
    point: Point
    mode: Mode = Mode.EXIT
    release: str | None = None


def trigger(fault: ProcessFault | None, point: str) -> None:
    if fault is None or fault.point != point:
        return
    if fault.mode is Mode.EXIT:
        os._exit(CRASH_EXIT_CODE)
    if fault.release is not None:
        # Tell the test that the point was reached.
        Path(f"{fault.release}.reached").touch()
    deadline = time.monotonic() + 60  # never leave an orphan running for ever
    while time.monotonic() < deadline:
        if fault.mode is Mode.PAUSE and fault.release and Path(fault.release).exists():
            return
        time.sleep(0.02)
    os._exit(CRASH_EXIT_CODE)
