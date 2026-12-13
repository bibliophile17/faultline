import itertools

import pytest

from faultline.runtime.states import ALLOWED, ExecutionState

TERMINAL = [s for s in ExecutionState if s not in ALLOWED]


@pytest.mark.parametrize(("old", "new"), list(itertools.product(TERMINAL, ExecutionState)))
def test_terminal_states_have_no_exits(old: ExecutionState, new: ExecutionState) -> None:
    assert new not in ALLOWED.get(old, set())


def test_only_running_can_commit() -> None:
    sources = [old for old, news in ALLOWED.items() if ExecutionState.COMMITTED in news]
    assert sources == [ExecutionState.RUNNING]
