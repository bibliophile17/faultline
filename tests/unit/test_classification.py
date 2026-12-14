"""OOM classification, including states this machine's kernel may not produce."""

import pytest

from faultline.sandbox.docker import Outcome, classify, split_report
from faultline.sandbox.guard import parse_oom_kills


@pytest.mark.parametrize(
    ("overflow", "timeout", "flag", "kills", "code", "expected"),
    [
        (False, False, False, 1, 137, Outcome.OUT_OF_MEMORY),  # the CI failure
        (False, False, True, None, 137, Outcome.OUT_OF_MEMORY),
        (False, False, True, 0, 137, Outcome.OUT_OF_MEMORY),
        (False, False, False, 0, 137, Outcome.FAILED),
        (False, False, False, None, 137, Outcome.FAILED),
        (False, False, False, 0, 1, Outcome.FAILED),
        (False, False, False, 1, 0, Outcome.OK),  # command survived a child's death
        (False, True, False, 0, 137, Outcome.TIMEOUT),
        (False, True, True, 1, 137, Outcome.TIMEOUT),
        (True, False, False, 0, 137, Outcome.OUTPUT_LIMIT),
        (False, False, False, 0, 0, Outcome.OK),
    ],
)
def test_classify(
    overflow: bool, timeout: bool, flag: bool, kills: int | None, code: int, expected: Outcome
) -> None:
    result = classify(
        output_overflow=overflow,
        timed_out=timeout,
        oom_flag=flag,
        oom_kills=kills,
        exit_code=code,
    )
    assert result is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("low 0\nhigh 0\nmax 4\noom 1\noom_kill 1\noom_group_kill 0\n", 1),  # v2
        ("oom_kill_disable 0\nunder_oom 0\noom_kill 2\n", 2),  # v1
        ("oom_kill_disable 0\nunder_oom 0\n", None),
    ],
)
def test_parse_counter(text: str, expected: int | None) -> None:
    assert parse_oom_kills(text) == expected


def test_report_is_stripped_and_needs_the_right_nonce() -> None:
    raw = b"boom\n\nfaultline-guard abc oom_kill=3\n"
    assert split_report(raw, "abc") == (b"boom\n", 3)
    assert split_report(raw, "other") == (raw, None)
    assert split_report(b"x\nfaultline-guard abc oom_kill=unknown\n", "abc") == (b"x", None)
