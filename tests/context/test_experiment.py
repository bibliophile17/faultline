"""Paired episodes with real worker processes."""

from pathlib import Path

import pytest

from faultline.context.experiment import End, EpisodeResult, Fault, run_episode
from faultline.context.manager import FullHistory, PinnedState, Strategy, Truncate
from faultline.core.models import Claim, Outcome
from faultline.tracing.events import EventKind, read_events

SCHEDULES: list[dict[str, Fault]] = [
    {},
    {"s1": Fault.LOSE_RESPONSE},
    {"s1": Fault.CRASH_AFTER_COMMIT},
    {"s2": Fault.CRASH_BEFORE_COMMIT},
    {"s0": Fault.LOSE_RESPONSE, "s3": Fault.CRASH_AFTER_COMMIT, "s5": Fault.LOSE_RESPONSE},
]


def episode(
    tmp_path: Path,
    strategy: Strategy,
    budget: int,
    faults: dict[str, Fault] | None = None,
    name: str = "e",
) -> EpisodeResult:
    directory = tmp_path / name
    directory.mkdir()
    return run_episode(directory, strategy, budget, faults=faults)


@pytest.mark.parametrize("faults", SCHEDULES)
def test_pinned_matches_full_history(tmp_path: Path, faults: dict[str, Fault]) -> None:
    full = episode(tmp_path, FullHistory(), 1_000_000, faults, "full")
    pinned = episode(tmp_path, PinnedState(), 650, faults, "pinned")
    for r in (full, pinned):
        assert (r.verdict, r.claim, r.redundant_effects) == (Outcome.PASS, Claim.SUCCESS, 0)
    assert full.compactions == 0 and pinned.compactions > 0
    assert pinned.lost_operations == 0 and pinned.peak_tokens <= 650
    assert (full.executions, full.interruptions) == (pinned.executions, pinned.interruptions)


def test_forgetting_a_commit_duplicates_it_and_is_detected(tmp_path: Path) -> None:
    result = episode(tmp_path, Truncate(), 650)
    assert result.lost_operations > 0 and result.redundant_effects > 0
    assert result.verdict is Outcome.FAIL


def test_lossy_compaction_can_produce_a_silent_failure(tmp_path: Path) -> None:
    """In a narrow budget window the agent forgets, redoes, then believes it is done."""
    results = [
        episode(tmp_path, Truncate(), budget, {"s1": Fault.LOSE_RESPONSE}, str(budget))
        for budget in range(1020, 1061, 10)
    ]
    silent = [r for r in results if r.false_success]
    assert silent and all(r.redundant_effects > 0 for r in silent)


@pytest.mark.parametrize("budget", [100, 150, 200, 250])
def test_too_small_budget_stops_without_false_claims_or_duplicates(
    tmp_path: Path, budget: int
) -> None:
    result = episode(tmp_path, PinnedState(), budget)
    assert result.end is End.BUDGET and result.claim is Claim.FAILURE
    assert result.redundant_effects == 0 and result.lost_operations == 0
    if budget == 100:
        assert result.executions == 0  # intent did not fit, so nothing ran


def test_trace_records_compactions_and_effect(tmp_path: Path) -> None:
    trace = tmp_path / "trace.db"
    directory = tmp_path / "e"
    directory.mkdir()
    result = run_episode(directory, Truncate(), 650, trace=trace)
    events = read_events(trace)
    compactions = [e for e in events if e.kind is EventKind.CONTEXT_COMPACTED]
    assert len(compactions) == result.compactions
    assert any(e.data["lost"] for e in compactions)
    assert events[-1].kind is EventKind.CONTEXT_EPISODE
    assert events[-1].data["redundant_effects"] == result.redundant_effects
