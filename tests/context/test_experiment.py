"""Paired episodes with real worker processes."""

from pathlib import Path

import pytest

from faultline.context.experiment import (
    End,
    EpisodeResult,
    Fault,
    fencing_control,
    run_episode,
    run_paired,
)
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


LOSE_S1 = {"s1": Fault.LOSE_RESPONSE}
NARROW = 1040  # measured: the lossy arm forgets s0 here; see README


def test_committed_effect_forgotten_then_reissued_under_a_new_id_is_a_silent_failure(
    tmp_path: Path,
) -> None:
    full, pinned, lossy = run_paired(
        ((FullHistory(), 1_000_000), (PinnedState(), NARROW), (Truncate(), NARROW)),
        faults=LOSE_S1,
    )
    for ok in (full, pinned):
        assert (ok.verdict, ok.false_success, ok.reissued_ids) == (Outcome.PASS, False, ())
    assert lossy.claim is Claim.SUCCESS and lossy.verdict is Outcome.FAIL
    assert lossy.false_success and lossy.redundant_effects == 1
    assert lossy.reissued_ids == ("s0.2",) and lossy.lost_operations == 1
    # The only experimental variable is the strategy: the fault schedule is identical.
    assert full.interruptions == pinned.interruptions == lossy.interruptions == 1


def test_fencing_blocks_the_same_id_but_not_a_new_one(tmp_path: Path) -> None:
    control = fencing_control(tmp_path)
    assert control.effects_after_same_id == 1
    assert control.effects_after_new_id == 2
    assert control.verdict is Outcome.FAIL and control.reissued_ids == ("s0.2",)


def test_paired_runs_are_reproducible() -> None:
    arms = ((FullHistory(), 1_000_000), (PinnedState(), NARROW), (Truncate(), NARROW))
    first = run_paired(arms, faults=LOSE_S1)
    second = run_paired(arms, faults=LOSE_S1)
    assert first == second


def test_exceeding_the_budget_is_counted_and_not_hidden(tmp_path: Path) -> None:
    over = episode(tmp_path, FullHistory(), NARROW, LOSE_S1, "over")
    assert (over.end, over.claim, over.budget_violations) == (End.BUDGET, Claim.FAILURE, 1)
    assert over.redundant_effects == 0 and over.peak_tokens <= NARROW
    fine = episode(tmp_path, PinnedState(), NARROW, LOSE_S1, "fine")
    assert fine.budget_violations == 0


def test_trace_reports_retained_dropped_sizes_and_outcome(tmp_path: Path) -> None:
    trace = tmp_path / "trace.db"
    pinned, lossy = run_paired(
        ((PinnedState(), NARROW), (Truncate(), NARROW)), faults=LOSE_S1, trace=trace
    )
    events = read_events(trace)
    compactions = [e for e in events if e.kind is EventKind.CONTEXT_COMPACTED]
    episodes = [e for e in events if e.kind is EventKind.CONTEXT_EPISODE]
    assert [e.data["strategy"] for e in episodes] == ["pinned", "truncate"]
    assert episodes[1].data["reissued_ids"] == "s0.2" and episodes[1].data["false_success"]
    assert episodes[0].data["verdict"] == pinned.verdict and episodes[0].data["budget"] == NARROW
    for e in compactions:
        d = e.data
        before, after, budget = d["tokens_before"], d["tokens_after"], d["budget"]
        assert isinstance(before, int) and isinstance(after, int) and isinstance(budget, int)
        assert before > budget and after <= budget
        retained, lost = str(d["retained"]), str(d["lost"])
        assert not set(retained.split(",")) & set(lost.split(","))
    pinned_events = [e for e in compactions if e.data["strategy"] == "pinned"]
    assert pinned_events and all(not e.data["lost"] and e.data["retained"] for e in pinned_events)
    lossy_events = [e for e in compactions if e.data["strategy"] == "truncate"]
    assert {str(e.data["lost"]) for e in lossy_events} >= {"s0"}
    assert sum(e.data["strategy"] == "truncate" for e in compactions) == lossy.compactions
