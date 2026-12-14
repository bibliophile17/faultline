"""Real worker processes: the suite checks itself, and the pieces fit together."""

import json

import pytest

from faultline.core.models import Claim, Outcome
from faultline.evals.classify import FailureCategory as C
from faultline.evals.classify import Recovery
from faultline.evals.compare import compare_records, render_comparison
from faultline.evals.metrics import aggregate, aggregate_by_group
from faultline.evals.report import build_report, render_report
from faultline.evals.runner import RECORD_FILE, EvalRecord, run_scenario
from faultline.tracing.events import EventKind, read_events

Suite = dict[str, EvalRecord]


def test_every_curated_scenario_lands_in_its_expected_category(suite: Suite) -> None:
    curated = [r for r in suite.values() if r.scenario.expected is not None]
    assert len(curated) == 16
    assert [r.scenario.scenario_id for r in curated if r.matches_expected is not True] == []


def test_the_verifier_not_the_agent_decides_completion(suite: Suite) -> None:
    for r in suite.values():
        if r.result.claim is Claim.SUCCESS:
            assert r.result.false_success == (r.result.verdict is Outcome.FAIL)
    stopped = suite["loss-full"]  # the agent gave up, yet the environment is right
    assert (stopped.result.claim, stopped.result.verdict) == (Claim.FAILURE, Outcome.PASS)
    assert stopped.completed and stopped.category is C.BUDGET_STOP


def test_scenarios_exercise_the_intended_failure_modes(suite: Suite) -> None:
    partial = suite["partial-failure"].result
    assert (partial.steps_done, partial.end.value, partial.claim) == (4, "claimed", Claim.FAILURE)
    assert "missing_effect:s4" in partial.violations
    ambiguous = suite["ambiguous-in-flight"].result
    assert ambiguous.verdict is Outcome.INCONCLUSIVE and ambiguous.redundant_effects == 0
    assert "unsettled_request:-" in ambiguous.violations and ambiguous.steps_done == 3
    exhausted = suite["retries-exhausted"].result
    assert exhausted.steps_done == 2 and exhausted.redundant_effects == 0
    assert suite["loss-truncate"].result.reissued_ids == ("s0.2",)
    assert suite["loss-truncate-tight"].result.redundant_effects > 10
    assert suite["budget-too-small"].result.budget_violations == 1


def test_recovery_after_every_injected_fault_is_independently_verified(suite: Suite) -> None:
    for name in ("lost-response", "crash-after-commit", "crash-before-commit", "multiple-faults"):
        r = suite[name]
        assert r.recovery is Recovery.RECOVERED, name
        assert (r.result.verdict, r.result.redundant_effects, r.result.steps_done) == (
            Outcome.PASS,
            0,
            6,
        )


def test_worker_death_and_timeout_are_visible_in_the_trace(suite: Suite) -> None:
    def exits(name: str) -> list[tuple[object, object]]:
        return [
            (e.data["exit_code"], e.data["killed"])
            for e in suite[name].trace
            if e.kind is EventKind.WORKER_EXITED
        ]

    assert (23, False) in exits("crash-after-commit")  # the injected crash exit code
    assert (None, True) in exits("worker-timeout")  # killed by the supervisor on timeout
    assert (0, False) in exits("worker-timeout")  # and the retry then commits
    assert all(killed is False for _, killed in exits("clean-pinned"))


def test_records_carry_everything_needed_to_repeat_them(suite: Suite) -> None:
    r = suite["loss-truncate"]
    assert r.evaluation_id.startswith("ev-") and r.task_id == "release-2.4"
    assert r.scenario.seed == 0 and r.scenario.strategy == "truncate" and r.scenario.budget == 1060
    assert {k: v.value for k, v in r.scenario.faults.items()} == {"s1": "lose_response"}
    assert r.result.verdict is Outcome.FAIL and r.result.violations
    assert r.trace_ref == f"{r.evaluation_id}/trace.db" and r.trace_digest
    assert r.trace[-1].kind is EventKind.CONTEXT_EPISODE


def test_record_file_and_raw_trace_are_written(
    suite: Suite, tmp_path_factory: pytest.TempPathFactory
) -> None:
    scenario = suite["clean-pinned"].scenario
    run = run_scenario(scenario, tmp_path_factory.mktemp("one"))
    directory = tmp_path_factory.getbasetemp()
    written = next(directory.glob(f"one*/{run.evaluation_id}/{RECORD_FILE}"))
    assert EvalRecord.model_validate_json(written.read_text(encoding="utf-8"), strict=False) == run
    assert read_events(written.parent / "trace.db")[-1].kind is EventKind.CONTEXT_EPISODE
    assert (written.parent / "env.db").is_file()
    with pytest.raises(FileExistsError):
        run_scenario(scenario, written.parent.parent)  # run directories are never reused


def test_identical_inputs_reproduce_identical_outcomes(
    suite: Suite, tmp_path_factory: pytest.TempPathFactory
) -> None:
    for name in ("loss-truncate", "crash-after-commit", "random-truncate-1060-seed2"):
        first = suite[name]
        again = run_scenario(first.scenario, tmp_path_factory.mktemp("again"))
        assert again == first, name  # evaluation ID, result, category and trace
        assert compare_records(first, again).identical


def test_paired_arms_share_everything_but_the_strategy(suite: Suite) -> None:
    for n in (1, 2, 3):
        trio = [suite[f"random-{s}-1060-seed{n}"] for s in ("full", "pinned", "truncate")]
        assert len({tuple(r.scenario.faults.items()) for r in trio}) == 1
        assert len({(r.scenario.plan, r.scenario.budget, r.scenario.seed) for r in trio}) == 1
        assert len({r.evaluation_id for r in trio}) == 3


def test_silent_failure_rate_is_undefined_for_an_arm_that_never_claims_success(
    suite: Suite,
) -> None:
    groups = aggregate_by_group(suite.values())
    full = groups["random-full-1060"]
    assert full.success_claims == 0 and full.silent_failure_rate.lower is None
    assert full.completed == full.evaluations  # the environment was right every time
    assert full.false_failure == full.failure_claims == 3
    pinned = groups["random-pinned-1060"]
    assert pinned.silent_failure_rate.lower == 0.0 and pinned.false_success == 0


def test_truncation_produces_measured_silent_failures(suite: Suite) -> None:
    a = aggregate("t", [r for r in suite.values() if r.scenario.group == "random-truncate-1060"])
    assert a.false_success > 0 and a.silent_failure_rate.lower == a.false_success / a.success_claims
    assert a.redundant_effects > 0 and a.completed == a.evaluations - a.false_success


def test_comparison_finds_the_unexpected_side_effect(suite: Suite) -> None:
    good, bad = suite["loss-pinned"], suite["loss-truncate"]
    c = compare_records(good, bad)
    assert not c.identical and c.same_task
    assert "unintended_effect:s0.2" in c.unexpected_side_effects
    assert {o.field for o in c.outcome_changes} >= {"verdict", "redundant_effects", "category"}
    assert c.trace.additional or c.trace.missing or c.trace.changed
    assert any(ch.kind is EventKind.CONTEXT_EPISODE for ch in c.trace.outcome_changes)
    reverse = compare_records(bad, good)
    assert reverse.resolved_violations == c.new_violations and not reverse.unexpected_side_effects
    text = render_comparison(c, "pinned", "truncate")
    assert "unexpected persistent side effects in truncate" in text and "s0.2" in text
    assert compare_records(good, good).identical


def test_report_is_structured_honest_and_readable(suite: Suite) -> None:
    pairs = (("loss-pinned", "loss-truncate"),)
    report = build_report("test", list(suite.values()), pairs)
    assert report.evaluations == len(suite) and not report.expectation_mismatches
    assert {g.group for g in report.groups} >= {"baseline", "recovery", "failure_modes"}
    modes = next(g for g in report.groups if g.group == "failure_modes")
    assert modes.silent_failure_rate is None and modes.success_claims == 0
    row = next(t for t in report.tasks if t.scenario_id == "loss-truncate")
    assert row.trace_digest == suite["loss-truncate"].trace_digest and row.seed == 0
    assert report.comparisons[0].comparison.unexpected_side_effects
    rebuilt = type(report).model_validate_json(report.model_dump_json(), strict=False)
    assert rebuilt == report
    text = render_report(report)
    assert "n/a" in text and "Notes" in text and "pooled" in text
    assert "overall" not in text.lower().split("## notes")[0]
    json.loads(report.model_dump_json())


def test_report_surfaces_an_unexpected_category(suite: Suite) -> None:
    wrong = suite["clean-pinned"].model_copy(update={"matches_expected": False})
    report = build_report("t", [wrong])
    assert report.expectation_mismatches == ("clean-pinned",)
    assert "unexpected" in render_report(report)


def test_workers_do_not_leave_unsettled_requests_in_recovered_runs(suite: Suite) -> None:
    for name in ("lost-response", "worker-timeout", "multiple-faults"):
        assert not any(v.startswith("unsettled") for v in suite[name].result.violations)
