from pathlib import Path

import pytest

from faultline.evals.benchmark import BenchSummary, load_baseline, save_baseline, summarize
from faultline.evals.gates import (
    GateConfig,
    GateResult,
    GateStatus,
    compare_summaries,
    evaluate_gates,
    overall_status,
)
from faultline.evals.outcome import JobStatus
from faultline.evals.stats import Evidence
from tests.bench.helpers import bench, outcome, run_of

P, F, I = GateStatus.PASS, GateStatus.FAIL, GateStatus.INCONCLUSIVE  # noqa: E741


def gate(summary: BenchSummary, config: GateConfig, name: str) -> GateResult:
    results = [r for r in evaluate_gates(summary, config) if r.gate == name]
    assert len(results) == 1
    return results[0]


def test_good_results_with_too_few_trials_are_inconclusive_not_pass() -> None:
    s = bench("g", 5, 5)  # perfect, but only five trials
    r = gate(s, GateConfig(min_success_rate=0.5), "success_rate")
    assert r.status is I and "n=5" in r.reason


def test_enough_good_trials_pass_and_enough_bad_trials_fail() -> None:
    assert gate(bench("g", 60, 60), GateConfig(min_success_rate=0.8), "success_rate").status is P
    assert gate(bench("g", 5, 60), GateConfig(min_success_rate=0.8), "success_rate").status is F


def test_interval_straddling_the_threshold_is_inconclusive() -> None:
    r = gate(bench("g", 16, 20), GateConfig(min_success_rate=0.8), "success_rate")
    assert r.status is I and "straddles" in r.reason


def test_false_success_rate_is_undefined_without_claims() -> None:
    s = bench("g", 0, 30)  # nobody claimed success
    g = s.group("g")
    assert g is not None and g.success_claims == 0 and g.false_success_rate is None
    r = gate(s, GateConfig(max_false_success_rate=0.05), "false_success_rate")
    assert r.status is I and "undefined" in r.reason


def test_false_success_gate_uses_claims_as_denominator() -> None:
    s = bench("g", 40, 100, false=40)
    g = s.group("g")
    assert g is not None and g.success_claims == 80 and g.false_success_rate == 0.5
    assert gate(s, GateConfig(max_false_success_rate=0.1), "false_success_rate").status is F


def test_hard_count_gate_fails_on_one_observed_breach_even_with_few_trials() -> None:
    items = [outcome("g", "a", i, dup=1 if i == 0 else 0) for i in range(3)]
    s = summarize(run_of(items))
    assert gate(s, GateConfig(max_duplicate_runs=0), "duplicate_runs").status is F


def test_hard_count_gate_with_no_breach_needs_enough_trials_to_pass() -> None:
    few = summarize(run_of([outcome("g", "a", i) for i in range(3)]))
    many = summarize(run_of([outcome("g", f"a{i}", 0) for i in range(12)]))
    cfg = GateConfig(max_duplicate_runs=0)
    assert gate(few, cfg, "duplicate_runs").status is I
    assert gate(many, cfg, "duplicate_runs").status is P


def test_infrastructure_failures_are_counted_apart_from_success_rate() -> None:
    items = [outcome("g", f"a{i}", 0) for i in range(12)]
    items.append(outcome("g", "a99", 0, ok=False, status=JobStatus.TIMED_OUT))
    g = summarize(run_of(items)).group("g")
    assert g is not None
    assert g.infrastructure_failures == {"timed_out": 1}
    assert g.trials == 13 and g.finished == 12 and g.successes == 12
    assert gate(summarize(run_of(items)), GateConfig(), "infrastructure_failures").status is F


def test_latency_gate_is_conservative() -> None:
    fast = bench("g", 20, 20, walls=[1.0 + i / 100 for i in range(20)])
    slow = bench("g", 20, 20, walls=[9.0 + i / 100 for i in range(20)])
    cfg = GateConfig(max_median_latency_seconds=5.0)
    assert gate(fast, cfg, "median_latency").status is P
    assert gate(slow, cfg, "median_latency").status is F
    assert gate(bench("g", 4, 4), cfg, "median_latency").status is I


def test_overall_status_ordering() -> None:
    def mk(status: GateStatus) -> GateResult:
        return GateResult(group="g", gate="x", status=status, observed="", threshold="", reason="")

    assert overall_status([]) is I
    assert overall_status([mk(P), mk(P)]) is P
    assert overall_status([mk(P), mk(I)]) is I
    assert overall_status([mk(P), mk(I), mk(F)]) is F


def test_groups_are_never_pooled() -> None:
    a, b = bench("a", 30, 30), bench("b", 0, 30)
    both = summarize(
        run_of([*a.outcomes, *b.outcomes], [1.0] * 60),
    )
    results = evaluate_gates(both, GateConfig(min_success_rate=0.8))
    by_group = {r.group: r.status for r in results if r.gate == "success_rate"}
    assert by_group == {"a": P, "b": F}


def test_pass_at_k_per_task_then_averaged_over_defined_tasks() -> None:
    items = [outcome("g", "easy", i) for i in range(5)]
    items += [outcome("g", "hard", i, ok=i == 0) for i in range(5)]
    items += [outcome("g", "short", i) for i in range(2)]
    g = summarize(run_of(items), ks=(1, 3, 5)).group("g")
    assert g is not None
    assert g.pass_at_k_tasks == {1: 3, 3: 2, 5: 2}  # the 2-trial task has no pass@3
    assert g.pass_at_k[1] == pytest.approx((1.0 + 0.2 + 1.0) / 3)
    assert g.pass_at_k[5] == pytest.approx(1.0)


# --- comparison against a baseline ---------------------------------------------------


def test_compare_identical_runs_finds_no_change() -> None:
    a = bench("g", 30, 40, false=5)
    c = compare_summaries(a, a, GateConfig())
    assert c.identical_outcomes and not c.job_changes
    assert all(f.verdict != "regression" for f in c.findings)


def test_compare_detects_a_significant_regression_with_adjusted_p() -> None:
    base, cand = bench("g", 38, 40), bench("g", 12, 40)
    cfg = GateConfig(min_success_rate=None)
    c = compare_summaries(base, cand, cfg)
    f = next(x for x in c.findings if x.metric == "success_rate")
    assert f.test.evidence is Evidence.DIFFERENCE and f.verdict == "regression"
    assert f.test.p_adjusted is not None and f.test.p_adjusted < cfg.alpha
    assert c.alpha == 0.05 and c.family_size >= 1


def test_compare_with_small_samples_is_inconclusive() -> None:
    c = compare_summaries(bench("g", 5, 5), bench("g", 0, 5), GateConfig())
    f = next(x for x in c.findings if x.metric == "success_rate")
    assert f.test.evidence is Evidence.INCONCLUSIVE and f.verdict != "regression"


def test_improvement_is_not_a_regression() -> None:
    c = compare_summaries(bench("g", 8, 40), bench("g", 38, 40), GateConfig())
    f = next(x for x in c.findings if x.metric == "success_rate")
    assert f.test.evidence is Evidence.DIFFERENCE and f.verdict != "regression"


def test_job_level_change_is_reported_exactly_without_a_p_value() -> None:
    base = summarize(run_of([outcome("g", "a", 0, eid="ev-1")]))
    cand = summarize(run_of([outcome("g", "a", 0, ok=False, eid="ev-1")]))
    c = compare_summaries(base, cand, GateConfig())
    assert len(c.job_changes) == 1 and not c.identical_outcomes
    job_gate = [g for g in c.gates if g.gate == "job_regressions"]
    assert job_gate and job_gate[0].status is F


def test_changed_inputs_are_unmatched_not_regressions() -> None:
    base = summarize(run_of([outcome("g", "a", 0, eid="ev-1")]))
    cand = summarize(run_of([outcome("g", "a", 0, ok=False, eid="ev-2")]))
    c = compare_summaries(base, cand, GateConfig())
    assert c.unmatched_jobs == 1 and not c.job_changes


def test_missing_baseline_group_is_inconclusive() -> None:
    c = compare_summaries(bench("a", 5, 5), bench("b", 5, 5), GateConfig())
    missing = [g for g in c.gates if g.gate == "baseline_present"]
    assert missing and missing[0].status is I


def test_latency_regression_uses_a_permutation_test_and_ratio() -> None:
    base = bench("g", 20, 20, walls=[1.0 + i / 100 for i in range(20)])
    cand = bench("g", 20, 20, walls=[3.0 + i / 100 for i in range(20)])
    c = compare_summaries(base, cand, GateConfig(max_latency_ratio=1.5))
    f = next(x for x in c.findings if x.metric == "latency")
    assert f.test.method.startswith("permutation") and f.test.evidence is Evidence.DIFFERENCE
    assert any(g.gate == "latency_ratio" and g.status is F for g in c.gates)


def test_baseline_round_trip(tmp_path: Path) -> None:
    s = bench("g", 7, 12, walls=[0.5] * 12)
    path = tmp_path / "baseline.json"
    save_baseline(s, path)
    again = load_baseline(path)
    assert again.digest == s.digest and again.groups == s.groups
    assert again.samples == s.samples
