"""Plain-text rendering of benchmark summaries, gates and baseline comparisons.

Everything printed from `BenchSummary` and gate results is deterministic. Latency and
resource numbers come from `BatchTiming` and are printed in a separate, labelled section.
"""

from faultline.evals.benchmark import BenchSummary
from faultline.evals.gates import Comparison, GateResult
from faultline.evals.measure import BatchTiming
from faultline.evals.stats import DEFAULT_ALPHA

NOTE = (
    f"significance level alpha = {DEFAULT_ALPHA}, Holm-Bonferroni across all tests in one "
    "comparison; fewer than 10 trials, or a p-value that cannot reach alpha, is INCONCLUSIVE. "
    "pass@k here is robustness across seeded fault schedules, not LLM sampling pass@k. "
    "Token units are bytes/4 estimates, not money."
)


def _pct(x: float | None) -> str:
    return "undefined" if x is None else f"{x:.2f}"


def render_summary(s: BenchSummary) -> str:
    lines = [f"batch digest {s.digest}", ""]
    ks = sorted({k for g in s.groups for k in g.pass_at_k})
    head = f"{'group':<22}{'n':>4}{'succ':>6}{'rate':>6}  {'95% CI':<14}{'SFR':>10}{'dups':>5}"
    lines.append(head + "".join(f"{'p@' + str(k):>8}" for k in ks))
    for g in s.groups:
        ci = g.success_interval
        span = f"[{ci.low:.2f},{ci.high:.2f}]" if ci else "n/a"
        row = (
            f"{g.group:<22}{g.trials:>4}{g.successes:>6}{_pct(g.success_rate):>6}  {span:<14}"
            f"{_pct(g.false_success_rate):>10}{g.duplicate_runs:>5}"
        )
        for k in ks:
            value = g.pass_at_k.get(k)
            if value is not None:
                row += f"{value:>6.2f}/{g.pass_at_k_tasks[k]}"
            else:
                row += f"{'-':>8}"
        lines.append(row)
    lines.append("(p@k cells: macro-mean / number of tasks with at least k trials)")
    return "\n".join(lines)


def render_gates(results: list[GateResult] | tuple[GateResult, ...]) -> str:
    return "\n".join(f"  {r.status.value:<14}{r.group:<22}{r.gate:<24}{r.reason}" for r in results)


def render_comparison(c: Comparison) -> str:
    lines = [
        f"identical outcomes: {c.identical_outcomes}; exact job changes: {len(c.job_changes)}; "
        f"unmatched jobs: {c.unmatched_jobs}; tests in family: {c.family_size}"
    ]
    inconclusive = [f for f in c.findings if f.test.evidence.value == "inconclusive"]
    for f in c.findings:
        if f in inconclusive:
            continue
        t = f.test
        p = "-" if t.p_adjusted is None else f"{t.p_adjusted:.4f}"
        lines.append(f"  {f.group:<22}{f.metric:<20}{t.evidence.value:<26}p_adj={p:<8}{f.verdict}")
    if inconclusive:
        groups = sorted({f.group for f in inconclusive})
        lines.append(
            f"  {len(inconclusive)} tests INCONCLUSIVE (too few trials) in: {', '.join(groups)}"
        )
    if c.identical_outcomes:
        lines.append(
            "  outcomes are identical, so any latency finding above reflects run conditions "
            "(contention, machine load), not behaviour"
        )
    for j in c.job_changes:
        lines.append(f"  job change {j}")
    return "\n".join(lines)


def render_timing(t: BatchTiming) -> str:
    walls = sorted(m.wall_seconds or 0.0 for m in t.measurements)
    cpu = sum(m.cpu_seconds or 0.0 for m in t.measurements)
    return (
        "MEASUREMENTS (not deterministic, not part of any digest): "
        f"batch wall {t.wall_seconds:.1f}s, peak concurrency {t.max_concurrency}/"
        f"{t.concurrency_limit}, median job wall {walls[len(walls) // 2]:.2f}s, "
        f"evaluation-process CPU {cpu:.1f}s (workers excluded)"
    )
