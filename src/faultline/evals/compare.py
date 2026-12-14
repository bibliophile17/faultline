"""Compare two evaluation records: trace, outcome and persistent side effects."""

from faultline.core.models import Model
from faultline.evals.runner import EvalRecord
from faultline.tracing.compare import TraceDiff, diff_traces, render_diff

OUTCOME_FIELDS = (
    "end",
    "claim",
    "verdict",
    "false_success",
    "steps_done",
    "effects",
    "redundant_effects",
)
SIDE_EFFECT_FINDINGS = frozenset(
    {"duplicate_effect", "unintended_effect", "unexpected_project", "ledger_state_mismatch"}
)


class OutcomeChange(Model):
    field: str
    before: str
    after: str


class RunComparison(Model):
    a: str
    b: str
    same_task: bool
    trace: TraceDiff
    outcome_changes: tuple[OutcomeChange, ...]
    new_violations: tuple[str, ...]  # verifier findings only B has
    resolved_violations: tuple[str, ...]  # verifier findings only A has
    unexpected_side_effects: tuple[str, ...]  # new_violations that are persistent side effects

    @property
    def identical(self) -> bool:
        return (
            self.trace.identical
            and not self.outcome_changes
            and not self.new_violations
            and not self.resolved_violations
        )


def compare_records(a: EvalRecord, b: EvalRecord) -> RunComparison:
    """B is judged against A: what B did that A did not, and the reverse."""
    changes = [
        OutcomeChange(
            field=name, before=str(getattr(a.result, name)), after=str(getattr(b.result, name))
        )
        for name in OUTCOME_FIELDS
        if getattr(a.result, name) != getattr(b.result, name)
    ]
    if a.category != b.category:
        changes.append(OutcomeChange(field="category", before=a.category, after=b.category))
    only_b = tuple(sorted(set(b.result.violations) - set(a.result.violations)))
    only_a = tuple(sorted(set(a.result.violations) - set(b.result.violations)))
    return RunComparison(
        a=a.evaluation_id,
        b=b.evaluation_id,
        same_task=a.task_id == b.task_id and a.scenario.plan == b.scenario.plan,
        trace=diff_traces(a.trace, b.trace),
        outcome_changes=tuple(changes),
        new_violations=only_b,
        resolved_violations=only_a,
        unexpected_side_effects=tuple(v for v in only_b if v.split(":")[0] in SIDE_EFFECT_FINDINGS),
    )


def render_comparison(c: RunComparison, name_a: str = "A", name_b: str = "B") -> str:
    lines = [f"{name_a} ({c.a}) vs {name_b} ({c.b})"]
    if not c.same_task:
        lines.append("  warning: the two runs are not the same task and plan")
    if c.outcome_changes:
        lines.append("  outcome changes:")
        lines += [f"    {o.field}: {o.before} -> {o.after}" for o in c.outcome_changes]
    else:
        lines.append("  outcomes: identical")
    if c.unexpected_side_effects:
        lines.append("  unexpected persistent side effects in " + name_b + ":")
        lines += [f"    {v}" for v in c.unexpected_side_effects]
    if c.resolved_violations:
        lines.append(f"  verifier findings only in {name_a}: {', '.join(c.resolved_violations)}")
    lines.append(render_diff(c.trace, name_a, name_b))
    return "\n".join(lines)
