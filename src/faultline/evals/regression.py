"""Turn a failed evaluation into a repeatable regression case.

A case stores the scenario that failed (task, plan, strategy, budget, seed, explicit fault
schedule, execution conditions), the failure signature, the normalised trace, a candidate
fix and guard scenarios that passed before the fix. Replaying it checks three things:

1. the original failure reproduces, including its trace;
2. with the fix applied the failure does not recur;
3. scenarios that already succeeded still succeed under the fix.

The fix here is a change of context strategy, because the scripted agents contain no bug of
their own: the defect under test is information lost by a compaction policy.
"""

import json
from collections.abc import Sequence
from pathlib import Path

from faultline.context.experiment import End
from faultline.core.models import Claim, Model, Outcome
from faultline.evals.classify import FailureCategory
from faultline.evals.runner import EvalRecord, run_scenario
from faultline.evals.scenario import SCHEMA_VERSION, Scenario
from faultline.tracing.compare import NormalEvent, TraceDiff, diff_traces


class FailureSignature(Model):
    category: FailureCategory
    claim: Claim
    verdict: Outcome
    end: End
    redundant_effects: int
    reissued_ids: tuple[str, ...]
    violations: tuple[str, ...]

    @classmethod
    def of(cls, record: EvalRecord) -> "FailureSignature":
        r = record.result
        return cls(
            category=record.category,
            claim=r.claim,
            verdict=r.verdict,
            end=r.end,
            redundant_effects=r.redundant_effects,
            reissued_ids=r.reissued_ids,
            violations=r.violations,
        )


class Fix(Model):
    """Use `with_strategy` wherever a scenario uses `replace_strategy`."""

    description: str
    replace_strategy: str
    with_strategy: str

    def apply(self, scenario: Scenario) -> Scenario:
        if scenario.strategy != self.replace_strategy:
            return scenario
        return scenario.model_copy(
            update={
                "scenario_id": f"{scenario.scenario_id}.fixed",
                "strategy": self.with_strategy,
                "expected": None,
            }
        )


PINNED_STATE_FIX = Fix(
    description="Compact with pinned-state instead of lossy truncation",
    replace_strategy="truncate",
    with_strategy="pinned",
)


class RegressionCase(Model):
    schema_version: int = SCHEMA_VERSION
    case_id: str
    source_evaluation_id: str
    scenario: Scenario
    signature: FailureSignature
    trace: tuple[NormalEvent, ...]
    fix: Fix
    guards: tuple[Scenario, ...]  # scenarios that completed before the fix and the fix changes


def affected_guards(records: Sequence[EvalRecord], fix: Fix) -> tuple[Scenario, ...]:
    """Completed scenarios whose configuration the fix would change."""
    return tuple(
        r.scenario
        for r in records
        if r.category is FailureCategory.COMPLETED and fix.apply(r.scenario) != r.scenario
    )


def export_case(record: EvalRecord, fix: Fix, guards: Sequence[Scenario], directory: Path) -> Path:
    """Write `<case_id>.json`. Deterministic: the same record gives the same bytes."""
    if record.category is FailureCategory.COMPLETED:
        raise ValueError("only a failed evaluation can become a regression case")
    if fix.apply(record.scenario) == record.scenario:
        raise ValueError("the fix does not change the failing scenario")
    case = RegressionCase(
        case_id=f"reg-{record.evaluation_id[3:]}",
        source_evaluation_id=record.evaluation_id,
        scenario=record.scenario,
        signature=FailureSignature.of(record),
        trace=record.trace,
        fix=fix,
        guards=tuple(guards),
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case.case_id}.json"
    body = json.loads(case.model_dump_json())
    path.write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def load_case(path: Path) -> RegressionCase:
    return RegressionCase.model_validate_json(path.read_text(encoding="utf-8"), strict=False)


class GuardResult(Model):
    scenario_id: str
    category: FailureCategory

    @property
    def intact(self) -> bool:
        return self.category is FailureCategory.COMPLETED


class RegressionResult(Model):
    case_id: str
    original_reproduces: bool  # signature and trace both match the recorded failure
    signature_matches: bool
    trace_diff: TraceDiff  # recorded trace vs the replay
    fixed_category: FailureCategory
    fix_prevents_recurrence: bool
    guards: tuple[GuardResult, ...]

    @property
    def guards_intact(self) -> bool:
        return all(g.intact for g in self.guards)

    @property
    def passed(self) -> bool:
        return self.original_reproduces and self.fix_prevents_recurrence and self.guards_intact


def replay(case: RegressionCase, directory: Path) -> RegressionResult:
    """Re-run the case in fresh run directories under `directory`."""
    original = run_scenario(case.scenario, directory / "original")
    signature_matches = FailureSignature.of(original) == case.signature
    trace_diff = diff_traces(case.trace, original.trace)
    fixed = run_scenario(case.fix.apply(case.scenario), directory / "fixed")
    guards = tuple(
        GuardResult(scenario_id=g.scenario_id, category=r.category)
        for g in case.guards
        for r in [run_scenario(case.fix.apply(g), directory / "guard" / g.scenario_id)]
    )
    return RegressionResult(
        case_id=case.case_id,
        original_reproduces=signature_matches and trace_diff.identical,
        signature_matches=signature_matches,
        trace_diff=trace_diff,
        fixed_category=fixed.category,
        fix_prevents_recurrence=(
            fixed.category is FailureCategory.COMPLETED and fixed.result.redundant_effects == 0
        ),
        guards=guards,
    )
