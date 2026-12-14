"""Run one scenario and keep everything needed to repeat and audit it."""

from pathlib import Path

from faultline.context.experiment import EpisodeResult, run_episode
from faultline.core.models import Model, Outcome
from faultline.evals.classify import FailureCategory, Recovery, classify, recovery
from faultline.evals.scenario import SCHEMA_VERSION, Scenario, build_plan, evaluation_id
from faultline.tracing.compare import NormalEvent, digest, normalise
from faultline.tracing.events import read_events

RECORD_FILE = "record.json"
TRACE_FILE = "trace.db"
ENVIRONMENT_FILE = "env.db"


class EvalRecord(Model):
    """One evaluation: inputs, verifier results and a reference to the raw trace.

    `trace` is the normalised event list, kept inline so a record can be compared and
    exported without the database. `trace_ref` names the raw trace under the run directory.
    """

    schema_version: int = SCHEMA_VERSION
    evaluation_id: str
    task_id: str
    scenario: Scenario
    result: EpisodeResult
    category: FailureCategory
    recovery: Recovery
    matches_expected: bool | None  # None when the scenario states no expectation
    trace_ref: str
    trace_digest: str
    trace: tuple[NormalEvent, ...]

    @property
    def completed(self) -> bool:
        """Environment truth: the verifier passed, whatever the agent said."""
        return self.result.verdict is Outcome.PASS


def run_scenario(scenario: Scenario, directory: Path) -> EvalRecord:
    """Run in `directory/<evaluation_id>/`, which must not exist yet."""
    eid = evaluation_id(scenario)
    run_dir = directory / eid
    run_dir.mkdir(parents=True)
    plan, absent = build_plan(scenario.plan, scenario.steps)
    result = run_episode(
        run_dir,
        scenario.make_strategy(),
        scenario.budget,
        faults=scenario.faults,
        note_size=scenario.note_size,
        trace=run_dir / TRACE_FILE,
        plan=plan,
        absent=absent,
        in_flight=scenario.in_flight,
        worker_timeout=scenario.worker_timeout,
    )
    trace = normalise(read_events(run_dir / TRACE_FILE))
    category = classify(result)
    record = EvalRecord(
        evaluation_id=eid,
        task_id=scenario.task_id,
        scenario=scenario,
        result=result,
        category=category,
        recovery=recovery(bool(scenario.faults or scenario.in_flight), result),
        matches_expected=None if scenario.expected is None else category == scenario.expected,
        trace_ref=f"{eid}/{TRACE_FILE}",
        trace_digest=digest(trace),
        trace=trace,
    )
    (run_dir / RECORD_FILE).write_text(
        record.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return record
