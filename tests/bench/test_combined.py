"""Multi-agent scenarios through the parallel engine, benchmark, baseline and gates."""

from pathlib import Path

import pytest

from faultline.agents.suite import _m, multi_curated
from faultline.evals.benchmark import BenchSummary, load_baseline, save_baseline, summarize
from faultline.evals.gates import GateConfig, GateStatus, compare_summaries, evaluate_gates
from faultline.evals.parallel import BatchRun, EngineConfig, run_batch
from faultline.evals.trials import EvalJob, TaskSpec, plan_trials

Batch = tuple[tuple[EvalJob, ...], Path, BatchRun]
CFG = EngineConfig(concurrency=4, job_timeout=60)


def seeded(policy: str) -> TaskSpec:
    scenario = _m(f"seed-{policy}", "seeded", f"seeded-{policy}", "completed", parent=policy)
    return TaskSpec(multi=scenario, seeded=True)


@pytest.fixture(scope="module")
def batch(tmp_path_factory: pytest.TempPathFactory) -> Batch:
    root = tmp_path_factory.mktemp("combined")
    jobs = plan_trials([seeded("trusting"), seeded("verifying")], 12, base_seed=4)
    return jobs, root, run_batch(jobs, root / "a", CFG)


def test_multi_agent_jobs_run_in_parallel_with_private_state(batch: Batch) -> None:
    _jobs, root, run = batch
    assert len(run.outcomes) == 24 and run.timing.max_concurrency > 1
    assert all(o.kind == "multi" and o.status.value == "completed" for o in run.outcomes)
    dbs = {p.resolve() for p in (root / "a").rglob("env.db")}
    assert len(dbs) == 24  # one environment per trial


def test_seeded_trials_differ_so_the_benchmark_has_something_to_measure(batch: Batch) -> None:
    _, _, run = batch
    assert len({o.seed for o in run.outcomes}) == 24
    assert len({o.evaluation_id for o in run.outcomes}) > 1


def test_parallel_digest_matches_a_rerun_at_other_concurrency(batch: Batch) -> None:
    jobs, root, run = batch
    serial = run_batch(jobs, root / "b", EngineConfig(concurrency=2, job_timeout=60))
    assert serial.digest == run.digest and serial.outcomes == run.outcomes


def test_summary_groups_are_separate_and_report_sample_sizes(batch: Batch) -> None:
    _, _, run = batch
    s = summarize(run, ks=(1, 3, 5))
    assert [g.group for g in s.groups] == ["seeded-trusting", "seeded-verifying"]
    for g in s.groups:
        assert g.trials == 12 and g.finished == 12
        assert g.success_interval is not None and g.success_interval.method.startswith("wilson")
        assert g.pass_at_k_tasks[5] == 1  # one task, twelve trials


def test_candidate_equal_to_baseline_is_clean_and_gated_by_sample_size(
    batch: Batch, tmp_path: Path
) -> None:
    _, _root, run = batch
    base = summarize(run)
    path = tmp_path / "base.json"
    save_baseline(base, path)
    again = load_baseline(path)
    cmp = compare_summaries(again, base, GateConfig())
    assert cmp.identical_outcomes and not cmp.job_changes
    gates = evaluate_gates(base, GateConfig(max_infrastructure_failures=0, max_duplicate_runs=0))
    assert all(g.status in (GateStatus.PASS, GateStatus.FAIL) for g in gates)


def test_a_weakened_candidate_is_detected_exactly_at_job_level(tmp_path: Path) -> None:
    protected = _m("dup", "forgetful", "dups", "completed", faults={}, protection=True)
    from faultline.agents.scenario import ChildBehavior
    from faultline.context.experiment import Fault

    kw = {"faults": {"s1": Fault.LOSE_RESPONSE}, "children": {"api": ChildBehavior(forgetful=True)}}
    good = _m("dup", "forgetful", "dups", "completed", protection=True, **kw)
    bad = good.model_copy(update={"protection": False})
    assert protected.scenario_id == good.scenario_id
    a = summarize(run_batch(plan_trials([TaskSpec(multi=good)], 1), tmp_path / "a", CFG))
    b = summarize(run_batch(plan_trials([TaskSpec(multi=bad)], 1), tmp_path / "b", CFG))
    cmp = compare_summaries(a, b, GateConfig())
    # Different inputs (protection changed): not a like-for-like job, so not a job change ...
    assert cmp.unmatched_jobs == 1 and not cmp.job_changes
    # ... but the candidate's absolute gates still catch the duplicate.
    gate = [
        g for g in evaluate_gates(b, GateConfig(max_duplicate_runs=0)) if g.gate == "duplicate_runs"
    ]
    assert gate[0].status is GateStatus.FAIL


def test_curated_multi_suite_runs_through_the_engine(tmp_path: Path) -> None:
    tasks = [TaskSpec(multi=m) for m in multi_curated()]
    run = run_batch(plan_trials(tasks, 1), tmp_path, CFG)
    expected = {m.scenario_id: m.expected for m in multi_curated()}
    assert {o.scenario_id: o.category for o in run.outcomes} == expected
    s = summarize(run)
    claims = {g.group: g for g in s.groups}
    assert claims["ma-claims"].false_success == 1 and claims["ma-claims"].success_claims == 1
    assert claims["ma-duplicates"].duplicate_runs == 2
    # Tiny groups: every statistical gate must say INCONCLUSIVE rather than PASS.
    rates = [
        g for g in evaluate_gates(s, GateConfig(min_success_rate=0.5)) if g.gate == "success_rate"
    ]
    assert rates and all(g.status is GateStatus.INCONCLUSIVE for g in rates)


def test_summary_type_is_json_serialisable(batch: Batch) -> None:
    _, _, run = batch
    s = summarize(run)
    assert BenchSummary.model_validate_json(s.model_dump_json()).digest == s.digest
