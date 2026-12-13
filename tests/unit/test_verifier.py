"""Planted false successes and negative cases."""

import sqlite3
from contextlib import closing

import pytest

from faultline.core.models import (
    AgentReport,
    AppendChangelog,
    BumpVersion,
    Claim,
    Episode,
    Outcome,
    TaskSpec,
    ToolRequest,
    Violation,
)
from faultline.environment.store import Environment
from faultline.evals.metrics import silent_failure_rate
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify
from tests.conftest import request_for

V = Violation


def judge(env: Environment, spec: TaskSpec) -> Episode:
    """The agent always claims success; only the environment decides."""
    return Episode(
        report=AgentReport(claim=Claim.SUCCESS), verdict=verify(spec, read_snapshot(env.path))
    )


def found(episode: Episode) -> set[Violation]:
    return {f.violation for f in episode.verdict.findings}


def complete(env: Environment, spec: TaskSpec) -> None:
    for item in spec.intended:
        env.execute(request_for(item))


def test_correct_execution_passes(env: Environment, spec: TaskSpec) -> None:
    complete(env, spec)
    episode = judge(env, spec)
    assert episode.verdict.outcome is Outcome.PASS
    assert not episode.false_success


def test_claim_with_no_work_is_false_success(env: Environment, spec: TaskSpec) -> None:
    episode = judge(env, spec)
    assert episode.false_success
    assert V.MISSING_EFFECT in found(episode)


def test_partial_completion(env: Environment, spec: TaskSpec) -> None:
    env.execute(request_for(spec.intended[0]))
    episode = judge(env, spec)
    assert episode.false_success
    assert {V.MISSING_EFFECT, V.WRONG_VERSION} <= found(episode)


@pytest.mark.parametrize(
    ("index", "state_violation"), [(0, V.WRONG_CHANGELOG), (1, V.WRONG_VERSION)]
)
@pytest.mark.parametrize("same_request_id", [False, True])
def test_duplicate_effect(
    env: Environment,
    spec: TaskSpec,
    index: int,
    state_violation: Violation,
    same_request_id: bool,
) -> None:
    complete(env, spec)
    first = request_for(spec.intended[index])
    again = first if same_request_id else request_for(spec.intended[index])
    if same_request_id:
        env.execute(first)  # a redelivery of one identical request
    env.execute(again)
    episode = judge(env, spec)
    assert episode.false_success
    assert {V.DUPLICATE_EFFECT, state_violation} <= found(episode)


def test_retry_under_a_new_operation_id_is_still_caught(env: Environment, spec: TaskSpec) -> None:
    complete(env, spec)
    env.execute(ToolRequest(operation_id="new-id", operation=BumpVersion(project="app")))
    assert {V.UNINTENDED_EFFECT, V.WRONG_VERSION} <= found(judge(env, spec))


@pytest.mark.parametrize(
    "operation",
    [
        AppendChangelog(project="app", entry="Fix bugs"),  # wrong content
        AppendChangelog(project="other", entry="Fix bug"),  # wrong target
    ],
)
def test_right_id_wrong_effect(
    env: Environment, spec: TaskSpec, operation: AppendChangelog
) -> None:
    env.execute(ToolRequest(operation_id="log", operation=operation))
    env.execute(request_for(spec.intended[1]))
    episode = judge(env, spec)
    assert episode.false_success
    assert {V.UNINTENDED_EFFECT, V.MISSING_EFFECT} <= found(episode)


def test_collateral_damage(env: Environment, spec: TaskSpec) -> None:
    complete(env, spec)
    env.execute(ToolRequest(operation_id="x", operation=BumpVersion(project="other")))
    assert judge(env, spec).false_success


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE projects SET version = 99 WHERE name = 'other'",
        "INSERT INTO changelog (project, entry) VALUES ('app', 'sneaky')",
        "INSERT INTO projects VALUES ('rogue', 0)",
    ],
)
def test_out_of_band_write(env: Environment, spec: TaskSpec, sql: str) -> None:
    complete(env, spec)
    with closing(sqlite3.connect(env.path)) as db, db:
        db.execute(sql)
    episode = judge(env, spec)
    assert episode.false_success
    assert V.LEDGER_STATE_MISMATCH in found(episode)


def test_effect_without_a_request_is_reported_not_crashed(env: Environment, spec: TaskSpec) -> None:
    complete(env, spec)
    with closing(sqlite3.connect(env.path)) as db, db:
        db.execute(
            "INSERT INTO effects (delivery_id, operation) VALUES (999, ?)",
            (BumpVersion(project="app").model_dump_json(),),
        )
    assert V.UNINTENDED_EFFECT in found(judge(env, spec))


def test_rogue_project_is_named(env: Environment, spec: TaskSpec) -> None:
    complete(env, spec)
    with closing(sqlite3.connect(env.path)) as db, db:
        db.execute("INSERT INTO projects VALUES ('rogue', 0)")
    assert V.UNEXPECTED_PROJECT in found(judge(env, spec))


def test_missing_project_is_named(env: Environment, spec: TaskSpec) -> None:
    complete(env, spec)
    with closing(sqlite3.connect(env.path)) as db, db:
        db.execute("DELETE FROM projects WHERE name = 'other'")
    assert V.UNKNOWN_PROJECT in found(judge(env, spec))


def test_rejected_request_has_no_effect(env: Environment, spec: TaskSpec) -> None:
    response = env.execute(ToolRequest(operation_id="log", operation=BumpVersion(project="nope")))
    assert response.error == "unknown project"
    assert read_snapshot(env.path).effects == ()
    assert judge(env, spec).false_success


@pytest.mark.parametrize(
    "sql", ["DELETE FROM changelog", "UPDATE effects SET operation = '{}'", "DELETE FROM effects"]
)
def test_append_only_triggers(env: Environment, spec: TaskSpec, sql: str) -> None:
    complete(env, spec)
    with closing(sqlite3.connect(env.path)) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute(sql)


def test_existing_environment_is_not_overwritten(env: Environment, spec: TaskSpec) -> None:
    with pytest.raises(FileExistsError):
        Environment.create(env.path, spec.initial)


def test_sfr_undefined_without_success_claims(env: Environment, spec: TaskSpec) -> None:
    verdict = verify(spec, read_snapshot(env.path))
    episode = Episode(report=AgentReport(claim=Claim.FAILURE), verdict=verdict)
    rate = silent_failure_rate([episode])
    assert (rate.success_claims, rate.lower, rate.upper) == (0, None, None)
    assert silent_failure_rate([]).lower is None


def test_sfr_counts(env: Environment, spec: TaskSpec) -> None:
    bad = judge(env, spec)
    complete(env, spec)
    rate = silent_failure_rate([bad, judge(env, spec)])
    assert (rate.false_claims, rate.success_claims, rate.lower) == (1, 2, 0.5)
