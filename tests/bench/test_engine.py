import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from faultline.evals.job import MEASURE_FILE, OUTCOME_FILE
from faultline.evals.outcome import JobStatus
from faultline.evals.parallel import EngineConfig, run_batch, run_jobs
from faultline.evals.suite import curated
from faultline.evals.trials import TaskSpec, derive_seed, plan_trials
from faultline.tracing.events import read_events

POSIX = sys.platform != "win32"


def single(sid: str) -> TaskSpec:
    return TaskSpec(single=next(s for s in curated() if s.scenario_id == sid))


def probe(kind: str, name: str | None = None) -> TaskSpec:
    return TaskSpec(probe=kind, probe_id=name or f"probe-{kind.replace(':', '-')}", group="probe")


def leftover_jobs() -> list[str]:
    if not POSIX:
        return []
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if "faultline.evals.job" in line]


# --- planning ----------------------------------------------------------------------


def test_plan_is_sorted_and_deterministic() -> None:
    tasks = [single("lost-response"), single("clean-pinned"), probe("sleep:0")]
    a, b = plan_trials(tasks, 3, 5), plan_trials(list(reversed(tasks)), 3, 5)
    assert a == b
    assert [(j.group, j.scenario_id, j.trial) for j in a] == sorted(
        (j.group, j.scenario_id, j.trial) for j in a
    )


def test_seeds_depend_on_base_scenario_and_trial_only() -> None:
    assert derive_seed(1, "a", 0) == derive_seed(1, "a", 0)
    assert (
        len(
            {
                derive_seed(1, "a", 0),
                derive_seed(2, "a", 0),
                derive_seed(1, "b", 0),
                derive_seed(1, "a", 1),
            }
        )
        == 4
    )


def test_seeded_trials_get_distinct_schedules_and_no_expected_category() -> None:
    task = TaskSpec(single=curated()[0], seeded=True)
    jobs = plan_trials([task], 12, 3)
    assert all(j.single is not None and j.single.expected is None for j in jobs)
    assert len({j.seed for j in jobs}) == 12
    assert (
        len({json.dumps(j.single.faults, default=str, sort_keys=True) for j in jobs if j.single})
        > 1
    )


def test_repeat_trials_share_an_evaluation_but_not_a_key() -> None:
    jobs = plan_trials([single("clean-pinned")], 3)
    assert len({j.key for j in jobs}) == 3
    assert len({j.single.model_dump_json() for j in jobs if j.single}) == 1


def test_invalid_plans_are_rejected() -> None:
    with pytest.raises(ValueError):
        plan_trials([single("clean-pinned")], 0)
    with pytest.raises(ValueError):
        plan_trials([single("clean-pinned"), single("clean-pinned")], 1)


def test_engine_config_validation() -> None:
    with pytest.raises(ValueError):
        EngineConfig(concurrency=0).check()
    with pytest.raises(ValueError):
        EngineConfig(job_timeout=0).check()


# --- isolation ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def repeated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, object]:
    """Three trials of one scenario, so the three evaluation IDs are identical."""
    jobs = plan_trials([single("lost-response")], 3)
    directory = tmp_path_factory.mktemp("repeat")
    return directory, run_batch(jobs, directory, EngineConfig(concurrency=3, job_timeout=60))


def test_identical_evaluation_ids_still_get_private_everything(repeated) -> None:  # type: ignore[no-untyped-def]
    directory, run = repeated
    eids = {o.evaluation_id for o in run.outcomes}
    assert len(eids) == 1 and len(run.outcomes) == 3
    assert run.timing.max_concurrency > 1  # they genuinely overlapped
    seen_files: set[Path] = set()
    for o in run.outcomes:
        job_dir = directory / o.key
        eval_dir = job_dir / o.evaluation_id
        files = {p.resolve() for p in job_dir.rglob("*") if p.is_file()}
        assert not (files & seen_files), "two jobs share a file"
        seen_files |= files
        for name in ("env.db", "trace.db"):
            assert (eval_dir / name).is_file()
        assert (job_dir / OUTCOME_FILE).is_file() and (job_dir / MEASURE_FILE).is_file()
        assert o.status is JobStatus.COMPLETED


def test_each_trace_holds_only_its_own_job(repeated) -> None:  # type: ignore[no-untyped-def]
    directory, run = repeated
    digests = set()
    for o in run.outcomes:
        events = read_events(directory / o.key / o.evaluation_id / "trace.db")
        job_ids = {e.job_id for e in events}
        assert len(job_ids) >= 1 and events
        digests.add(o.trace_digest)
    assert len(digests) == 1  # same inputs, same deterministic trace, in separate files


def test_job_keys_cannot_collide_in_a_directory(tmp_path: Path) -> None:
    jobs = plan_trials([probe("sleep:0")], 1)
    run_batch(jobs, tmp_path)
    with pytest.raises(FileExistsError):
        run_batch(jobs, tmp_path)


def test_duplicate_keys_in_one_batch_are_refused(tmp_path: Path) -> None:
    job = plan_trials([probe("sleep:0")], 1)[0]
    with pytest.raises(ValueError):
        asyncio.run(run_jobs((job, job), tmp_path))


# --- determinism, concurrency, measurements ----------------------------------------


def mixed() -> list[TaskSpec]:
    return [
        single("clean-pinned"),
        single("lost-response"),
        single("crash-after-commit"),
        probe("sleep:0.2"),
    ]


def test_digest_is_identical_at_concurrency_one_and_four(tmp_path: Path) -> None:
    jobs = plan_trials(mixed(), 2, 9)
    serial = run_batch(jobs, tmp_path / "a", EngineConfig(concurrency=1, job_timeout=60))
    parallel = run_batch(jobs, tmp_path / "b", EngineConfig(concurrency=4, job_timeout=60))
    assert serial.digest == parallel.digest
    assert serial.outcomes == parallel.outcomes
    assert serial.timing.max_concurrency == 1
    assert 1 < parallel.timing.max_concurrency <= 4
    assert (tmp_path / "a" / "manifest.json").read_bytes() == (
        tmp_path / "b" / "manifest.json"
    ).read_bytes()
    assert not leftover_jobs()


def test_results_come_back_in_plan_order_not_finish_order(tmp_path: Path) -> None:
    tasks = [probe("sleep:0.8", "a-slow"), probe("sleep:0", "b-fast")]
    jobs = plan_trials(tasks, 1)
    run = run_batch(jobs, tmp_path, EngineConfig(concurrency=2, job_timeout=30))
    assert [o.scenario_id for o in run.outcomes] == ["a-slow", "b-fast"]


def test_concurrency_limit_is_respected(tmp_path: Path) -> None:
    jobs = plan_trials([probe("sleep:0.3", f"p{i}") for i in range(6)], 1)
    run = run_batch(jobs, tmp_path, EngineConfig(concurrency=2, job_timeout=30))
    assert run.timing.max_concurrency == 2 and run.timing.concurrency_limit == 2


def test_measurements_are_kept_out_of_deterministic_artifacts(tmp_path: Path) -> None:
    jobs = plan_trials([single("clean-pinned")], 2)
    run = run_batch(jobs, tmp_path, EngineConfig(concurrency=2, job_timeout=60))
    manifest = (tmp_path / "manifest.json").read_text()
    for banned in ("wall_seconds", "cpu_seconds", "max_concurrency", "estimated_token_units"):
        assert banned not in manifest
        assert banned not in run.outcomes[0].model_dump_json()
    for o in run.outcomes:
        record = json.loads((tmp_path / o.key / o.evaluation_id / "record.json").read_text())
        assert "wall_seconds" not in json.dumps(record) and "cpu_seconds" not in json.dumps(record)
    timing = json.loads((tmp_path / "timing.json").read_text())
    assert timing["wall_seconds"] > 0 and len(timing["measurements"]) == 2
    assert all(m["wall_seconds"] > 0 for m in timing["measurements"])


def test_token_units_are_labelled_as_estimates_not_money() -> None:
    from faultline.evals import measure

    doc = measure.__doc__ or ""
    assert "not money" in doc
    names = " ".join(measure.Measurement.model_fields) + " ".join(measure.BatchTiming.model_fields)
    for word in ("cost", "price", "dollar", "usd", "money"):
        assert word not in names.lower()


# --- partial failure, timeout, cancellation -----------------------------------------


def test_crash_hang_and_garbage_do_not_disturb_neighbours(tmp_path: Path) -> None:
    tasks = [
        single("clean-pinned"),
        probe("crash"),
        probe("hang"),
        probe("garbage"),
        probe("sleep:0.1"),
    ]
    jobs = plan_trials(tasks, 1)
    started = time.perf_counter()
    run = run_batch(jobs, tmp_path, EngineConfig(concurrency=5, job_timeout=4))
    assert time.perf_counter() - started < 30
    by = {o.scenario_id: o for o in run.outcomes}
    assert by["probe-crash"].status is JobStatus.CRASHED
    assert by["probe-hang"].status is JobStatus.TIMED_OUT
    assert by["probe-garbage"].status is JobStatus.INVALID_OUTPUT
    assert by["probe-sleep-0.1"].status is JobStatus.COMPLETED
    assert by["clean-pinned"].status is JobStatus.COMPLETED and by["clean-pinned"].success
    for bad in ("probe-crash", "probe-hang", "probe-garbage"):
        assert not by[bad].success and by[bad].claim is None and by[bad].verdict is None
    assert not leftover_jobs()


def test_a_failed_job_is_never_counted_as_a_success_claim(tmp_path: Path) -> None:
    from faultline.evals.benchmark import summarize

    run = run_batch(plan_trials([probe("crash")], 1), tmp_path)
    g = summarize(run).group("probe")
    assert g is not None and g.success_claims == 0 and g.false_success_rate is None
    assert g.infrastructure_failures == {"crashed": 1} and g.success_rate == 0.0


def test_cancel_stops_running_and_pending_jobs(tmp_path: Path) -> None:
    jobs = plan_trials([probe("hang", f"h{i}") for i in range(4)], 1)

    async def go() -> object:
        cancel = asyncio.Event()
        task = asyncio.ensure_future(
            run_jobs(jobs, tmp_path, EngineConfig(concurrency=2, job_timeout=60), cancel)
        )
        await asyncio.sleep(1.5)
        cancel.set()
        return await asyncio.wait_for(task, 30)

    run = asyncio.run(go())
    statuses = [o.status for o in run.outcomes]  # type: ignore[attr-defined]
    assert statuses == [JobStatus.CANCELLED] * 4
    details = {o.detail for o in run.outcomes}  # type: ignore[attr-defined]
    assert details == {"cancelled while running", "cancelled before it started"}
    assert not leftover_jobs()


def test_cancelling_the_whole_batch_task_leaves_no_processes(tmp_path: Path) -> None:
    jobs = plan_trials([probe("hang", f"h{i}") for i in range(2)], 1)

    async def go() -> None:
        task = asyncio.ensure_future(
            run_jobs(jobs, tmp_path, EngineConfig(concurrency=2, job_timeout=60))
        )
        await asyncio.sleep(1.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    time.sleep(0.3)
    assert not leftover_jobs()


def test_engine_is_usable_from_a_thread(tmp_path: Path) -> None:
    box: list[object] = []
    t = threading.Thread(
        target=lambda: box.append(run_batch(plan_trials([probe("sleep:0")], 1), tmp_path))
    )
    t.start()
    t.join(60)
    assert len(box) == 1


# --- termination must not stall the event loop ------------------------------------------


def slow_kill(delay: float, calls: list[tuple[int, int]]):  # type: ignore[no-untyped-def]
    """A stand-in for a blocking `taskkill`: really kills, but only after `delay` seconds."""
    from faultline.evals import proc

    real = proc.kill_tree

    def kill(pid: int) -> None:
        calls.append((pid, threading.get_ident()))
        time.sleep(delay)
        real(pid)

    return kill


async def _heartbeat(stop: asyncio.Event, gaps: list[float]) -> None:
    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(0.02)
        now = time.perf_counter()
        gaps.append(now - last)
        last = now


def _run_with_slow_kill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, offload: bool
) -> tuple[list[float], list[tuple[int, int]], list[JobStatus]]:
    from faultline.evals import parallel

    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(parallel, "kill_tree", slow_kill(1.5, calls))
    monkeypatch.setattr(parallel, "kill_is_blocking", lambda: offload)
    jobs = plan_trials([probe("hang"), single("clean-pinned"), probe("sleep:0.2")], 1)
    gaps: list[float] = []

    async def go() -> list[JobStatus]:
        stop = asyncio.Event()
        beat = asyncio.ensure_future(_heartbeat(stop, gaps))
        run = await run_jobs(jobs, tmp_path, EngineConfig(concurrency=3, job_timeout=3))
        stop.set()
        await beat
        return [o.status for o in run.outcomes]

    return gaps, calls, asyncio.run(go())


def test_blocking_kill_runs_off_the_loop_and_does_not_stall_other_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gaps, calls, statuses = _run_with_slow_kill(monkeypatch, tmp_path, offload=True)
    assert len(calls) == 1, "the hanging worker is terminated exactly once"
    assert calls[0][1] != threading.get_ident(), "kill ran on the event-loop thread"
    assert max(gaps) < 0.75, f"event loop stalled for {max(gaps):.2f}s during termination"
    by = dict(zip(["clean-pinned", "probe-hang", "probe-sleep-0.2"], statuses, strict=False))
    assert by["probe-hang"] is JobStatus.TIMED_OUT
    assert by["clean-pinned"] is JobStatus.COMPLETED
    assert by["probe-sleep-0.2"] is JobStatus.COMPLETED
    assert not leftover_jobs()


def test_the_stall_check_is_sensitive_to_inline_blocking_kills(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Control: the same scenario with the kill left inline does stall the loop."""
    gaps, calls, _ = _run_with_slow_kill(monkeypatch, tmp_path, offload=False)
    assert calls[0][1] == threading.get_ident()
    assert max(gaps) > 1.0


def test_windows_is_the_platform_that_offloads(monkeypatch: pytest.MonkeyPatch) -> None:
    from faultline.evals.proc import kill_is_blocking

    monkeypatch.setattr(sys, "platform", "win32")
    assert kill_is_blocking() is True
    monkeypatch.setattr(sys, "platform", "linux")
    assert kill_is_blocking() is False


def test_cancelling_during_a_slow_kill_still_finishes_the_kill_and_reaps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from faultline.evals import parallel

    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(parallel, "kill_tree", slow_kill(1.0, calls))
    monkeypatch.setattr(parallel, "kill_is_blocking", lambda: True)
    jobs = plan_trials([probe("hang")], 1)

    async def go() -> None:
        task = asyncio.ensure_future(run_jobs(jobs, tmp_path, EngineConfig(job_timeout=60)))
        await asyncio.sleep(1.5)
        task.cancel()
        await asyncio.sleep(0.2)  # the kill thread is now mid-sleep
        task.cancel()  # a second cancellation must not abandon cleanup
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert len(calls) == 1
    time.sleep(0.3)
    assert not leftover_jobs()
