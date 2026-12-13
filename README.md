# FAULTLINE

A laboratory for checking whether an agent's success claim matches what actually happened.

## Status: Phase 3 (async execution)

Verified on Linux, Python 3.12. Windows has not been verified.

- Typed schemas, SQLite environment, two non-idempotent operations, effect ledger
- Independent read-only verifier (PASS, FAIL, INCONCLUSIVE) and silent failure rate
- One worker process per attempt; the parent times out and kills hung workers
- Persistent operation IDs and attempt records
- Attempt states: queued, running, committed, failed, interrupted. `unknown` is a
  result the parent returns when it cannot justify another attempt; it is not stored
- Injected process faults: exit, hang or pause at four named points
- Recovery that observes, fences old attempts and reserves a new one in one transaction

Added in Phase 3 (`WorkerPool`):

- asyncio dispatch with a fixed number of consumers and a bounded queue
- `submit()` blocks when the queue is full, or raises `PoolFull` with `wait=False`
- Cancellation, per-attempt timeout, per-job deadline, drain or cancel on close
- Append-only `events` table, written by the pool only
- Queue wait, run time, attempt duration and worker CPU time

Not implemented: agent loop, trace inspection, diff and replay, policy comparison,
sandboxing, benchmarks, token cost.

## Pool behaviour

- Cancel means stop, fence, then report what the database shows. `cancelled=True` with
  `state=committed` is possible: cancellation does not undo an effect.
- Jobs are shared by `operation_id`. Cancelling one handle cancels the shared job.
- The job deadline starts when a job starts, not while it is queued.
- A database step already running in a thread is finished before cancellation proceeds.
- `worker_cpu_ns` sums only workers that reported it. Crashed or killed workers are
  counted in `unmeasured_workers`, not treated as zero.
- Events are diagnostics. Recovery never reads them; unflushed events are lost if the
  parent dies; failed writes are counted in `dropped_events`.

## Recovery guarantee and its conditions

For one `operation_id` run through `Supervisor`, at most one effect is committed.
This holds only if:

- every writer of that operation uses this protocol,
- the effect and its bookkeeping share one SQLite database and one transaction,
- the database is on a local disk and behaves as SQLite documents.

This is **not** exactly-once: an operation can end with no effect (attempt budget
exhausted, rejected, or unknown). It does not extend to external services or files.
`Environment.execute` (Phase 1) still deduplicates nothing.

## Run (PowerShell)

```powershell
cd D:\faultline
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy
pytest
python examples\phase1_demo.py
python examples\phase2_recovery_demo.py
python examples\phase3_pool_demo.py
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## Limitations

- Workers and parent can open the whole database. Process separation is for crash
  testing, not isolation; nothing enforces the trust boundary yet.
- Crash tests cover process death and kill, not power loss or disk faults.
- Concurrent supervisors for one operation are safe but can interrupt each other.
- A rejected operation is final for that `operation_id`.
- One pool assumes one event loop and one thread. There is no cross-process job queue,
  and queued jobs are not persisted.
- Cancelling the task that is itself running `close()` is not handled or tested.
- The synchronous `Supervisor` records no events.
- Killing the parent does not kill its workers; fencing stops late commits.
- An unfenceable in-flight request (written outside the protocol) stays unknown
  until someone resolves it. There is no resolution tool.
- Append-only triggers catch accidents, not an attacker.
- The verifier does not judge the order of new changelog entries.
- One author wrote the environment, recovery and verifier.
