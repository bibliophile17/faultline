# FAULTLINE

A laboratory for checking whether an agent's success claim matches what actually happened.

## Status: Phase 5 (context compaction experiments)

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
benchmarks, token cost.

## Context compaction (Phase 5)

A deterministic agent decides only from a budgeted context, so information lost in
compaction changes what it does. Token counts are bytes / 4, **not a model tokenizer**.

| Strategy | Behaviour when over budget |
| --- | --- |
| `full` | Raises `BudgetExceeded`; drops nothing |
| `pinned` | Drops old notes, then merges committed and failed operations into records. Pending, unknown and interrupted operations stay verbatim |
| `truncate` | Deliberately lossy control: keeps the newest entries |

Results from the test task (6 steps, one project):

- `pinned` at budget 650 matched unlimited full history on verdict, claim and execution
  count in all five tested fault schedules.
- `truncate` at 650 duplicated effects and hit the turn limit. The verifier failed it.
- With a lost response at `s1`, `truncate` in a narrow budget window (near 1040) claimed
  success over a wrong state. The window depends on this task and the size estimate.
- Budgets of 100 to 250 stopped `pinned` with `BudgetExceeded`, without duplicates.

Operation-ID fencing does not protect an agent that forgets an ID and mints a new one.

These results cover a scripted agent on one synthetic task. They say nothing about how
a language model behaves under compaction. Records of settled operations are never
dropped, so context still grows with task length and a long task will exceed any budget.
The checksum on saved context detects accidental corruption, not deliberate tampering.

```powershell
python examples\phase5_context_demo.py
```

## Sandbox (Phase 4)

`DockerSandbox` runs each command in a new container and removes it afterwards.

- No network, read-only root, no host mounts, UID 65534, no capabilities,
  `no-new-privileges`
- Limits: CPU rate, CPU seconds per process, memory (no swap), process count, wall time,
  output size, and disk as a size-capped `tmpfs` at `/work`
- A database snapshot goes in on stdin and a new one comes out. A run that times out,
  runs out of memory or otherwise fails returns no snapshot, and its state is lost
- Without a Linux Docker daemon that enforces the limits, plus the image, it raises
  `SandboxUnavailable`. It never runs on the host instead

**Out-of-memory detection.** Docker's `OOMKilled` flag can be false when the killed
process is a child of the container's init. A small wrapper in each container also reads
the kernel's `oom_kill` counter. A run is `out_of_memory` if Docker sets its flag, or the
command exited non-zero and the counter is above zero. Exit 137 alone is `failed`. The
wrapper uses some of the memory limit, and code in the sandbox could forge its report, so
the classification is diagnostic, not evidence.

Verified against Docker Engine 29.1.3 on Linux with cgroup v1, using a locally assembled
image because no registry was reachable. **`docker/Dockerfile`, cgroup v2, Docker
Desktop, Windows and the CI sandbox job have not been run.**

```powershell
docker build -f docker/Dockerfile -t faultline-sandbox:0.1 .
$env:FAULTLINE_REQUIRE_DOCKER = "1"   # fail instead of skip when Docker is unavailable
pytest tests\sandbox -v
python examples\phase4_sandbox_demo.py
```

Limits of the sandbox:

- Containers share a kernel. Do not treat this as safe for hostile code.
- The returned database, including its ledger, is produced inside the sandbox. Isolation
  protects the host; it does not make that evidence tamper-proof.
- Snapshots pass through stdin and stdout, so size is bounded by `output_bytes`
  (base64 adds about a third).
- If the parent dies, a container can keep running. `remove_orphans()` removes all
  FAULTLINE containers, so call it only when no run is active.
- `WorkerPool` and `Supervisor` still run workers on the host.
- The base image is pinned by tag, not digest.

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
