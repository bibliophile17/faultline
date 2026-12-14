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

A deterministic scripted agent decides only from a budgeted context, so information lost
in compaction changes what it does. No language model or paid API is involved.

**Token estimate.** `estimate_tokens` is the UTF-8 length of an entry's JSON divided by four,
rounded up. It is deterministic and cheap, and it is **not any model's tokenizer**: budgets
here say nothing about a real context window. Multi-byte text counts more than ASCII.

**Design.** `ContextManager(plan, budget, strategy)` holds the plan and an append-only list
of entries (`intent`, `outcome`, `record`, `note`). Each `append` is atomic. If the result is
over budget the strategy compacts it, the manager compares critical state before and after,
reports the change to an observer, and enforces the budget. The context is saved after every
step with a checksum, so a restarted agent reloads exactly what it had.

Critical state, kept per operation ID: step, latest known state, request IDs, acknowledged
version, and, until the operation is settled, the operation needed to retry it.

| Item | May be compacted? |
| --- | --- |
| Notes (verbose observations) | Dropped freely |
| Committed or failed operation | Intent and outcome merge into one record; payload may go. Step, state, request IDs, version stay |
| Pending, queued, running, interrupted or unknown operation | Never merged or dropped by a preserving strategy |
| Records | Never dropped by `pinned` |

If critical state alone exceeds the budget the manager raises `BudgetExceeded` and leaves the
context unchanged. A strategy that promises preservation but changes critical state raises
`InvariantViolation`. Damaged saved context raises `ContextCorrupted`.

| Strategy | Behaviour when over budget |
| --- | --- |
| `full` | Raises `BudgetExceeded`; drops nothing |
| `pinned` | Drops old notes, then merges settled operations into records |
| `truncate` | Deliberately lossy control: keeps only the newest entries that fit |

**Experiment.** `run_paired` runs the same six-step plan (alternating non-idempotent changelog
appends and version bumps), the same fault schedule and the same note sizes under each arm.
The strategy and budget are the only differences. Faults are `lose_response` (the effect
lands, the agent restarts from its saved context), `crash_after_commit` and
`crash_before_commit`. Each episode ends with the independent verifier. Recorded per episode:
claim, verdict, false success, redundant effects, reissued operation IDs, lost operations,
compactions, peak tokens, budget violations. Compaction and episode events go to the existing
`EventLog` (`context_compacted`, `context_episode`) with tokens before and after, budget,
summarised, retained and lost operation IDs.

**Results** (`python examples\phase5_context_demo.py`, Linux, Python 3.12, fault `s1`
lose_response, budget 1040):

| Strategy | Budget | Claim | Verdict | Redundant | Lost | Peak | Reissued |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 1,000,000 | success | pass | 0 | 0 | 1079 | none |
| pinned | 1040 | success | pass | 0 | 0 | 972 | none |
| truncate | 1040 | success | **fail** | 1 | 1 | 1039 | `s0.2` |
| full | 1040 | failure (budget) | pass | 0 | 0 | 972 | none |

The `truncate` arm is a silent failure: `s0` had committed, compaction dropped it, the agent
reissued it as `s0.2`, the effect is non-idempotent, and the agent then claimed success. The
verifier reports the duplicate. The last row stopped with `BudgetExceeded` and claimed failure
although the environment was correct, so budget errors can also mislead a claim.

Fencing control: a committed operation run again as `s0` leaves 1 effect; run as `s0.2` leaves
2 and the verifier fails it. Fencing is per operation ID and cannot see an invented ID.

Budget sweep with the same schedule (`SILENT` = claimed success, verifier FAIL):

| Strategy | 300 | 500 | 700 | 900 | 1040 | 1200 |
| --- | --- | --- | --- | --- | --- | --- |
| full | budget | budget | budget | budget | budget | pass |
| pinned | pass | pass | pass | pass | pass | pass |
| truncate | fail | fail | fail | fail | SILENT | pass |

Without faults, `truncate` at budgets 560 to 1000 never saw its own commits and reissued
steps until the 24-turn limit (18 to 20 redundant effects); at 1040 and above it passed.

**Limitations.** One synthetic task and a scripted agent: this says nothing about how a language
model behaves under compaction. The silent-failure window (about 1040 here) depends on the
task, the note size and the estimator. Records of settled operations are never dropped, so
context still grows with task length and a long task will exceed any budget. The checksum
detects accidental corruption, not tampering. Windows has not been verified.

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
