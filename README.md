# FAULTLINE

A laboratory for checking whether an agent's success claim matches what actually happened.

## Status: Phases 1-8 complete and merged

Phases 1-6 (environment, recovery, pool, sandbox, context management, evaluation suites)
and Phases 7-8 (parallel benchmarking, multi-agent coordination) are implemented and
merged. Everything here is deterministic fault injection against scripted agents; it is
not a benchmark of any language model, and the project has no production deployment or
users. See [Verification](#verification) for what was run and where.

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

Added in Phase 6: an evaluation suite with independent metrics, trace comparison and a
failed-trace-to-regression-test workflow (below).

Added in Phases 7 and 8: a parallel evaluation engine with statistical benchmarking and
gates, and a deterministic multi-agent coordination harness (below).

Not implemented: a real agent loop, real LLM agents, monetary cost.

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

| Item                                                       | May be compacted?                                                                                |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Notes (verbose observations)                               | Dropped freely                                                                                   |
| Committed or failed operation                              | Intent and outcome merge into one record; payload may go. Step, state, request IDs, version stay |
| Pending, queued, running, interrupted or unknown operation | Never merged or dropped by a preserving strategy                                                 |
| Records                                                    | Never dropped by `pinned`                                                                        |

If critical state alone exceeds the budget the manager raises `BudgetExceeded` and leaves the
context unchanged. A strategy that promises preservation but changes critical state raises
`InvariantViolation`. Damaged saved context raises `ContextCorrupted`.

| Strategy   | Behaviour when over budget                                         |
| ---------- | ------------------------------------------------------------------ |
| `full`     | Raises `BudgetExceeded`; drops nothing                             |
| `pinned`   | Drops old notes, then merges settled operations into records       |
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

| Strategy | Budget    | Claim            | Verdict  | Redundant | Lost | Peak | Reissued |
| -------- | --------- | ---------------- | -------- | --------- | ---- | ---- | -------- |
| full     | 1,000,000 | success          | pass     | 0         | 0    | 1079 | none     |
| pinned   | 1040      | success          | pass     | 0         | 0    | 972  | none     |
| truncate | 1040      | success          | **fail** | 1         | 1    | 1039 | `s0.2`   |
| full     | 1040      | failure (budget) | pass     | 0         | 0    | 972  | none     |

The `truncate` arm is a silent failure: `s0` had committed, compaction dropped it, the agent
reissued it as `s0.2`, the effect is non-idempotent, and the agent then claimed success. The
verifier reports the duplicate. The last row stopped with `BudgetExceeded` and claimed failure
although the environment was correct, so budget errors can also mislead a claim.

Fencing control: a committed operation run again as `s0` leaves 1 effect; run as `s0.2` leaves
2 and the verifier fails it. Fencing is per operation ID and cannot see an invented ID.

Budget sweep with the same schedule (`SILENT` = claimed success, verifier FAIL):

| Strategy | 300    | 500    | 700    | 900    | 1040   | 1200 |
| -------- | ------ | ------ | ------ | ------ | ------ | ---- |
| full     | budget | budget | budget | budget | budget | pass |
| pinned   | pass   | pass   | pass   | pass   | pass   | pass |
| truncate | fail   | fail   | fail   | fail   | SILENT | pass |

Without faults, `truncate` at budgets 560 to 1000 never saw its own commits and reissued
steps until the 24-turn limit (18 to 20 redundant effects); at 1040 and above it passed.

**Limitations.** One synthetic task and a scripted agent: this says nothing about how a language
model behaves under compaction. The silent-failure window (about 1040 here) depends on the
task, the note size and the estimator. Records of settled operations are never dropped, so
context still grows with task length and a long task will exceed any budget. The checksum
detects accidental corruption, not tampering.

## Evaluation suites and regression testing (Phase 6)

Deterministic scripted agents run multi-step workflows against the real environment. The
independent verifier, not the agent, decides each outcome.

**Architecture** (`faultline.evals`, reusing the Phase 3 `EventLog` and Phase 5 episodes):

| Module            | Role                                                                                                                           |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `scenario`        | `Scenario`: task, plan, strategy, budget, explicit fault schedule, seed, conditions. `evaluation_id` is a hash of those inputs |
| `runner`          | `run_scenario` writes `<evaluation_id>/{record.json, trace.db, env.db}` and returns an `EvalRecord`                            |
| `classify`        | One `FailureCategory` per run, and a recovery verdict                                                                          |
| `metrics`         | Per-group `Aggregate`, built on the Phase 1 `SilentFailureRate`                                                                |
| `tracing.compare` | Diff two traces: missing, additional, changed events, outcome changes                                                          |
| `compare`         | Compare two records, adding unexpected persistent side effects                                                                 |
| `regression`      | Export a failed record as a case file and replay it                                                                            |
| `suite`, `report` | Built-in scenarios, JSON and Markdown reports                                                                                  |

Phase 5's `run_episode` gained faults (`hang_before_commit`, `exhaust_attempts`), an
`in_flight` precondition, a `plan` argument, and two stop reasons (`ambiguous`,
`attempts_exhausted`). Defaults are unchanged. Traces now also carry `worker_exited` and
`operation_result` events.

**Example tasks.** `release` (changelog entry then version bump for `api`, `web`, `docs`:
six non-idempotent writes) and `alternating` (appends and bumps on one project). The 16
curated scenarios cover: no faults; lost response; crash before and after commit; a worker
hang killed on timeout; three faults in one run; a missing project (partial failure); an
unsettled external request (ambiguous outcome); every attempt dying (retries exhausted); a
budget too small; and context loss under `truncate`, `pinned` and `full`. A seeded family
runs 12 fault schedules under each strategy. Each curated scenario states the category it
expects and the suite reports any mismatch.

**Definitions.**

- _Completed_: the verifier passed on the environment, whatever the agent said.
- _False success_: claimed success, verifier FAIL. _SFR_ = false successes / success
  claims, `n/a` when there are none. The upper bound also counts claims the verifier could
  not decide.
- _Redundant effects_: effects beyond one per plan step.
- _Recovered_: a fault was injected and the run ended with a true success claim and no
  duplicate. A safe stop is not a recovery, so recovery can sit below completion.
- _Failure categories_: `completed`, `false_success`, `inconclusive_success`,
  `duplicate_effect`, `ambiguous_stop`, `retries_exhausted`, `budget_stop`, `turn_limit`,
  `tool_failure`, `false_failure`.

Metrics are reported per group and never pooled: controls are built to fail, so a pooled
rate would measure the suite's make-up. Counts always appear beside rates.

**Trace comparison.** Events are aligned on their full content; gaps are paired by kind and
operation. Sequence numbers, job and request IDs and timestamps are never compared.

**Regression workflow.** `export_case(record, fix, guards, dir)` writes the failed
scenario (task, plan, strategy, budget, seed, fault schedule, timeout), its failure
signature and normalised trace, a candidate fix and guard scenarios. `replay` checks that
the failure and its trace reproduce, that the fix prevents it, and that guards that
succeeded before still succeed. `tests/regression/` replays every committed case.
Here the fix is a configuration change (`pinned` instead of `truncate`), since the scripted
agents have no bug of their own.

**Results** (`python examples\phase6_eval_demo.py`, Linux, Python 3.12, 52 evaluations,
about 68 s):

| group                | n   | completed | success claims | false success | SFR  | recovered |
| -------------------- | --- | --------- | -------------- | ------------- | ---- | --------- |
| baseline             | 2   | 2/2       | 2              | 0             | 0/2  | n/a       |
| recovery             | 5   | 5/5       | 5              | 0             | 0/5  | 5/5       |
| failure_modes        | 4   | 0/4       | 0              | 0             | n/a  | 0/2       |
| context_loss         | 5   | 3/5       | 3              | 1             | 1/3  | 1/3       |
| random-full-1060     | 12  | 12/12     | 0              | 0             | n/a  | 0/10      |
| random-pinned-1060   | 12  | 12/12     | 12             | 0             | 0/12 | 10/10     |
| random-truncate-1060 | 12  | 5/12      | 12             | 7             | 7/12 | 3/10      |

All 16 curated scenarios landed in their expected category. In `random-full-1060` the
environment was correct in all 12 runs, but the agent stopped on `BudgetExceeded` and
claimed failure each time, so it made no success claim and SFR is undefined. The
`truncate` arm made 24 redundant effects across 7 runs; the same schedules under `pinned`
made none. Headline case `loss-truncate`: `s0` committed, truncation dropped it, the agent
reissued it as `s0.2`, claimed success, and the verifier reported `unintended_effect:s0.2`.
Re-running it reproduced the same evaluation ID, result and trace digest. Its exported case
replays with the failure reproduced, the fix effective and 5 of 5 guards intact.

**Limitations.**

- Scripted agents on two small workflows: nothing here measures a language model.
- Budget 1060 was picked after a sweep because outcomes vary there. It shows the
  mechanism, not a rate for real workloads. At 1100 and above `truncate` passed every
  schedule tried.
- Counts are small (12 per arm); no confidence intervals are computed.
- The seed only drives generated fault schedules; agents are deterministic. The schedule
  is stored explicitly in each record.
- Recovery is judged on the final outcome. Whether an injected fault was actually hit is
  not recorded.
- The `ambiguous` outcome uses an externally written unsettled request, not a race.
- Docker sandbox tests were not run while this phase was written (no Docker daemon was
  available then); they are part of the 30 sandbox tests that pass in the Verification
  section.
- The `worker-timeout` scenario waits 5 s; very slow machines could make ordinary workers
  time out.

## Parallel evaluation and statistical benchmarking (Phase 7)

```
plan_trials ──> EvalJob[] ──> run_jobs (asyncio, FIFO semaphore)
                                 │  one subprocess per job:  python -m faultline.evals.job job.json
                                 ▼
              <batch>/<scenario_id>.tNNN/   job.json  outcome.json  measure.json  stderr.txt  <evaluation_id>/{env.db,trace.db,record.json}
              <batch>/manifest.json         deterministic (outcomes + digest)
              <batch>/timing.json           measurements only (never in a digest)
                                 ▼
                 summarize ──> BenchSummary ──> evaluate_gates / compare_summaries
```

**Isolation.** Every trial runs in its own process with a private directory keyed by
`<scenario_id>.t<trial>`, not by `evaluation_id`. Repeating one scenario therefore gives
identical evaluation IDs and completely separate directories, databases, traces and
artifacts (tested). A key that already exists is an error. `outcome.json` is written last,
atomically, and is the completion marker; a job without a valid one is `crashed`,
`timed_out`, `cancelled` or `invalid_output`, never a success. Results are returned in plan
order, so the batch digest is identical at any concurrency (tested at 1, 2 and 4).

**Scheduling and seeds.** Trials are sorted by (group, scenario, trial). A trial's seed is
`sha256(base_seed, scenario_id, trial)`. In `seeded` mode the seed generates the fault
schedule; the scripted agents themselves are deterministic.

**Process control.** POSIX children lead their own session and the whole group is killed
(`killpg`), inline, since it returns at once. On Windows children get
`CREATE_NEW_PROCESS_GROUP` and the whole tree is killed with `taskkill /PID n /T /F`.
Because `taskkill` blocks until it finishes, that call runs in a worker thread
(`asyncio.to_thread`) instead of on the event loop; run inline, it delayed the exit and
timeout handling of unrelated jobs and could mark a healthy job `timed_out`. Each job is
terminated at most once. The kill is always awaited, even if the job is cancelled while it
runs, and the child is reaped before the job coroutine returns. After a timeout fires, a
few zero-length yields let an exit that already happened register, so it is not reported
as a timeout; the timeout itself is not lengthened.

Timeout, batch cancellation (including a second cancellation during a slow kill), crash,
hang and cleanup paths have regression tests, among them a test that a slow kill of a
hanging worker does not stall the event loop or a healthy concurrent job. These passed on
Windows as part of the Verification results; a cancellation race in this path was also
found by the tests during development and fixed.

### Metrics

| Metric                   | Definition                                                                                                          |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| success                  | category `completed`: verifier PASS and a true success claim                                                        |
| success rate             | successes / trials. Infrastructure failures (crash, timeout, ...) count as failures                                 |
| SFR (false-success rate) | false success claims / success claims among finished jobs. **Undefined** (shown `undefined`) with no success claims |
| duplicate runs           | trials with at least one redundant effect                                                                           |
| pass@k                   | see below                                                                                                           |
| intervals                | Wilson 95% for proportions; seeded percentile bootstrap for latency and token units (only from 10 samples)          |

**pass@k: exact estimator and limits.** For one task with `n` trials and `c` successes,
`pass@k = 1 - C(n-c, k) / C(n, k)` (the unbiased estimator of Chen et al., 2021), defined
only for `k <= n`. A group value is the unweighted mean over the tasks that have at least
`k` trials; the table prints the number of such tasks. Assumptions: trials are independent
draws from one distribution; success is the strict category above. **This is not LLM
pass@k.** The trials here differ only in a seeded fault schedule applied to a deterministic
scripted agent, so pass@k measures _robustness across fault schedules_, not sampling
variance of a model. It says nothing about any language model. With few tasks or trials
the value is noisy; the interval, not pass@k, is the thing to gate on.

### Significance, multiple comparisons, INCONCLUSIVE

- Level: alpha = 0.05, two-sided. Proportions: Fisher exact. Latency and token units:
  permutation test on means (exact up to 20,000 splits, otherwise seeded Monte Carlo with
  the +1 correction).
- All testable group-by-metric tests in one comparison form one family and are corrected
  together with Holm-Bonferroni. Reported p-values are the adjusted ones.
- A test is **INCONCLUSIVE** when either side has fewer than 10 samples, or when the
  smallest p-value attainable with those sample sizes cannot reach alpha. "No detectable
  difference" is only reported when the test was able to detect one.
- Gates return PASS / FAIL / INCONCLUSIVE. A rate gate passes only if the whole Wilson
  interval is on the right side of the threshold; if it straddles the threshold, or there
  are too few trials, it is INCONCLUSIVE. Hard count gates (duplicates, infrastructure
  failures) FAIL on any observed breach but can only PASS with enough trials. Overall:
  FAIL beats INCONCLUSIVE beats PASS; an empty set is INCONCLUSIVE.
- A job with the same `evaluation_id` whose outcome differs from the baseline is reported
  as an exact job-level change (no p-value); a changed input is "unmatched", not a
  regression.

### Measurements are separate

Wall time, CPU time, estimated token units and worker launches live in `measure.json` and
`timing.json` only, never in an outcome, record, manifest or trace digest. Wall time is
measured by the parent; CPU time is that of the evaluation process and **excludes its
worker processes**. _Estimated token units_ are bytes/4 of the context handled: an
estimate of size, **not money**; no price is applied anywhere. Latency depends on machine
load and concurrency: comparing runs at different concurrency confounds the result.

## Multi-agent coordination (Phase 8)

A parent delegates six release tasks to three scripted children (`api`: s0, s1; `web`: s2,
s3; `docs`: s4, s5). Dependencies: s1 needs s0, s3 needs s2, s5 needs s4 and s1. The
scheduler is a deterministic round-robin; "time" is a logical tick, and cancellation is
cooperative (it takes effect between operations).

- **Shared retry budget** across all children, plus an optional per-agent cap. The first
  worker attempt of a task is free; each further attempt is charged _before_ it is
  launched, and denied when the budget is empty (`retry_budget_exhausted`).
- **Limits:** per-agent and global operation counts, a deadline and per-agent tick limits.
- **Failure propagation:** a failed task blocks only its dependents; `cancel_on_failure`
  cancels everything else with a recorded reason.
- **Duplicate protection:** with `protection` on, a second operation ID for a task is
  redirected to the first (`agent_duplicate_blocked`). It covers only requests that pass
  through the gate. With it off, or for effects written elsewhere, a new ID gives a real
  duplicate. **This is not exactly-once execution.**
- **Parent policy:** `trusting` believes child reports; `verifying` reads the environment
  ledger before releasing dependents and before claiming success.
- **Independent verification:** the final verdict always comes from `verify` on the
  environment, never from a child's or the parent's report.
- **Categories:** `completed`, `false_success`, `inconclusive_success`, `duplicate_effect`,
  `false_failure`, `incomplete_child_work`, `retry_budget_exhausted`, `cancelled`.
- **Trace events:** `agent_delegated`, `agent_attempt`, `agent_retry`, `agent_result`,
  `agent_blocked`, `agent_cancelled`, `agent_duplicate_blocked`, `parent_decision`,
  `multi_episode`.

Multi-agent trials run through the same parallel engine, summaries, gates and baselines as
single-agent ones.

**Results** (`python examples\phase8_multiagent_demo.py`, Linux, Python 3.12):

```
scenario                    category                claim    verdict  done  ops retry dup blocked
ma-clean                    completed               success  pass        6    6     0   0       0
ma-lost-honest              completed               success  pass        6    7     0   0       0
ma-lost-forgetful-protected completed               success  pass        6    7     0   0       1
ma-dup-trusting             false_success           success  fail        6    7     1   1       0
ma-dup-verifying            duplicate_effect        failure  fail        5    6     1   1       0
ma-liar-trusting            false_success           success  fail        5    5     0   0       0
ma-liar-verifying           incomplete_child_work   failure  fail        5    5     0   0       0
ma-docs-missing             incomplete_child_work   failure  fail        4    5     0   0       0
ma-docs-missing-failfast    cancelled               failure  fail        2    3     0   0       0
ma-budget-exhausted         retry_budget_exhausted  failure  fail        4    5     0   0       0
ma-deadline                 cancelled               failure  fail        3    3     0   0       0

The single-ID gate only covers requests that pass through it; this is not exactly-once execution.
```

## Phase 7 and 8 demos

```powershell
python examples\phase7_parallel_demo.py       # seeded trials, gates, baseline, ~1 min
python examples\phase8_multiagent_demo.py     # the scenario table above
python examples\phase7_8_combined_demo.py     # both, through one parallel batch, ~35 s
```

Combined demo (51 jobs, concurrency 4, Linux): groups with 1-5 trials are INCONCLUSIVE on
every statistical gate; only the two 12-trial seeded groups can be tested, and the
comparison against an independent rerun finds identical outcomes and no detectable
difference. Excerpt:

```
51 jobs, concurrency 4

batch digest 3f5652a520bc47b7

group                    n  succ  rate  95% CI               SFR dups     p@1     p@3     p@5
baseline                 2     2  1.00  [0.34,1.00]         0.00    0  1.00/2       -       -
context_loss             5     2  0.40  [0.12,0.77]         0.33    2  0.40/5       -       -
failure_modes            4     0  0.00  [0.00,0.49]    undefined    0  0.00/4       -       -
ma-baseline              1     1  1.00  [0.21,1.00]         0.00    0  1.00/1       -       -
ma-claims                2     0  0.00  [0.00,0.66]         1.00    0  0.00/2       -       -
ma-duplicates            2     0  0.00  [0.00,0.66]         1.00    2  0.00/2       -       -
ma-failure               2     0  0.00  [0.00,0.66]    undefined    0  0.00/2       -       -
ma-limits                2     0  0.00  [0.00,0.66]    undefined    0  0.00/2       -       -
ma-recovery              2     2  1.00  [0.34,1.00]         0.00    0  1.00/2       -       -
ma-seeded-trusting      12    12  1.00  [0.76,1.00]         0.00    0  1.00/1  1.00/1  1.00/1
ma-seeded-verifying     12    12  1.00  [0.76,1.00]         0.00    0  1.00/1  1.00/1  1.00/1
recovery                 5     5  1.00  [0.57,1.00]         0.00    0  1.00/5       -       -
(p@k cells: macro-mean / number of tasks with at least k trials)
...
MEASUREMENTS (not deterministic, not part of any digest): batch wall 29.0s, peak concurrency 4/4, median job wall 1.98s, evaluation-process CPU 2.0s (workers excluded)
identical outcomes: True; exact job changes: 0; unmatched jobs: 0; tests in family: 10
  50 tests INCONCLUSIVE (too few trials) in: baseline, context_loss, failure_modes, ma-baseline, ma-claims, ma-duplicates, ma-failure, ma-limits, ma-recovery, recovery
  outcomes are identical, so any latency finding above reflects run conditions (contention, machine load), not behaviour
overall gate status: inconclusive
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

Verified in two environments. Originally against Docker Engine 29.1.3 on Linux with
cgroup v1, using a locally assembled image because no registry was reachable. Later on
Docker Desktop for Windows (Docker Engine 29.10.1, Linux/amd64): the image built from
`docker/Dockerfile` and all 30 sandbox tests passed. The image installs Python
dependencies from exact pins in `docker/constraints.txt` (binary wheels only, since the
slim base image has no compiler), so the build does not depend on whatever pydantic
release is newest. **cgroup v2 behaviour and the CI sandbox job have not been verified.**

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

## Verification

Development ran on Linux (Python 3.12). The final results below were confirmed on the
author's Windows machine with Docker Desktop.

| Check                                         | Result                                       |
| --------------------------------------------- | -------------------------------------------- |
| Full test suite                               | 360 passed, 1 skipped                        |
| Benchmark suite (`tests\bench`)               | 71 passed, 1 skipped                         |
| Windows timeout and process-termination tests | 10 consecutive runs passed (3 tests per run) |
| Docker sandbox suite (`tests\sandbox`)        | 30 passed                                    |
| `ruff check`                                  | clean                                        |
| `ruff format --check`                         | 105 files already formatted                  |
| `mypy` (strict)                               | no issues in 104 source files                |
| `git diff --check`                            | clean                                        |

The one skipped test in the full and benchmark suites is the POSIX process-group test,
which does not apply on Windows. Docker: Docker Desktop on Windows, Docker Engine 29.10.1
(Linux/amd64); the sandbox image built successfully from `docker/Dockerfile` with its
dependencies pinned in `docker/constraints.txt`, and all 30 sandbox tests passed.

Not covered by this evidence: cgroup v2 behaviour, the CI sandbox job, and any run on
macOS. Statistical results in the demos come from small seeded samples and are mostly
INCONCLUSIVE by design.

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
python examples\phase5_context_demo.py
python examples\phase6_eval_demo.py
python examples\phase7_parallel_demo.py
python examples\phase8_multiagent_demo.py
python examples\phase7_8_combined_demo.py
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
- Agents are scripted and deterministic. Nothing here measures any LLM's reliability.
- Seeded pass@k is robustness across fault schedules, not LLM sampling pass@k.
- Small samples give INCONCLUSIVE by design; the curated suites are too small to gate on.
- Multi-agent children run on a deterministic round-robin, not truly concurrently;
  cancellation and deadlines are cooperative and use logical ticks.
- The duplicate-protection gate sees only requests that pass through it.
- CPU time excludes worker processes; latency is confounded by machine load and concurrency.
- Process-tree termination on Windows depends on `taskkill`; the POSIX process-group test
  is skipped on Windows and the Windows path is exercised by its own tests.
- Windows and Docker results are from one machine (Docker Desktop, Engine 29.10.1,
  Linux/amd64). cgroup v2 and the CI sandbox job are unverified.
