# FAULTLINE

A laboratory for checking whether an agent's success claim matches what actually happened.

## Status: Phase 1 (ground truth)

Implemented and tested:

- Typed schemas with operation IDs (logical) and request IDs (attempts)
- SQLite environment with two non-idempotent operations: changelog append and version bump
- Request record and effect ledger
- Read-only snapshot and independent verifier: PASS, FAIL or INCONCLUSIVE
- Silent failure rate as k/n, undefined when n = 0

Not implemented yet: agent runtime, retries, deduplication, fault injection, traces,
recovery, sandboxing, benchmarks.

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
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## Limitations

- The environment runs in the caller's process. Nothing stops in-process code from reading
  the oracle or writing the database. The process boundary arrives in Phase 3.
- Append-only triggers catch accidents, not an attacker with file access.
- Out-of-band writes that leave values unchanged are invisible.
- The order of new changelog entries is not judged.
- Any unsettled request makes the verdict INCONCLUSIVE, even if another violation is certain.
  Nothing settles an orphaned request yet.
- Crash tests cover process death, not power loss.
- One author wrote both the environment and the verifier.
