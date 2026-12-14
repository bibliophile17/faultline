"""Phase 5: paired context-strategy experiments with a deterministic scripted agent.

Nothing here involves a language model. Token counts are bytes / 4, not a real tokenizer.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.context.experiment import (
    Arm,
    End,
    EpisodeResult,
    Fault,
    fencing_control,
    run_paired,
)
from faultline.context.manager import FullHistory, PinnedState, Truncate
from faultline.core.models import Outcome
from faultline.tracing.events import EventKind, read_events

FAULTS = {"s1": Fault.LOSE_RESPONSE}  # s1's effect lands, the agent restarts from disk
BUDGET = 1040  # a budget at which the lossy control forgets a committed step
HEADER = f"{'strategy':<9} {'budget':>8}  {'end':<16} {'claim':<8} {'verdict':<8} "
HEADER += f"{'false-ok':<8} {'redundant':>9} {'lost':>4} {'peak':>5}  reissued ids"


def row(r: EpisodeResult) -> str:
    return (
        f"{r.strategy:<9} {r.budget:>8}  {r.end:<16} {r.claim:<8} {r.verdict:<8} "
        f"{r.false_success!s:<8} {r.redundant_effects:>9} {r.lost_operations:>4} "
        f"{r.peak_tokens:>5}  {','.join(r.reissued_ids) or '-'}"
    )


def fencing() -> None:
    print("1. Fencing control: one committed operation, run again")
    with TemporaryDirectory() as directory:
        f = fencing_control(Path(directory))
    print(f"   same operation ID  s0   -> effects in environment: {f.effects_after_same_id}")
    print(f"   new operation ID   s0.2 -> effects in environment: {f.effects_after_new_id}")
    print(f"   independent verifier: {f.verdict.upper()}   reissued: {', '.join(f.reissued_ids)}")
    print("   Per-ID fencing blocked the first retry and could not see the second.\n")


def paired() -> None:
    schedule = {step: fault.value for step, fault in FAULTS.items()}
    print(f"2. Paired run: same plan, same faults {schedule}, only the strategy varies")
    arms: tuple[Arm, ...] = (
        (FullHistory(), 1_000_000),
        (PinnedState(), BUDGET),
        (Truncate(), BUDGET),
        (FullHistory(), BUDGET),
    )
    with TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.db"
        results = run_paired(arms, faults=FAULTS, trace=trace)
        events = read_events(trace)
    print("   " + HEADER)
    for r in results:
        print("   " + row(r))
    print("   Rows 1-2 pass. Row 3 claimed success over a duplicated effect (a silent failure).")
    print("   Row 4 ran out of budget, claimed failure, yet the environment was correct.\n")
    print("3. Trace of the lossy arm (context_compacted events)")
    lossy = [e for e in events if e.kind is EventKind.CONTEXT_COMPACTED and e.data["lost"]]
    for e in lossy[:3]:
        d = e.data
        print(
            f"   {d['strategy']}: {d['tokens_before']} -> {d['tokens_after']} tokens "
            f"(budget {d['budget']}), notes dropped {d['notes_dropped']}, "
            f"lost [{d['lost']}], retained [{d['retained']}]"
        )
    print()


def sweep() -> None:
    print("4. Budget sweep with the same fault schedule (6-step task)")
    budgets = (300, 500, 700, 900, BUDGET, 1200)
    print(f"   {'strategy':<9} " + "  ".join(f"{b:>6}" for b in budgets))
    for name, make in (("full", FullHistory), ("pinned", PinnedState), ("truncate", Truncate)):
        cells = []
        for r in run_paired(tuple((make(), b) for b in budgets), faults=FAULTS):
            if r.end is End.BUDGET:
                cells.append("budget")
            elif r.false_success:
                cells.append("SILENT")
            else:
                cells.append(r.verdict.value if r.verdict is not Outcome.PASS else "pass")
        print(f"   {name:<9} " + "  ".join(f"{c:>6}" for c in cells))
    print("   budget = stopped with BudgetExceeded; SILENT = claimed success, verifier FAIL")


def main() -> None:
    fencing()
    paired()
    sweep()


if __name__ == "__main__":
    main()
