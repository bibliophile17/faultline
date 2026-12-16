"""Phases 7 and 8 together: single- and multi-agent scenarios, one parallel batch,
baseline comparison, gates and a reproducible report.

    python examples/phase7_8_combined_demo.py [--concurrency 4]
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.agents.suite import _m, combined_tasks
from faultline.evals.benchmark import summarize
from faultline.evals.benchreport import (
    NOTE,
    render_comparison,
    render_gates,
    render_summary,
    render_timing,
)
from faultline.evals.gates import GateConfig, compare_summaries, evaluate_gates, overall_status
from faultline.evals.parallel import EngineConfig, run_batch
from faultline.evals.trials import TaskSpec, plan_trials


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    cfg = EngineConfig(concurrency=args.concurrency, job_timeout=120)
    gates = GateConfig(max_duplicate_runs=0)
    curated_tasks = [t for t in combined_tasks(seeded_multi=False)]
    seeded = [
        TaskSpec(
            multi=_m(f"ma-seeded-{p}", "seeded", f"ma-seeded-{p}", "completed", parent=p),
            seeded=True,
        )
        for p in ("trusting", "verifying")
    ]
    jobs = plan_trials(curated_tasks, 1, 3) + plan_trials(seeded, 12, 3)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = run_batch(jobs, root / "candidate", cfg)
        summary = summarize(run)
        print(f"{len(jobs)} jobs, concurrency {args.concurrency}\n")
        print(render_summary(summary))
        print("\nabsolute gates:\n" + render_gates(evaluate_gates(summary, gates)))
        print("\n" + render_timing(run.timing))
        rerun = summarize(run_batch(jobs, root / "baseline", cfg))
        cmp = compare_summaries(rerun, summary, gates)
        print("\ncandidate vs. an independent rerun used as baseline:\n" + render_comparison(cmp))
        print(f"\noverall gate status: {overall_status(cmp.gates).value}\n\n{NOTE}")


if __name__ == "__main__":
    main()
