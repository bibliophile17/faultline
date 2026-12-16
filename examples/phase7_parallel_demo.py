"""Phase 7: parallel evaluation, pass@k, intervals, gates and baseline comparison.

Deterministic scripted agents only. No model, no network. About a minute.

    python examples/phase7_parallel_demo.py [--concurrency 4] [--trials 12]
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.evals.benchmark import load_baseline, save_baseline, summarize
from faultline.evals.benchreport import (
    NOTE,
    render_comparison,
    render_gates,
    render_summary,
    render_timing,
)
from faultline.evals.gates import GateConfig, compare_summaries, evaluate_gates, overall_status
from faultline.evals.parallel import EngineConfig, run_batch
from faultline.evals.suite import curated
from faultline.evals.trials import TaskSpec, plan_trials


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--trials", type=int, default=12)
    args = ap.parse_args()
    wanted = ("clean-pinned", "loss-truncate", "loss-pinned")
    tasks = [TaskSpec(single=s, seeded=True) for s in curated() if s.scenario_id in wanted]
    jobs = plan_trials(tasks, args.trials, base_seed=11)
    cfg = EngineConfig(concurrency=args.concurrency, job_timeout=120)
    gates = GateConfig(min_success_rate=0.5, max_false_success_rate=0.5, max_duplicate_runs=0)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        print(f"{len(jobs)} seeded trials, concurrency {args.concurrency}\n")
        first = run_batch(jobs, root / "run1", cfg)
        summary = summarize(first)
        print(render_summary(summary))
        print("\nabsolute gates:\n" + render_gates(evaluate_gates(summary, gates)))
        print("\n" + render_timing(first.timing))
        save_baseline(summary, root / "baseline.json")
        again = run_batch(jobs, root / "run2", EngineConfig(concurrency=1, job_timeout=120))
        print(
            f"\nrerun at concurrency 1: digest equal = {again.digest == first.digest}"
            "\n(latency differs between the runs because concurrency differs: wall time is "
            "confounded by contention, which the latency rows below reflect)"
        )
        cmp = compare_summaries(load_baseline(root / "baseline.json"), summarize(again), gates)
        print("\ncomparison with saved baseline:\n" + render_comparison(cmp))
        print(f"\noverall gate status: {overall_status(cmp.gates).value}\n\n{NOTE}")


if __name__ == "__main__":
    main()
