"""Phase 6: evaluation suite, trace comparison and failure-to-regression workflow.

Deterministic scripted agents only. No language model, no network. Takes about a minute.

    python examples/phase6_eval_demo.py                     # print the report
    python examples/phase6_eval_demo.py --out DIR           # also write report.json and report.md
    python examples/phase6_eval_demo.py --export-case DIR   # also write the regression case
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.evals.compare import compare_records, render_comparison
from faultline.evals.regression import (
    PINNED_STATE_FIX,
    affected_guards,
    export_case,
    load_case,
    replay,
)
from faultline.evals.report import build_report, render_report
from faultline.evals.runner import EvalRecord, run_scenario
from faultline.evals.suite import curated, random_family, run_suite

FIX = PINNED_STATE_FIX
PAIRS = (
    ("loss-truncate", "loss-pinned"),
    ("loss-truncate-tight", "loss-pinned-tight"),
    ("clean-pinned", "lost-response"),
)


def find(records: tuple[EvalRecord, ...], scenario_id: str) -> EvalRecord:
    return next(r for r in records if r.scenario.scenario_id == scenario_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--export-case", type=Path)
    args = parser.parse_args()

    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        print("Running the suite (this takes about a minute)...\n")
        records = run_suite((*curated(), *random_family()), work / "suite")

        print("== 1. Reproducibility ==")
        again = run_scenario(find(records, "loss-truncate").scenario, work / "again")
        first = find(records, "loss-truncate")
        print(
            "loss-truncate run twice: "
            f"same evaluation ID {first.evaluation_id == again.evaluation_id}, "
            f"same trace digest {first.trace_digest == again.trace_digest} "
            f"({first.trace_digest}), same result {first.result == again.result}\n"
        )

        print("== 2. Failed trace -> regression test ==")
        failed = find(records, "loss-truncate")
        guards = affected_guards(records, FIX)
        case_dir = args.export_case or work / "cases"
        path = export_case(failed, FIX, guards, case_dir)
        print(
            f"exported {path.name} from {failed.evaluation_id} ({failed.category}), "
            f"{len(guards)} guard scenarios"
        )
        result = replay(load_case(path), work / "replay")
        print(f"  original failure reproduces (signature and trace): {result.original_reproduces}")
        print(
            f"  fix prevents recurrence: {result.fix_prevents_recurrence} "
            f"-> {result.fixed_category}"
        )
        print(f"  guards intact: {sum(g.intact for g in result.guards)}/{len(result.guards)}")
        print(f"  regression case passed: {result.passed}\n")

        report = build_report("FAULTLINE Phase 6 evaluation", records, PAIRS, (result,))
        print(render_report(report))
        print("== Detail: the headline failure ==")
        print(
            render_comparison(
                compare_records(find(records, "loss-pinned"), failed), "pinned", "truncate"
            )
        )

        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "report.json").write_text(
                report.model_dump_json(indent=2), encoding="utf-8"
            )
            (args.out / "report.md").write_text(render_report(report), encoding="utf-8")
            print(f"\nwrote {args.out / 'report.json'} and report.md")


if __name__ == "__main__":
    main()
