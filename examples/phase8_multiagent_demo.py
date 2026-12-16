"""Phase 8: multi-agent coordination scenarios, scripted and deterministic.

python examples/phase8_multiagent_demo.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.agents.harness import run_multi
from faultline.agents.suite import multi_curated


def main() -> None:
    print(
        f"{'scenario':<28}{'category':<24}{'claim':<9}{'verdict':<8}{'done':>5}{'ops':>5}"
        f"{'retry':>6}{'dup':>4}{'blocked':>8}"
    )
    with TemporaryDirectory() as tmp:
        for s in multi_curated():
            r = run_multi(s, Path(tmp) / s.scenario_id)
            x = r.result
            flag = "" if r.matches_expected else "  MISMATCH"
            print(
                f"{s.scenario_id:<28}{r.category.value:<24}{x.claim.value:<9}"
                f"{x.verdict.value:<8}{x.steps_done:>5}{x.operations:>5}{x.retries_used:>6}"
                f"{x.redundant_effects:>4}{x.duplicates_blocked:>8}{flag}"
            )
    print(
        "\nThe single-ID gate only covers requests that pass through it; this is not "
        "exactly-once execution."
    )


if __name__ == "__main__":
    main()
