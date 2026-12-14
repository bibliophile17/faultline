"""Paired runs: identical task and faults, different context strategy."""

from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.context.experiment import Fault, run_episode
from faultline.context.manager import FullHistory, PinnedState, Strategy, Truncate

FAULTS = {"s1": Fault.LOSE_RESPONSE, "s3": Fault.CRASH_AFTER_COMMIT}
ARMS: tuple[tuple[Strategy, int], ...] = (
    (FullHistory(), 1_000_000),
    (PinnedState(), 650),
    (Truncate(), 650),
    (FullHistory(), 650),
)


def main() -> None:
    print("strategy  budget   end              verdict  redundant  lost  peak")
    for strategy, budget in ARMS:
        with TemporaryDirectory() as directory:
            r = run_episode(Path(directory), strategy, budget, faults=FAULTS)
        print(
            f"{r.strategy:<9} {r.budget:<8} {r.end:<16} {r.verdict:<8} "
            f"{r.redundant_effects:<10} {r.lost_operations:<5} {r.peak_tokens}"
        )


if __name__ == "__main__":
    main()
