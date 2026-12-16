from pathlib import Path

import pytest

from faultline.agents.harness import MultiRecord, run_multi
from faultline.agents.suite import multi_curated


@pytest.fixture(scope="session")
def curated_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, MultiRecord]:
    """The curated multi-agent scenarios, run once with real worker processes."""
    root = tmp_path_factory.mktemp("multi")
    return {s.scenario_id: run_multi(s, root / s.scenario_id) for s in multi_curated()}


@pytest.fixture
def run(tmp_path: Path):  # type: ignore[no-untyped-def]
    counter = iter(range(1000))

    def go(**fields: object) -> MultiRecord:
        from faultline.agents.suite import _m

        scenario = _m("t", "t", "g", "completed", **fields)
        return run_multi(scenario, tmp_path / str(next(counter)))

    return go
