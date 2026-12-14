import pytest

from faultline.evals.runner import EvalRecord
from faultline.evals.suite import curated, random_family, run_suite


@pytest.fixture(scope="session")
def suite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, EvalRecord]:
    """The curated suite plus three seeds of the random family, run once with real workers."""
    scenarios = (*curated(), *random_family(seeds=(1, 2, 3)))
    records = run_suite(scenarios, tmp_path_factory.mktemp("suite"))
    return {r.scenario.scenario_id: r for r in records}
