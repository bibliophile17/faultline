"""Generated regression cases. Each file in cases/ was exported from a real failed run
(`python examples/phase6_eval_demo.py --export-case tests/regression/cases`).

For every case: the recorded failure still reproduces (signature and trace), the candidate fix
prevents it, and scenarios that succeeded before the fix still succeed under it.
"""

from pathlib import Path

import pytest

from faultline.evals.classify import FailureCategory
from faultline.evals.regression import RegressionCase, load_case, replay

PATHS = sorted((Path(__file__).parent / "cases").glob("*.json"))


@pytest.fixture(scope="module", params=PATHS, ids=lambda p: p.stem)
def case(request: pytest.FixtureRequest) -> RegressionCase:
    return load_case(request.param)


def test_cases_exist() -> None:
    assert PATHS, "no regression cases found"


def test_original_failure_reproduces(case: RegressionCase, tmp_path: Path) -> None:
    result = replay(case, tmp_path)
    assert result.signature_matches, "failure signature changed"
    assert result.trace_diff.identical, "execution trace changed"
    assert case.signature.category is not FailureCategory.COMPLETED


def test_fix_prevents_recurrence_and_successes_stay_successful(
    case: RegressionCase, tmp_path: Path
) -> None:
    result = replay(case, tmp_path)
    assert result.fix_prevents_recurrence, result.fixed_category
    assert result.guards_intact, [g for g in result.guards if not g.intact]
    assert result.guards
