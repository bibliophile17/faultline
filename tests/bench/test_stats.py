import math

import pytest

from faultline.evals import stats
from faultline.evals.stats import Evidence


def test_pass_at_k_matches_the_closed_form() -> None:
    assert stats.pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert stats.pass_at_k(10, 3, 5) == pytest.approx(1 - math.comb(7, 5) / math.comb(10, 5))
    assert stats.pass_at_k(10, 3, 5) == pytest.approx(0.9167, abs=1e-4)


def test_pass_at_k_edges() -> None:
    assert stats.pass_at_k(5, 0, 3) == 0.0
    assert stats.pass_at_k(5, 5, 3) == 1.0
    assert stats.pass_at_k(5, 4, 2) == 1.0  # fewer failures than draws: certain
    assert stats.pass_at_k(4, 1, 4) == 1.0


def test_pass_at_k_is_not_defined_beyond_the_trials_run() -> None:
    with pytest.raises(ValueError):
        stats.pass_at_k(3, 1, 5)
    with pytest.raises(ValueError):
        stats.pass_at_k(3, 4, 1)
    with pytest.raises(ValueError):
        stats.pass_at_k(3, 1, 0)


def test_pass_at_k_never_decreases_with_k() -> None:
    values = [stats.pass_at_k(12, 4, k) for k in range(1, 13)]
    assert values == sorted(values)


def test_wilson_interval_is_clamped_and_ordered() -> None:
    zero, full = stats.wilson_interval(0, 20), stats.wilson_interval(20, 20)
    assert zero is not None and full is not None
    assert zero.low == 0.0 and full.high == 1.0
    mid = stats.wilson_interval(5, 20)
    assert mid is not None and 0.0 < mid.low < 0.25 < mid.high < 1.0
    assert stats.wilson_interval(0, 0) is None


def test_wider_with_fewer_samples() -> None:
    small, large = stats.wilson_interval(5, 10), stats.wilson_interval(50, 100)
    assert small is not None and large is not None
    assert (small.high - small.low) > (large.high - large.low)


def test_bootstrap_is_seeded_and_declines_small_samples() -> None:
    values = [float(i) for i in range(30)]
    a = stats.bootstrap_interval(values, statistic="median", seed=3)
    b = stats.bootstrap_interval(values, statistic="median", seed=3)
    assert a == b and a is not None
    assert a.low <= 14.5 <= a.high
    assert stats.bootstrap_interval(values[:9], seed=3) is None


def test_fisher_known_values() -> None:
    assert stats.fisher_exact(8, 10, 2, 10) == pytest.approx(0.0230, abs=1e-4)
    assert stats.fisher_exact(5, 10, 5, 10) == pytest.approx(1.0)


def test_permutation_exact_and_seeded_monte_carlo() -> None:
    low, high = [1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]
    assert stats.permutation_test(low, high) == pytest.approx(2 / 252, abs=1e-6)
    big_a, big_b = [float(i) for i in range(20)], [float(i) + 30 for i in range(20)]
    first = stats.permutation_test(big_a, big_b, seed=1)
    assert first == stats.permutation_test(big_a, big_b, seed=1)
    assert 0 < first < 0.01  # Monte Carlo with the +1 correction is never exactly zero


def test_holm_adjustment() -> None:
    assert stats.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm_adjust([]) == []
    assert all(0 <= p <= 1 for p in stats.holm_adjust([0.5, 0.9, 0.001]))


def test_small_samples_are_inconclusive_not_a_pass() -> None:
    t = stats.proportion_test("x", 0, 5, 5, 5)  # a dramatic difference, but n=5
    assert t.evidence is Evidence.INCONCLUSIVE
    assert t.p_value is None and "fewer than" in t.reason
    m = stats.mean_test("y", [1.0] * 5, [9.0] * 5)
    assert m.evidence is Evidence.INCONCLUSIVE


def test_sample_too_small_to_ever_reach_alpha_is_inconclusive() -> None:
    t = stats.proportion_test("x", 1, 4, 1, 4, min_samples=2, alpha=0.01)
    assert t.evidence is Evidence.INCONCLUSIVE and t.attainable_p is not None
    assert t.attainable_p >= 0.01 and t.p_value is None


def test_testable_family_is_corrected_together() -> None:
    results = [
        stats.proportion_test("a", 0, 20, 12, 20),
        stats.proportion_test("b", 5, 20, 6, 20),
        stats.proportion_test("c", 1, 4, 4, 4),  # untestable
    ]
    fixed = stats.correct_family(results)
    assert fixed[0].evidence is Evidence.DIFFERENCE
    assert fixed[1].evidence is Evidence.NO_DETECTABLE_DIFFERENCE
    assert fixed[2].evidence is Evidence.INCONCLUSIVE and fixed[2].p_adjusted is None
    assert all("family of 2" in r.reason for r in fixed[:2])
    p_raw = results[0].p_value
    assert p_raw is not None and fixed[0].p_adjusted is not None
    assert fixed[0].p_adjusted >= p_raw


def test_adjustment_can_remove_significance() -> None:
    # Two raw p just under 0.05 are not both significant after correction.
    p = stats.proportion_test("a", 3, 20, 11, 20)
    assert p.p_value is not None and p.p_value < 0.05
    others = [stats.proportion_test(f"o{i}", 3, 20, 11, 20) for i in range(3)]
    fixed = stats.correct_family([p, *others])
    assert all(f.p_adjusted is not None and f.p_adjusted >= f.p_value for f in fixed)  # type: ignore[operator]
