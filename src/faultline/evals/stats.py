"""Small-sample statistics for evaluation results. Standard library only.

Everything here is an estimate from a finite sample under stated assumptions. Counts and
sample sizes travel with every result, and a comparison that the sample cannot support is
reported as INCONCLUSIVE, never as "no difference" and never as a pass.

Assumptions, in short
---------------------
* Trials are treated as independent draws. Seeded fault schedules are deterministic and
  paired across arms, which is not independent sampling from any real population. Intervals
  describe this suite's sampling, not a deployment.
* Wilson intervals assume independent Bernoulli trials.
* Bootstrap intervals are percentile intervals from a seeded resampler. They are unreliable
  for very small n; callers decline to report them below a minimum sample size.
* Fisher's exact test (proportions) and a permutation test (means) are exact or seeded
  Monte Carlo, so they need no normality assumption.
* When several tests are run together, p-values are adjusted with the Holm-Bonferroni
  step-down procedure, which controls the family-wise error rate at `alpha`.
"""

import itertools
import math
import random
import statistics
from collections.abc import Sequence
from enum import StrEnum

from faultline.core.models import Model

DEFAULT_ALPHA = 0.05  # family-wise significance threshold
DEFAULT_CONFIDENCE = 0.95
MIN_SAMPLES = 10  # smallest per-arm sample for which a comparison is attempted
EXACT_LIMIT = 20_000  # enumerate permutations exactly up to this many; else seeded Monte Carlo
RESAMPLES = 10_000


class Interval(Model):
    low: float
    high: float
    confidence: float
    method: str


class Evidence(StrEnum):
    DIFFERENCE = "difference"  # adjusted p below alpha
    NO_DETECTABLE_DIFFERENCE = "no_detectable_difference"  # adequate sample, not significant
    INCONCLUSIVE = "inconclusive"  # the sample cannot support a conclusion


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator of Chen et al. (2021): 1 - C(n-c, k) / C(n, k).

    n trials of one task, c of them successful, k attempts drawn without replacement.
    Requires 1 <= k <= n; with fewer trials than k the quantity is not estimable.
    """
    if not 0 <= c <= n:
        raise ValueError("need 0 <= c <= n")
    if not 1 <= k <= n:
        raise ValueError("pass@k needs 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _z(confidence: float) -> float:
    return statistics.NormalDist().inv_cdf(0.5 + confidence / 2)


def wilson_interval(
    successes: int, n: int, confidence: float = DEFAULT_CONFIDENCE
) -> Interval | None:
    """Wilson score interval for a proportion. None when n is zero."""
    if not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n")
    if n == 0:
        return None
    z = _z(confidence)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return Interval(
        low=0.0 if successes == 0 else max(0.0, centre - half),
        high=1.0 if successes == n else min(1.0, centre + half),
        confidence=confidence,
        method="wilson",
    )


def _statistic(values: Sequence[float], name: str) -> float:
    return statistics.fmean(values) if name == "mean" else statistics.median(values)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in (0, 100]. Needs at least one value."""
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def bootstrap_interval(
    values: Sequence[float],
    *,
    statistic: str = "mean",
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = 2000,
    seed: int = 0,
    min_samples: int = MIN_SAMPLES,
) -> Interval | None:
    """Seeded percentile bootstrap. None below `min_samples`, where it is not trustworthy."""
    if len(values) < max(2, min_samples):
        return None
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(
        _statistic([values[int(rng.random() * n)] for _ in range(n)], statistic)
        for _ in range(resamples)
    )
    tail = (1 - confidence) / 2
    low = stats[int(tail * resamples)]
    high = stats[min(resamples - 1, int((1 - tail) * resamples))]
    return Interval(low=low, high=high, confidence=confidence, method=f"bootstrap-{statistic}")


def fisher_exact(a_successes: int, a_n: int, b_successes: int, b_n: int) -> float:
    """Two-sided Fisher exact test on a 2x2 table (probabilities not above the observed)."""
    if min(a_n, b_n) <= 0 or not (0 <= a_successes <= a_n and 0 <= b_successes <= b_n):
        raise ValueError("invalid table")
    total_successes = a_successes + b_successes
    n = a_n + b_n
    denominator = math.comb(n, a_n)

    def pmf(x: int) -> float:
        return math.comb(total_successes, x) * math.comb(n - total_successes, a_n - x) / denominator

    observed = pmf(a_successes)
    low = max(0, a_n - (n - total_successes))
    high = min(a_n, total_successes)
    p = sum(q for x in range(low, high + 1) if (q := pmf(x)) <= observed * (1 + 1e-9))
    return min(1.0, p)


def permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    statistic: str = "mean",
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> float:
    """Two-sided permutation test on the difference of means or medians.

    Exact when the number of splits is at most EXACT_LIMIT; otherwise seeded Monte Carlo with
    the +1 correction, so p is never reported as zero.
    """
    if not a or not b:
        raise ValueError("both samples need at least one value")
    pooled = [*a, *b]
    n_a = len(a)
    observed = abs(_statistic(a, statistic) - _statistic(b, statistic))
    tolerance = 1e-12 * max(1.0, observed)

    def extreme(chosen: Sequence[int]) -> bool:
        taken = set(chosen)
        left = [pooled[i] for i in chosen]
        right = [pooled[i] for i in range(len(pooled)) if i not in taken]
        return (
            abs(_statistic(left, statistic) - _statistic(right, statistic)) >= observed - tolerance
        )

    if math.comb(len(pooled), n_a) <= EXACT_LIMIT:
        splits = list(itertools.combinations(range(len(pooled)), n_a))
        return sum(extreme(s) for s in splits) / len(splits)
    rng = random.Random(seed)
    count = sum(extreme(rng.sample(range(len(pooled)), n_a)) for _ in range(resamples))
    return (count + 1) / (resamples + 1)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


class TestResult(Model):
    """One comparison between a baseline arm (a) and a candidate arm (b)."""

    __test__ = False  # not a pytest class

    name: str
    method: str
    n_a: int
    n_b: int
    estimate_a: float | None
    estimate_b: float | None
    p_value: float | None  # None when the sample cannot support a test
    p_adjusted: float | None = None
    alpha: float = DEFAULT_ALPHA
    attainable_p: float | None = None  # smallest p this sample size could ever give
    evidence: Evidence = Evidence.INCONCLUSIVE
    reason: str = ""

    @property
    def direction(self) -> str:
        if self.estimate_a is None or self.estimate_b is None:
            return "unknown"
        if self.estimate_b > self.estimate_a:
            return "higher"
        return "lower" if self.estimate_b < self.estimate_a else "same"


def _result(
    name: str,
    method: str,
    sizes: tuple[int, int],
    estimates: tuple[float | None, float | None],
    alpha: float,
    *,
    p: float | None = None,
    attainable: float | None = None,
    reason: str = "",
) -> TestResult:
    return TestResult(
        name=name,
        method=method,
        n_a=sizes[0],
        n_b=sizes[1],
        estimate_a=estimates[0],
        estimate_b=estimates[1],
        p_value=p,
        alpha=alpha,
        attainable_p=attainable,
        reason=reason,
    )


def proportion_test(
    name: str,
    a_successes: int,
    a_n: int,
    b_successes: int,
    b_n: int,
    *,
    min_samples: int = MIN_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
) -> TestResult:
    """Fisher's exact test, or INCONCLUSIVE when the sizes cannot support a conclusion."""
    method, sizes = "fisher-exact", (a_n, b_n)
    estimates = (
        a_successes / a_n if a_n else None,
        b_successes / b_n if b_n else None,
    )
    if min(a_n, b_n) < min_samples:
        reason = f"fewer than {min_samples} samples in an arm (n={a_n}, {b_n})"
        return _result(name, method, sizes, estimates, alpha, reason=reason)
    attainable = fisher_exact(a_n, a_n, 0, b_n)
    if attainable >= alpha:
        reason = f"even the most extreme outcome could not reach p < {alpha} at n={a_n}, {b_n}"
        return _result(name, method, sizes, estimates, alpha, attainable=attainable, reason=reason)
    p = fisher_exact(a_successes, a_n, b_successes, b_n)
    return _result(name, method, sizes, estimates, alpha, p=p, attainable=attainable)


def mean_test(
    name: str,
    a: Sequence[float],
    b: Sequence[float],
    *,
    statistic: str = "mean",
    min_samples: int = MIN_SAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> TestResult:
    """Permutation test on means (or medians); INCONCLUSIVE below `min_samples` per arm."""
    method, sizes = f"permutation-{statistic}", (len(a), len(b))
    estimates = (
        _statistic(a, statistic) if a else None,
        _statistic(b, statistic) if b else None,
    )
    if min(len(a), len(b)) < min_samples:
        reason = f"fewer than {min_samples} samples in an arm (n={len(a)}, {len(b)})"
        return _result(name, method, sizes, estimates, alpha, reason=reason)
    splits = math.comb(len(a) + len(b), len(a))
    attainable = 2 / splits if splits <= EXACT_LIMIT else 1 / (RESAMPLES + 1)
    if attainable >= alpha:
        reason = f"too few distinct permutations to reach p < {alpha}"
        return _result(name, method, sizes, estimates, alpha, attainable=attainable, reason=reason)
    p = permutation_test(a, b, statistic=statistic, seed=seed)
    return _result(name, method, sizes, estimates, alpha, p=p, attainable=attainable)


def correct_family(results: Sequence[TestResult], alpha: float = DEFAULT_ALPHA) -> list[TestResult]:
    """Holm-adjust every testable result in `results` as one family and set its evidence.

    Results that could not be tested stay INCONCLUSIVE and do not count toward the family
    size. Failing to find a difference with a testable sample is reported as
    NO_DETECTABLE_DIFFERENCE, which is not evidence that the arms are equal.
    """
    testable = [i for i, r in enumerate(results) if r.p_value is not None]
    adjusted = holm_adjust([results[i].p_value for i in testable])  # type: ignore[misc]
    out = list(results)
    for i, p_adj in zip(testable, adjusted, strict=True):
        significant = p_adj < alpha
        out[i] = results[i].model_copy(
            update={
                "p_adjusted": p_adj,
                "alpha": alpha,
                "evidence": Evidence.DIFFERENCE
                if significant
                else Evidence.NO_DETECTABLE_DIFFERENCE,
                "reason": (f"Holm-adjusted p={p_adj:.4f} over a family of {len(testable)} tests"),
            }
        )
    return out
