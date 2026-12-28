"""Finite-sample rollout curves and paired, block-level inference."""

import math

import numpy as np

BOOTSTRAP_SEED = 18122637


def success_curve(outcomes, limit=None):
    """Sample k of n actual rollouts without replacement, for ONE fixed case."""
    if not outcomes or any(x not in (0, 1) for x in outcomes):
        raise ValueError("A nonempty vector of binary trajectory outcomes is required")
    n, c = len(outcomes), sum(outcomes)
    if limit is None:
        limit = n
    if not 1 <= limit <= n:
        raise ValueError("Requested k exceeds recorded draws")
    result = []
    for k in range(1, limit + 1):
        subsets = math.comb(n, k)
        result.append(((subsets - math.comb(n - c, k)) / subsets, math.comb(c, k) / subsets))
    return result


def interval(values, level=0.95, *, strata=1):
    """Resample entire independent units, with pairing preserved by differencing first."""
    data = np.array(values, dtype=float).reshape(strata, -1)
    if data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Need at least two complete units per stratum")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.zeros(20_000)
    for stratum in data:
        ids = rng.integers(len(stratum), size=(len(boot), len(stratum)))
        boot += stratum[ids].mean(axis=1) / strata
    tail = (1 - level) / 2
    return tuple(map(float, np.quantile(boot, [tail, 1 - tail])))


def exact_sign_flip_p(values):
    """Exact two-sided randomization p-value over all 2^C sign flips of paired differences."""
    data = np.array(list(values), dtype=float)
    if data.ndim != 1 or not 2 <= len(data) <= 18 or not np.isfinite(data).all():
        raise ValueError("Need between 2 and 18 finite paired cluster differences")
    c = len(data)
    sums = np.array([data[0]], dtype=float)
    for value in data[1:]:
        sums = np.concatenate((sums + value, sums - value))
    observed = abs(float(sums[0]) / c)
    return float(np.mean(np.abs(sums) / c >= observed - 1e-12))


def _betacf(a, b, x):
    """Modified Lentz continued fraction for the regularized incomplete beta function."""
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b) = P(Bin(a+b-1, x) >= a) for integers a, b."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _binom_lower(k, n, tail):
    """Solve P(Bin(n, p) >= k) == tail for 1 <= k <= n."""
    if k == n:
        return tail ** (1.0 / n)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _betainc(k, n - k + 1, mid) < tail:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided Clopper-Pearson (1 - alpha) interval in percentage points (0..100)."""
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, (int, np.integer))
        or not isinstance(n, (int, np.integer))
    ):
        raise ValueError("k and n must be integers")
    k, n = int(k), int(n)
    if n < 1 or not 0 <= k <= n or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("Require 0 <= k <= n, n >= 1, and 0 < alpha < 1")
    tail = alpha / 2.0
    lo = 0.0 if k == 0 else _binom_lower(k, n, tail)
    hi = 1.0 if k == n else 1.0 - _binom_lower(n - k, n, tail)
    return 100.0 * lo, 100.0 * hi

