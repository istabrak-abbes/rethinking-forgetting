"""The per-input temperature recovery operator T*(x').

The recovery operator (proposal Section 3) is the unique per-input
likelihood-peak temperature::

    T*(x') = argmax_{T>0}  (1/|tau|) sum_t  log pi_T(o_t | s_t)

where ``pi_T(o_t|s_t) = softmax(z_t / T)[o_t]`` and ``z_t`` is the (temperature
independent) logit row the model emits at gold-continuation position ``t``.

Because logits do not depend on T, the whole sweep is computed *analytically*
from a single teacher-forced forward pass per probe item -- no re-decoding.
The objective is concave in ``beta = 1/T`` (it is the log-likelihood of an
exponential-family temperature family), so a 1-D search is exact.

All functions operate on plain numpy ``rows`` -- a list of 1-D logit arrays,
one per gold position -- plus ``gold_ids`` giving the gold token's index inside
each row.  The model wrapper may pass full vocab rows or a top-K compression
(the gold logit must be included for a valid log-partition); both are handled.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def _logsumexp(a: np.ndarray) -> float:
    a = np.asarray(a)
    m = float(np.max(a))
    return m + float(np.log(np.sum(np.exp(a - m))))


def avg_loglik(rows: Sequence[np.ndarray], gold_ids: Sequence[int], T: float) -> float:
    """(1/|tau|) sum_t log pi_T(o_t | s_t) at temperature ``T``."""
    if len(rows) == 0:
        return 0.0
    beta = 1.0 / max(T, 1e-6)
    total = 0.0
    for row, gid in zip(rows, gold_ids):
        scaled = row * beta
        total += scaled[gid] - _logsumexp(scaled)
    return total / len(rows)


def find_optimal_temperature(
    rows: Sequence[np.ndarray],
    gold_ids: Sequence[int],
    grid: Sequence[float],
    refine: bool = True,
) -> Tuple[float, float]:
    """Return ``(T_star, avg_loglik_at_T_star)``.

    Coarse grid search over ``grid`` followed by an optional golden-section
    refinement inside the best grid bracket (valid because the objective is
    unimodal in ``beta = 1/T``).
    """
    if len(rows) == 0:
        return 1.0, 0.0
    grid = sorted(set(float(t) for t in grid if t > 0))
    lls = [avg_loglik(rows, gold_ids, T) for T in grid]
    best_i = int(np.argmax(lls))
    T_best, ll_best = grid[best_i], lls[best_i]

    if not refine:
        return T_best, ll_best

    lo = grid[best_i - 1] if best_i > 0 else grid[0] * 0.5
    # cap at the grid max: beyond it the distribution is ~uniform and a larger
    # "recovery" temperature is meaningless (and a runaway likelihood peak there
    # just signals the probe was not really known).
    hi = grid[best_i + 1] if best_i < len(grid) - 1 else grid[-1]
    T_ref, ll_ref = _golden_section(rows, gold_ids, lo, hi)
    return (T_ref, ll_ref) if ll_ref >= ll_best else (T_best, ll_best)


def _golden_section(rows, gold_ids, lo: float, hi: float, iters: int = 40):
    """Maximise avg_loglik over T in [lo, hi]. Search in beta=1/T (concave)."""
    blo, bhi = 1.0 / hi, 1.0 / lo  # beta domain
    invphi = (np.sqrt(5) - 1) / 2
    c = bhi - invphi * (bhi - blo)
    d = blo + invphi * (bhi - blo)

    def f(beta):
        return avg_loglik(rows, gold_ids, 1.0 / beta)

    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc > fd:
            bhi, d, fd = d, c, fc
            c = bhi - invphi * (bhi - blo)
            fc = f(c)
        else:
            blo, c, fc = c, d, fd
            d = blo + invphi * (bhi - blo)
            fd = f(d)
    beta_star = 0.5 * (blo + bhi)
    return 1.0 / beta_star, f(beta_star)


def sweep(
    rows: Sequence[np.ndarray], gold_ids: Sequence[int], grid: Sequence[float]
) -> List[float]:
    """Full avg-log-likelihood sweep over ``grid`` (for diagnostic plots)."""
    return [avg_loglik(rows, gold_ids, T) for T in grid]
