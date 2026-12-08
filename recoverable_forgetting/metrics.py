"""The recoverable/permanent forgetting decomposition and its metrics.

Everything here is pure (numpy in, dict out) so it is trivially unit-tested and
reusable outside the LLM pipeline (e.g. on the controlled mechanism model).

Master identity (proposal Section 1)::

    total = acc_base - acc_deploy
          = (acc_base - acc_retemp)   # PERMANENT  -- survives best temperature
          + (acc_retemp - acc_deploy) # SOFT       -- recovered by re-tempering

    rho = soft / total   in [0, 1]   (recovery fraction; ->1 fully recoverable)
    PF  = permanent forgetting rate  (the irreducible residual)
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np

# Below this we treat the denominator (measured drop) as numerically zero and
# report rho as undefined (NaN) rather than dividing by noise.
_EPS = 1e-9


def decompose(acc_base: float, acc_deploy: float, acc_retemp: float) -> Dict[str, float]:
    """Split a single (base, deploy, retemp) accuracy triple.

    ``acc_retemp`` is clamped into ``[acc_deploy, acc_base]`` for reporting:
    re-tempering can never beat the base model (no new support is created) and
    a faithfully chosen T* never underperforms the deploy temperature on the
    calibration objective.  We *report* the raw values too so violations are
    visible rather than hidden.
    """
    total = acc_base - acc_deploy
    clamped = float(np.clip(acc_retemp, acc_deploy, acc_base))
    permanent = acc_base - clamped
    soft = clamped - acc_deploy

    if abs(total) < _EPS:
        rho = float("nan")  # no measured drop -> recovery fraction undefined
    else:
        rho = soft / total

    return {
        "acc_base": float(acc_base),
        "acc_deploy": float(acc_deploy),
        "acc_retemp": float(acc_retemp),
        "acc_retemp_clamped": clamped,
        "total_forgetting": float(total),
        "permanent_forgetting": float(permanent),  # PF (absolute)
        "soft_forgetting": float(soft),
        "rho": float(rho),  # recovery fraction
    }


def aggregate(records: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Aggregate per-probe decompositions into the headline numbers.

    ``rho`` is computed on the *summed* totals (a pooled recovery fraction)
    rather than a mean of per-probe ratios, which is unstable when individual
    denominators are tiny.
    """
    if not records:
        return {}
    base = np.array([r["acc_base"] for r in records], float)
    deploy = np.array([r["acc_deploy"] for r in records], float)
    retemp = np.array([r["acc_retemp_clamped"] for r in records], float)

    total = float(np.mean(base - deploy))
    permanent = float(np.mean(base - retemp))
    soft = float(np.mean(retemp - deploy))
    pooled_total = float(np.sum(base - deploy))
    pooled_soft = float(np.sum(retemp - deploy))
    rho = pooled_soft / pooled_total if abs(pooled_total) > _EPS else float("nan")

    return {
        "n": len(records),
        "acc_base": float(np.mean(base)),
        "acc_deploy": float(np.mean(deploy)),
        "acc_retemp": float(np.mean(retemp)),
        "total_forgetting": total,
        "permanent_forgetting_rate": permanent,  # PF -- the metric the study reports
        "soft_forgetting": soft,
        "rho": rho,
    }


def pf_curve(
    budget_records: Mapping[int, Sequence[Mapping[str, float]]]
) -> Dict[str, List[float]]:
    """PF(N) curve: permanent-forgetting rate as a function of decode budget N.

    ``budget_records`` maps each decode budget N to a list of per-probe
    decompositions measured under best-of-/pass@N decoding.  This is the curve
    that separates methods a single accuracy number cannot (proposal Fig. 2).
    """
    budgets = sorted(budget_records)
    pf, rho, total = [], [], []
    for n in budgets:
        agg = aggregate(budget_records[n])
        pf.append(agg.get("permanent_forgetting_rate", float("nan")))
        rho.append(agg.get("rho", float("nan")))
        total.append(agg.get("total_forgetting", float("nan")))
    return {"budgets": budgets, "pf": pf, "rho": rho, "total_forgetting": total}


def support_pf(correct_prob_deploy: Sequence[float], floor: float = 1e-4) -> float:
    """Support-based permanent forgetting: fraction of probes whose correct
    output has been evicted below a finite decoder's reach.

    This is the temperature-invariant ("hard support") notion of permanent
    forgetting from Section 3: an output driven to (near) zero probability that
    no decode-time knob can bring back.  Complements the accuracy-based PF.
    """
    p = np.asarray(correct_prob_deploy, float)
    return float(np.mean(p < floor))


def reach_at_k(ranks: Sequence[int], k: int) -> float:
    """Fraction of probes whose gold answer is reachable by a top-k decoder
    (rank <= k). Rank is temperature-invariant, so this is a temperature-free
    notion of retained ability at decode budget k."""
    r = np.asarray(ranks, float)
    return float(np.mean(r <= k))


def forget_at_k(
    base_ranks: Sequence[int],
    ft_ranks: Sequence[int],
    ks: Sequence[int],
) -> Dict[str, List[float]]:
    """Reach@k / Forget@k curves over decode budget k.

    Forget@k = Reach@k(base) - Reach@k(ft) is, by the rank-invariance of
    temperature, exactly the PERMANENT (irrecoverable-by-temperature) forgetting
    at a top-k decoder.  ``permanent_eviction`` is the asymptotic floor: probes
    pushed beyond the largest budget (true eviction).
    """
    base_ranks = np.asarray(base_ranks, float)
    ft_ranks = np.asarray(ft_ranks, float)
    ks = sorted(int(k) for k in ks)
    reach_base = [reach_at_k(base_ranks, k) for k in ks]
    reach_ft = [reach_at_k(ft_ranks, k) for k in ks]
    forget = [b - f for b, f in zip(reach_base, reach_ft)]
    kmax = ks[-1] if ks else 1
    # base-known probes evicted beyond the largest budget under the ft model
    known = base_ranks <= kmax
    evicted = float(np.mean((ft_ranks[known] > kmax))) if known.any() else float("nan")
    # area under Forget@k vs log2(k), normalised to [0, range] -> a single scalar
    if len(ks) > 1:
        x = np.log2(np.maximum(ks, 1))
        area = float(np.sum(0.5 * (np.diff(x)) * (np.array(forget[1:]) + np.array(forget[:-1]))))
        auc = area / max(x[-1] - x[0], 1e-9)
    else:
        auc = forget[0]
    return {
        "ks": ks,
        "reach_base": reach_base,
        "reach_ft": reach_ft,
        "forget_at_k": forget,
        "permanent_eviction": evicted,  # Forget@(k->inf): the irreducible floor
        "auc_forget": auc,
    }


def continual_metrics(R, task_names=None) -> Dict:
    """Standard sequential-CL metrics from the R matrix R[i][j] = accuracy on
    task j after training through task i (i,j in 0..N-1; lower-triangular+ is
    defined as we only see task j once we've trained up to it for some metrics).

    - average_accuracy: mean_j R[N-1][j]  (final perf over all tasks)
    - average_forgetting: mean_{j<N-1} ( max_{i>=j} R[i][j] - R[N-1][j] )
    - bwt (backward transfer): mean_{j<N-1} ( R[N-1][j] - R[j][j] )
    """
    R = np.asarray(R, float)
    n = R.shape[0]
    final = R[n - 1]
    avg_acc = float(np.mean(final))
    if n > 1:
        forget = [float(np.max(R[j:, j]) - R[n - 1, j]) for j in range(n - 1)]
        bwt = [float(R[n - 1, j] - R[j, j]) for j in range(n - 1)]
        avg_forget = float(np.mean(forget))
        avg_bwt = float(np.mean(bwt))
    else:
        forget, bwt, avg_forget, avg_bwt = [], [], float("nan"), float("nan")
    return {
        "n_tasks": int(n),
        "task_names": list(task_names) if task_names is not None else None,
        "R": R.tolist(),
        "average_accuracy": avg_acc,
        "average_forgetting": avg_forget,
        "bwt": avg_bwt,
        "per_task_forgetting": forget,
        "per_task_final": final.tolist(),
        "diagonal": [float(R[i, i]) for i in range(n)],  # perf right after learning each
    }


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (used by H4/H5 ordering tests).

    Self-contained so the metrics module has no scipy dependency.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2:
        return float("nan")

    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, float)
        ranks[order] = np.arange(len(a), dtype=float)
        # average ties
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, ranks)
        avg = sums / counts
        return avg[inv]

    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    if denom < _EPS:
        return float("nan")
    return float((rx * ry).sum() / denom)
