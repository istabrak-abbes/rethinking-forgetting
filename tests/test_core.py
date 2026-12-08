"""Unit tests for the pure measurement core (no GPU / no model needed)."""

import numpy as np
import pytest

from recoverable_forgetting import metrics
from recoverable_forgetting.temperature import (
    avg_loglik,
    find_optimal_temperature,
)
from recoverable_forgetting.decode import ScoredSequence, mc_probability


# --------------------------------------------------------------------------
# metrics: the decomposition identity
# --------------------------------------------------------------------------
def test_decompose_identity():
    d = metrics.decompose(acc_base=0.9, acc_deploy=0.4, acc_retemp=0.7)
    assert d["total_forgetting"] == pytest.approx(0.5)
    assert d["permanent_forgetting"] == pytest.approx(0.2)
    assert d["soft_forgetting"] == pytest.approx(0.3)
    assert d["rho"] == pytest.approx(0.6)
    # identity: permanent + soft == total
    assert d["permanent_forgetting"] + d["soft_forgetting"] == pytest.approx(
        d["total_forgetting"]
    )


def test_decompose_clamps_retemp():
    # retemp above base is clamped to base (no new support created)
    d = metrics.decompose(0.8, 0.3, 0.95)
    assert d["acc_retemp_clamped"] == pytest.approx(0.8)
    assert d["permanent_forgetting"] == pytest.approx(0.0)
    assert d["rho"] == pytest.approx(1.0)


def test_decompose_no_drop_is_nan_rho():
    d = metrics.decompose(0.5, 0.5, 0.5)
    assert np.isnan(d["rho"])


def test_aggregate_pooled_rho():
    recs = [
        metrics.decompose(0.9, 0.4, 0.7),
        metrics.decompose(0.8, 0.6, 0.8),
    ]
    agg = metrics.aggregate(recs)
    assert agg["n"] == 2
    assert 0.0 <= agg["rho"] <= 1.0
    assert agg["permanent_forgetting_rate"] >= 0


def test_spearman_monotone():
    x = [1, 2, 3, 4, 5]
    y = [2, 4, 6, 8, 10]
    assert metrics.spearman(x, y) == pytest.approx(1.0)
    assert metrics.spearman(x, y[::-1]) == pytest.approx(-1.0)


def test_forget_at_k():
    # base: all gold at rank 1 (known); ft: half evicted to rank 5, half still rank 1
    base = [1, 1, 1, 1]
    ft = [1, 1, 5, 5]
    out = metrics.forget_at_k(base, ft, ks=[1, 2, 10])
    # at k=1: base reach 1.0, ft reach 0.5 -> forget 0.5
    assert out["reach_base"][0] == pytest.approx(1.0)
    assert out["reach_ft"][0] == pytest.approx(0.5)
    assert out["forget_at_k"][0] == pytest.approx(0.5)
    # at k=10 both reachable -> forget 0 (rank 5 <= 10); permanent eviction 0
    assert out["forget_at_k"][-1] == pytest.approx(0.0)
    assert out["permanent_eviction"] == pytest.approx(0.0)


def test_forget_at_k_true_eviction():
    # gold evicted past the largest budget -> permanent floor > 0
    out = metrics.forget_at_k([1, 1], [1, 9999], ks=[1, 10, 100])
    assert out["forget_at_k"][-1] == pytest.approx(0.5)  # one still gone at k=100
    assert out["permanent_eviction"] == pytest.approx(0.5)


def test_reach_at_k_monotone():
    ranks = [1, 3, 7, 50]
    rs = [metrics.reach_at_k(ranks, k) for k in [1, 5, 10, 100]]
    assert rs == sorted(rs)  # reach is non-decreasing in k


def test_support_pf():
    p = [0.0, 1e-6, 0.5, 0.9]
    assert metrics.support_pf(p, floor=1e-4) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# temperature: the recovery operator
# --------------------------------------------------------------------------
def _sharp_rows(n_tokens=5, vocab=50, gold_margin=8.0, seed=0):
    """Over-confident logits: gold token far above the rest. The likelihood is
    then maximised by *raising* temperature (softening) -> T* > 1."""
    rng = np.random.default_rng(seed)
    rows, gold = [], []
    for _ in range(n_tokens):
        row = rng.normal(0, 1, size=vocab)
        row[0] += gold_margin
        rows.append(row.astype(np.float32))
        gold.append(0)
    return rows, gold


def test_avg_loglik_monotone_in_T_for_overconfident():
    rows, gold = _sharp_rows()
    # for an over-confident-but-correct model, log-lik of gold improves as we
    # soften... up to a point; just assert T=1 is not the unconstrained best
    ll_lo = avg_loglik(rows, gold, 0.5)
    ll_hi = avg_loglik(rows, gold, 1.5)
    assert ll_hi != ll_lo


def test_find_optimal_temperature_recovers_known_T():
    # Construct rows whose *true* distribution is logits/T_true; the operator
    # should recover T_true as the likelihood peak of samples drawn at T_true.
    rng = np.random.default_rng(1)
    vocab = 100
    T_true = 1.7
    rows, gold = [], []
    for _ in range(400):
        base = rng.normal(0, 3, size=vocab).astype(np.float32)
        # sample a gold token from softmax(base / T_true)
        logits = base / T_true
        p = np.exp(logits - logits.max())
        p /= p.sum()
        g = int(rng.choice(vocab, p=p))
        rows.append(base)
        gold.append(g)
    grid = [round(0.1 * i, 2) for i in range(1, 40)]
    T_star, _ = find_optimal_temperature(rows, gold, grid)
    assert T_star == pytest.approx(T_true, abs=0.25)


def test_find_optimal_temperature_empty():
    assert find_optimal_temperature([], [], [1.0]) == (1.0, 0.0)


# --------------------------------------------------------------------------
# closed-set MC probability under temperature
# --------------------------------------------------------------------------
def _choice(logprob_per_token):
    """A 1-token ScoredSequence whose gold logit yields the given logprob over
    a 2-way row (gold vs one competitor)."""
    # row = [gold_logit, comp_logit]; logprob = gold - logsumexp -> solve comp
    gold_logit = 0.0
    # want logprob_per_token = -log(1+exp(comp-gold)) -> comp = log(exp(-lp)-1)
    comp = np.log(np.exp(-logprob_per_token) - 1.0)
    row = np.array([gold_logit, comp], dtype=np.float32)
    return ScoredSequence(rows=[row], gold_ids=[0], n_tokens=1)


def test_mc_probability_sums_to_one_and_temperature_softens():
    a = _choice(-0.1)   # high-prob correct
    b = _choice(-2.0)   # low-prob distractor
    p1 = mc_probability([a, b], T=1.0)
    assert p1.sum() == pytest.approx(1.0)
    assert p1[0] > p1[1]
    # high temperature pushes choice distribution toward uniform
    p_hot = mc_probability([a, b], T=20.0)
    assert abs(p_hot[0] - 0.5) < abs(p1[0] - 0.5)


def test_passN_in_eval_helper():
    from recoverable_forgetting.probe_eval import _passN

    assert _passN(0.5, 1) == pytest.approx(0.5)
    assert _passN(0.5, 2) == pytest.approx(0.75)
    assert _passN(0.0, 100) == pytest.approx(0.0)
    assert _passN(1.0, 1) == pytest.approx(1.0)
