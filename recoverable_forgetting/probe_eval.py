"""Evaluation engine: turn (base model, fine-tuned model, probes) into the
recoverable/permanent decomposition and the PF(N) curve.

Two recovery operators are reported (proposal Section 3 + threat T4):

  * ``oracle``  -- per-input T*(x') fit to each probe's gold continuation.
                   Upper bound on how much of the drop is *in principle* soft.
  * ``global``  -- a single T* fit on a calibration split, evaluated on a
                   disjoint test split.  The honest, deployable number; the
                   calib/test gap is reported so over-fitting is visible.

Per-sample correctness ``p_T`` is:
  * MC probes:   closed-set ``softmax_c(seq_loglik_c(T))[answer]`` (analytic).
  * Gen probes:  fraction of sampled completions at ``T`` that the verifier
                 accepts (Monte-Carlo).

The decode budget ``N`` enters as pass@N = ``1 - (1 - p_T) ** N``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import metrics
from .config import ExperimentConfig
from .data.probes import ProbeItem
from .decode import ScoredSequence, mc_probability
from .temperature import find_optimal_temperature


@dataclass
class _ProbeCache:
    """Everything precomputed for one probe item under one model.

    ``mode`` is "closed_mc" (analytic softmax over the choices) or "gen"
    (open-generation accuracy: sample + verify -- the only path that sees
    permanent/support eviction)."""
    mode: str
    choices: List[ScoredSequence] = field(default_factory=list)  # closed_mc
    gold_seq: Optional[ScoredSequence] = None                    # for T* fit
    gen_correct: Dict[float, float] = field(default_factory=dict)  # T -> p_hat


def _passN(p: float, n: int) -> float:
    return float(1.0 - (1.0 - np.clip(p, 0.0, 1.0)) ** n)


class EvalEngine:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    # -- prompt formatting ---------------------------------------------------
    def _fmt(self, model, item: ProbeItem) -> str:
        """Format a probe prompt: chat template (letter-answer MC) or raw cloze."""
        if self.cfg.use_chat_template and item.apply_chat:
            return model.build_prompt(item.prompt, enable_thinking=self.cfg.enable_thinking)
        return item.prompt

    def _eval_path(self, item: ProbeItem) -> str:
        """Accuracy path: open-generation when enabled and supported (a verifier
        exists), else closed-set MC, else generative."""
        if self.cfg.open_generation and item.open_verifier() is not None:
            return "gen"
        return "closed_mc" if item.is_mc else "gen"

    # -- per-model precompute ------------------------------------------------
    def _cache_model(self, model, probes, prompts, per_item_temps) -> List[_ProbeCache]:
        """``per_item_temps[i]`` lists the temperatures at which a generative probe
        ``i`` must be sampled (closed-set MC probes ignore it -- they are
        analytic). Per-item temps avoid an O(n^2) sampling blow-up."""
        caches = []
        for i, item in enumerate(probes):
            mode = self._eval_path(item)
            if mode == "closed_mc":
                choices = [model.score(prompts[i], c) for c in item.choices]
                caches.append(
                    _ProbeCache(mode="closed_mc", choices=choices,
                                gold_seq=choices[item.answer_idx])
                )
            else:
                gold_seq = model.score(prompts[i], item.gold)
                verifier = item.open_verifier()
                mnt = self.cfg.open_max_new_tokens if item.is_mc else self.cfg.max_new_tokens
                gen = {}
                for T in sorted(set(round(t, 4) for t in per_item_temps[i])):
                    comps = model.generate(
                        prompts[i], temperature=T,
                        n=self.cfg.eval_samples_per_probe, max_new_tokens=mnt,
                    )
                    ok = [verifier(c) for c in comps] if verifier else []
                    gen[T] = float(np.mean(ok)) if ok else 0.0
                caches.append(_ProbeCache(mode="gen", gold_seq=gold_seq, gen_correct=gen))
        return caches

    def _base_correct(self, cache: _ProbeCache, item: ProbeItem, T: float) -> bool:
        """Did the base model 'know' this probe?"""
        if cache.mode == "closed_mc":
            ll = [c.seq_loglik(1.0) for c in cache.choices]
            return int(np.argmax(ll)) == item.answer_idx
        return cache.gen_correct.get(round(T, 4), 0.0) >= 0.5

    def _p_correct(self, cache: _ProbeCache, item: ProbeItem, T: float) -> float:
        if cache.mode == "closed_mc":
            return float(mc_probability(cache.choices, T)[item.answer_idx])
        return cache.gen_correct.get(round(T, 4), 0.0)

    # -- main ----------------------------------------------------------------
    def evaluate(self, base_model, ft_model, probes: List[ProbeItem]) -> Dict:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        idx = rng.permutation(len(probes))
        n_calib = int(round(cfg.calib_fraction * len(probes)))
        calib_set = set(idx[:n_calib].tolist())

        # Temperatures we will need to evaluate generative probes at.
        Tdep = cfg.deploy_temperature

        # format prompts once (same tokenizer for base/ft)
        prompts = [self._fmt(ft_model, it) for it in probes]

        # --- fit per-input oracle T*(x') on the fine-tuned model ----------
        # (cheap: analytic from the gold ScoredSequence). Done first so we know
        # every temperature the generative path must sample at.
        ft_gold_cache = [ft_model.score(prompts[i], it.gold) for i, it in enumerate(probes)]
        oracle_T = [
            find_optimal_temperature(s.rows, s.gold_ids, cfg.temperature_grid)[0]
            for s in ft_gold_cache
        ]

        # global T*: maximise summed calib-split gold log-likelihood.
        global_T = self._fit_global_T(ft_gold_cache, calib_set)

        # per-item temperatures: base only needs the deploy temperature; the
        # fine-tuned model needs deploy + global + that item's own oracle T*.
        base_temps = [[Tdep] for _ in probes]
        ft_temps = [[Tdep, global_T, oracle_T[i]] for i in range(len(probes))]

        base_cache = self._cache_model(base_model, probes, prompts, base_temps)
        ft_cache = self._cache_model(ft_model, probes, prompts, ft_temps)
        # reuse the already-scored ft gold sequences for MC consistency
        for c, gs in zip(ft_cache, ft_gold_cache):
            if c.gold_seq is None:
                c.gold_seq = gs

        out = {
            "config": cfg.to_dict(),
            "global_T": global_T,
            "oracle_T_mean": float(np.mean(oracle_T)),
            "n_calib": n_calib,
            "n_test": len(probes) - n_calib,
            "budgets": {},
            "per_probe": [],
            "support_pf": None,
        }

        # base-correct mask: forgetting is only defined on retained abilities.
        base_known = [self._base_correct(base_cache[i], probes[i], Tdep)
                      for i in range(len(probes))]
        keep = [bool(base_known[i]) or not cfg.filter_base_correct
                for i in range(len(probes))]
        out["n_base_correct"] = int(sum(base_known))
        out["n_kept"] = int(sum(keep))
        # persist the kept-probe indices so post-hoc operators (e.g. temporal
        # sampling over training checkpoints) can rebuild the exact probe set
        out["keep_idx"] = [int(i) for i, k in enumerate(keep) if k]

        # support-based PF (temperature invariant): correct mass at deploy.
        p_deploy_correct = [
            self._p_correct(ft_cache[i], probes[i], Tdep)
            for i in range(len(probes)) if keep[i]
        ]
        out["support_pf"] = metrics.support_pf(p_deploy_correct)

        # Forget@k: rank-based, temperature-invariant permanent-forgetting curve
        # (gold reachable under a top-k decoder iff rank <= k). Computed from the
        # cached top-K gold rows. ks = the decode budgets.
        def _rank(cache, item):
            # closed-set MC: rank of the correct choice among the choices (clean);
            # generative: vocab rank of the gold continuation (eviction-sensitive).
            if cache.mode == "closed_mc":
                ll = np.array([c.seq_loglik(1.0) for c in cache.choices])
                return int((ll > ll[item.answer_idx]).sum()) + 1
            return cache.gold_seq.gold_rank() if cache.gold_seq else None

        base_ranks, ft_ranks = [], []
        for i in range(len(probes)):
            if not keep[i]:
                continue
            br, fr = _rank(base_cache[i], probes[i]), _rank(ft_cache[i], probes[i])
            if br is None or fr is None:
                continue
            base_ranks.append(br)
            ft_ranks.append(fr)
        if base_ranks:
            out["forget_at_k"] = metrics.forget_at_k(base_ranks, ft_ranks, cfg.decode_budgets)
            out["gold_rank_base_mean"] = float(np.mean(base_ranks))
            out["gold_rank_ft_mean"] = float(np.mean(ft_ranks))

        # Effect of TEMPERATURE (analytic, closed-set MC probes): sampling
        # accuracy of the fine-tuned model swept over T. Soft forgetting is
        # recovered as T -> T*, while Forget@k (rank) is T-invariant -- the two
        # axes of the decomposition, side by side.
        mc_keep = [i for i in range(len(probes))
                   if keep[i] and ft_cache[i].mode == "closed_mc"]
        if mc_keep:
            sweep_T = sorted({round(float(t), 3) for t in cfg.temperature_grid})
            sweep_T = sweep_T[:: max(1, len(sweep_T) // 20)]  # ~20 points
            acc_ft = [float(np.mean([
                mc_probability(ft_cache[i].choices, T)[probes[i].answer_idx]
                for i in mc_keep])) for T in sweep_T]
            acc_base = float(np.mean([
                mc_probability(base_cache[i].choices, Tdep)[probes[i].answer_idx]
                for i in mc_keep]))
            out["temperature_sweep"] = {
                "temps": sweep_T, "acc_ft": acc_ft, "acc_base_deploy": acc_base,
                "n": len(mc_keep),
            }

        # --- decompose over decode budgets and recovery modes -------------
        for N in cfg.decode_budgets:
            modes = {"oracle": [], "global": [], "global_test": []}
            for i, item in enumerate(probes):
                if not keep[i]:
                    continue
                p_base = self._p_correct(base_cache[i], item, Tdep)
                p_dep = self._p_correct(ft_cache[i], item, Tdep)
                p_or = self._p_correct(ft_cache[i], item, oracle_T[i])
                p_gl = self._p_correct(ft_cache[i], item, global_T)

                rec_or = metrics.decompose(_passN(p_base, N), _passN(p_dep, N), _passN(p_or, N))
                rec_gl = metrics.decompose(_passN(p_base, N), _passN(p_dep, N), _passN(p_gl, N))
                modes["oracle"].append(rec_or)
                modes["global"].append(rec_gl)
                if i not in calib_set:
                    modes["global_test"].append(rec_gl)

                if N == cfg.decode_budgets[0]:
                    out["per_probe"].append(
                        {
                            "probe": item.meta.get("probe", "?"),
                            "is_mc": item.is_mc,
                            "in_calib": i in calib_set,
                            "oracle_T": oracle_T[i],
                            "p_base": p_base,
                            "p_deploy": p_dep,
                            "p_retemp_oracle": p_or,
                            "p_retemp_global": p_gl,
                        }
                    )

            out["budgets"][N] = {
                m: metrics.aggregate(recs) for m, recs in modes.items()
            }

        out["pf_curve"] = {
            m: self._pf_curve_from_budgets(out, m)
            for m in ("oracle", "global", "global_test")
        }

        # The Leak@k test: does ANY sampler recover the correct output within
        # budget? Fraction that none recover = support-eviction floor.
        if cfg.recovery_suite:
            out["recovery_suite"] = self._recovery_suite(ft_model, probes, prompts, keep)
        return out

    def _recovery_suite(self, model, probes, prompts, keep) -> Dict:
        """Large-N best-of-N sampling across temperatures: measure how much
        forgetting any sampler recovers, and the residual it cannot."""
        cfg = self.cfg
        idx = [i for i in range(len(probes))
               if keep[i] and probes[i].open_verifier() is not None]
        rng = np.random.default_rng(cfg.seed)
        if len(idx) > cfg.recovery_max_probes:
            idx = sorted(rng.choice(idx, cfg.recovery_max_probes, replace=False).tolist())

        K = cfg.recovery_n_samples
        best_p = []        # best per-sample correct rate over temps, per probe
        first_hit = []     # samples drawn until the first correct completion
                           # (temps in config order, K per temp); None = never
        per_temp = {round(t, 2): [] for t in cfg.recovery_temps}
        for i in idx:
            v = probes[i].open_verifier()
            rates = []
            hit, drawn = None, 0
            for T in cfg.recovery_temps:
                comps = model.generate(prompts[i], temperature=T, n=K,
                                       max_new_tokens=cfg.open_max_new_tokens,
                                       top_p=cfg.recovery_top_p)
                ok = [bool(v(c)) for c in comps]
                r = float(np.mean(ok)) if comps else 0.0
                if hit is None and any(ok):
                    hit = drawn + ok.index(True) + 1
                drawn += len(comps)
                per_temp[round(T, 2)].append(r)
                rates.append(r)
            best_p.append(max(rates))
            first_hit.append(hit)
        best_p = np.array(best_p)

        out = {
            "n_probes": len(idx),
            "n_samples_per_temp": K,
            "temps": list(cfg.recovery_temps),
            # support-eviction floor under SAMPLING ops only (temp/budget/nucleus)
            "evicted_fraction": float(np.mean(best_p <= 0.0)),
            "reach_curve": {int(N): float(np.mean(1.0 - (1.0 - best_p) ** N))
                            for N in [1, 8, 64, K, 1000, 10000, 1_000_000]},
            "mean_best_persample_p": float(best_p.mean()),
            "per_temp_reach": {t: float(np.mean(np.array(v) > 0)) for t, v in per_temp.items()},
            "per_temp_persample": {t: float(np.mean(v)) for t, v in per_temp.items()},
        }

        # --- inference cost to retrieve: how many samples must the operator
        # draw before a reachable item resurfaces?  Two views: the empirical
        # first-hit position under the actual sequential schedule (temps in
        # config order, K samples each), and the expected cost 1/p at the best
        # temperature (geometric; an oracle-temp lower bound).  Token cost is
        # bounded by samples * open_max_new_tokens.
        reached = best_p > 0
        exp_cost = np.where(reached, 1.0 / np.maximum(best_p, 1e-12), np.inf)
        hits = np.array([h if h is not None else np.nan for h in first_hit], float)
        out["retrieval_cost"] = {
            "per_probe_best_p": [float(x) for x in best_p],
            "per_probe_first_hit_samples": first_hit,
            "budget_samples": K * len(cfg.recovery_temps),
            "max_new_tokens": cfg.open_max_new_tokens,
        }
        if reached.any():
            out["retrieval_cost"].update({
                "first_hit_samples_mean": float(np.nanmean(hits)),
                "first_hit_samples_median": float(np.nanmedian(hits)),
                "expected_samples_mean": float(exp_cost[reached].mean()),
                "expected_samples_median": float(np.median(exp_cost[reached])),
                "expected_samples_quantiles": {
                    str(q): float(np.quantile(exp_cost[reached], q / 100))
                    for q in (25, 50, 75, 90)},
            })

        # --- PROMPT operators: is the support gone, or just the format? -------
        # For the sampling-evicted probes, try few-shot and re-instruction. If
        # they recover the answer, it was format forgetting, not support eviction.
        if cfg.recovery_prompt_ops:
            by_type = {}
            for j in range(len(probes)):
                by_type.setdefault(probes[j].meta.get("probe", "?"), []).append(j)
            fs_p, ri_p = [], []
            fs_hit, ri_hit = [], []   # first-hit sample index within each op's K
            Tp = cfg.recovery_prompt_temp
            for i in idx:
                item = probes[i]; v = item.open_verifier()
                # few-shot: prepend k sibling (prompt, gold) demos
                sibs = [probes[j] for j in by_type.get(item.meta.get("probe", "?"), [])
                        if j != i][: cfg.recovery_n_shot]
                fs_prompt = self._fmt_text(
                    model, item,
                    "".join(f"{s.prompt}{s.gold}\n\n" for s in sibs) + item.prompt)
                # re-instruction: append an explicit answer-format hint
                ri_prompt = self._fmt_text(model, item, item.prompt + self._format_hint(item))
                fcomp = model.generate(fs_prompt, temperature=Tp, n=K,
                                       max_new_tokens=cfg.open_max_new_tokens, top_p=cfg.recovery_top_p)
                rcomp = model.generate(ri_prompt, temperature=Tp, n=K,
                                       max_new_tokens=cfg.open_max_new_tokens, top_p=cfg.recovery_top_p)
                fok = [bool(v(c)) for c in fcomp]
                rok = [bool(v(c)) for c in rcomp]
                fs_p.append(float(np.mean(fok)) if fcomp else 0.0)
                ri_p.append(float(np.mean(rok)) if rcomp else 0.0)
                fs_hit.append(fok.index(True) + 1 if any(fok) else None)
                ri_hit.append(rok.index(True) + 1 if any(rok) else None)
            fs_p, ri_p = np.array(fs_p), np.array(ri_p)
            evicted_samp = best_p <= 0.0
            recoverable_all = (best_p > 0) | (fs_p > 0) | (ri_p > 0)
            out["prompt_ops"] = {
                "n_shot": cfg.recovery_n_shot, "prompt_temp": Tp,
                "fewshot_reach": float(np.mean(fs_p > 0)),
                "reinstruct_reach": float(np.mean(ri_p > 0)),
                # the key numbers: of the sampling-evicted set, how much do
                # prompt ops recover? high -> format forgetting, not eviction.
                "fewshot_recovers_of_evicted": float(np.mean(fs_p[evicted_samp] > 0)) if evicted_samp.any() else 0.0,
                "reinstruct_recovers_of_evicted": float(np.mean(ri_p[evicted_samp] > 0)) if evicted_samp.any() else 0.0,
                # TRUE support-eviction floor: survives sampling AND prompt ops
                "evicted_fraction_all_ops": float(np.mean(~recoverable_all)),
                # cost of prompt-op retrieval for the sampling-evicted set:
                # first-hit sample index within the op's K-sample budget
                "per_probe_fewshot_first_hit": fs_hit,
                "per_probe_reinstruct_first_hit": ri_hit,
            }
            fs_costs = [h for h, e in zip(fs_hit, evicted_samp) if e and h]
            ri_costs = [h for h, e in zip(ri_hit, evicted_samp) if e and h]
            if fs_costs:
                out["prompt_ops"]["fewshot_cost_of_evicted_median"] = \
                    float(np.median(fs_costs))
            if ri_costs:
                out["prompt_ops"]["reinstruct_cost_of_evicted_median"] = \
                    float(np.median(ri_costs))
        return out

    def _fmt_text(self, model, item, text: str) -> str:
        if self.cfg.use_chat_template and item.apply_chat:
            return model.build_prompt(text, enable_thinking=self.cfg.enable_thinking)
        return text

    def _format_hint(self, item) -> str:
        if item.is_mc:
            opts = ", ".join(c.strip() for c in item.choices)
            return f"\n(Answer with exactly one of: {opts}.)"
        return "\n(Give only the final answer.)"

    def _pf_curve_from_budgets(self, out, mode) -> Dict[str, List[float]]:
        budgets = sorted(out["budgets"])
        return {
            "budgets": budgets,
            "pf": [out["budgets"][N][mode]["permanent_forgetting_rate"] for N in budgets],
            "rho": [out["budgets"][N][mode]["rho"] for N in budgets],
            "total_forgetting": [out["budgets"][N][mode]["total_forgetting"] for N in budgets],
        }

    def _fit_global_T(self, ft_gold_cache, calib_set) -> float:
        """Single temperature maximising summed gold log-lik on calib split."""
        calib = [s for i, s in enumerate(ft_gold_cache) if i in calib_set]
        if not calib:
            calib = ft_gold_cache
        # Concatenate all calib gold rows into one big sequence and reuse the
        # 1-D optimiser (the objective is additive across tokens/items).
        rows, gold_ids = [], []
        for s in calib:
            rows.extend(s.rows)
            gold_ids.extend(s.gold_ids)
        if not rows:
            return 1.0
        T, _ = find_optimal_temperature(rows, gold_ids, self.cfg.temperature_grid)
        return T
