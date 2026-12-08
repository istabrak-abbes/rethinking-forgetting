"""Go/no-go gate for the counterfactual-memory pivot (strategy §11).

Reads the branch JSONs produced by ``run_counterfactual`` and computes, per
seed, the counterfactual savings on hidden tests:

  S_tau = C_novice(tau) / C_acquired(tau)

where C(tau) is the smallest restudy budget k whose hidden-test greedy
accuracy reaches tau (log-k interpolated; censored at the max budget if never
reached).  tau defaults to 50% of the acquired branch's own post-A hidden
accuracy (its pre-interference expertise).

GO if any of (over >=3 seeds):
  * geometric-mean savings >= 2 on hidden-comp (or hidden-iid),
  * a novice-vs-acquired divergence that cued Pass@N misses (cued reach
    similar, savings large),
NO-GO if savings ~1 with tight spread.  Prints the verdict; judgement stays
with the reader for borderline cases.

Usage: python -m recoverable_forgetting.analysis.gate [results_dir]
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict


def _cost_to(curve, key, tau, budgets):
    """Smallest budget reaching tau (log-interp); (max_budget, censored=True)
    if never reached."""
    prev_k, prev_v = None, None
    for row in curve:
        v = row[key]["greedy"]
        k = row["k"]
        if v >= tau:
            if prev_k is None or v <= prev_v:
                return float(k), False
            f = (tau - prev_v) / max(v - prev_v, 1e-12)
            return math.exp(math.log(prev_k) + f * (math.log(k) - math.log(prev_k))), False
        prev_k, prev_v = k, v
    return float(budgets[-1]), True


def main(results_dir="results/recoverable_forgetting"):
    runs = defaultdict(dict)   # seed -> branch -> json
    for p in glob.glob(os.path.join(results_dir, "counterfactual", "*.json")):
        d = json.loads(open(p).read())
        runs[d["config"]["seed"]][d["branch"]] = d

    print(f"counterfactual gate — {len(runs)} seeds found")
    savings_comp, savings_iid = [], []
    for seed, br in sorted(runs.items()):
        if "acquired" not in br or "novice" not in br:
            print(f"  seed {seed}: incomplete ({sorted(br)})")
            continue
        acq, nov = br["acquired"], br["novice"]
        budgets = acq["budgets"]
        print(f"\nseed {seed}:  B acc acquired={acq['b_task_acc']:.2f} "
              f"novice={nov['b_task_acc']:.2f}"
              + (f"  exposure={br['exposure']['b_task_acc']:.2f}" if "exposure" in br else ""))
        print(f"  acquisition (post-A hidden-iid greedy): "
              f"acquired={acq['post_A']['hidden_iid']['greedy']:.3f} "
              f"novice={nov['post_A']['hidden_iid']['greedy']:.3f}")
        print(f"  post-B I0 reach16 (iid): acquired={acq['post_B']['hidden_iid']['reach']:.3f} "
              f"novice={nov['post_B']['hidden_iid']['reach']:.3f}")
        print(f"  post-B I1 CUED reach16 (iid): acquired={acq['post_B']['hidden_iid_cued']['reach']:.3f} "
              f"novice={nov['post_B']['hidden_iid_cued']['reach']:.3f}   <- Pass@N false-positive check")
        for key, bucket in (("hidden_comp", savings_comp), ("hidden_iid", savings_iid)):
            tau = 0.5 * acq["post_A"][key]["greedy"]
            if tau <= 0.02:
                print(f"  {key}: acquisition failed (post-A {acq['post_A'][key]['greedy']:.3f}) — pilot invalid for this test")
                continue
            ca, cens_a = _cost_to(acq["restudy"], key, tau, budgets)
            cn, cens_n = _cost_to(nov["restudy"], key, tau, budgets)
            s = cn / ca
            bucket.append(s)
            print(f"  {key}: tau={tau:.3f}  C_acq={ca:.1f}{'+' if cens_a else ''} "
                  f"C_nov={cn:.1f}{'+' if cens_n else ''}  savings={s:.2f}x"
                  + ("  (censored)" if cens_a or cens_n else ""))

    def gmean(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")

    print("\n==== GATE ====")
    for name, xs in (("hidden_comp", savings_comp), ("hidden_iid", savings_iid)):
        if xs:
            print(f"  {name}: n={len(xs)} geo-mean savings = {gmean(xs):.2f}x  "
                  f"(per-seed: {[round(x,2) for x in xs]})")
    go = (len(savings_comp) >= 3 and gmean(savings_comp) >= 2.0) or \
         (len(savings_iid) >= 3 and gmean(savings_iid) >= 2.0)
    print(f"  VERDICT: {'GO — pursue the counterfactual thesis' if go else 'NOT MET at >=2x/3 seeds — inspect curves before deciding'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
