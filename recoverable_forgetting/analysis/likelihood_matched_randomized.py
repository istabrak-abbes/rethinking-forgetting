"""Item-level likelihood-matched analysis for the randomized real-knowledge study."""
import glob, json, math, os
from statistics import mean, stdev, median

ROOT = "results/recoverable_forgetting/realknow_llama3b/realknow_memory"
OUT = "research-evaluations/likelihood-matched-randomized-2026-09-13.md"

def paired_match(a, b):
    # Greedy nearest-neighbour matching without replacement, deterministic.
    remaining = set(range(len(b)))
    pairs = []
    for i in sorted(range(len(a)), key=lambda j: (a[j], j)):
        j = min(remaining, key=lambda q: (abs(a[i]-b[q]), q))
        pairs.append((i, j)); remaining.remove(j)
    return pairs

rows = []
for ap in sorted(glob.glob(os.path.join(ROOT, "*_acquired_seed*.json"))):
    d = json.load(open(ap)); seed = d["config"]["seed"]
    npth = os.path.join(ROOT, f"llama-3.2-3b__realknow_novice_seed{seed}.json")
    if not os.path.exists(npth): continue
    n = json.load(open(npth))
    if "target_logprob_per_item" not in d.get("post_B", {}) or "target_logprob_per_item" not in n.get("post_B", {}):
        print(f"seed {seed}: skipped (post-interference per-item likelihood not saved)")
        continue
    a_lp = list(map(float, d["post_B"]["target_logprob_per_item"]))
    b_lp = list(map(float, n["post_B"]["target_logprob_per_item"]))
    # target_code is the exact post-restudy success indicator at k=8.
    a_y = list(map(float, d["restudy"][-1]["target_code"]["per_item"]))
    b_y = list(map(float, n["restudy"][-1]["target_code"]["per_item"]))
    pairs = paired_match(a_lp, b_lp)
    diffs = [a_y[i]-b_y[j] for i,j in pairs]
    lpd = [abs(a_lp[i]-b_lp[j]) for i,j in pairs]
    rows.append(dict(seed=seed, n=len(pairs), gap=mean(diffs), sd=stdev(diffs),
                     median_abs_likelihood_diff=median(lpd), mean_abs_likelihood_diff=mean(lpd)))

gaps = [r["gap"] for r in rows]
out = ["# Likelihood-matched randomized recovery (2026-09-13)", "",
       "We matched acquired and novice items within each seed by post-interference gold-answer mean-token log-likelihood, using deterministic greedy nearest-neighbour matching without replacement. Outcomes are exact target-code recovery after eight restudy steps. The likelihood is measured before restudy, so the matching does not condition on recovery.", "",
       f"Seeds: {[r['seed'] for r in rows]}; pairs per seed: {[r['n'] for r in rows]}.",
       f"Per-seed acquired-minus-novice recovery gap: {mean(gaps):.3f} +/- {stdev(gaps):.3f} (SD across seeds); positive in {sum(g>0 for g in gaps)}/{len(gaps)} seeds.",
       f"Median absolute matched likelihood difference: {mean([r['median_abs_likelihood_diff'] for r in rows]):.3f} nats/token (mean of seed medians).", "", "Per seed:", ""]
for r in rows: out.append(f"- seed {r['seed']}: gap {r['gap']:.3f} +/- {r['sd']:.3f} (item SD), median |ΔLL| {r['median_abs_likelihood_diff']:.3f}")
open(OUT, "w").write("\n".join(out)+"\n")
print("\n".join(out))
