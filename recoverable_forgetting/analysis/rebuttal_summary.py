"""Aggregate rebuttal results (whatever has landed) -> rebuttal_20261110/summary.json + stdout."""
import glob, json
from pathlib import Path
import numpy as np

R = Path("results/recoverable_forgetting/rebuttal_20261110")
ms = lambda v: None if not len(v) else (round(float(np.mean(v)), 3), round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 3), len(v))
pos = lambda v: f"{int(np.sum(np.array(v) > 0))}/{len(v)}"
S = {}

# restorers
rows = [json.load(open(f)) for f in sorted(glob.glob(str(R / "restorers/seed*[0-9].json")))]
if rows:
    k0 = {f"{s}.{m}": ms([r["k0"][s][m] for r in rows]) for s in "ABC" for m in ["greedy", "gold_logprob_mean", "label_rate"]}
    k0["lpA-lpB"] = ms([r["k0"]["A"]["gold_logprob_mean"] - r["k0"]["B"]["gold_logprob_mean"] for r in rows])
    arms = {}
    for arm in ["C_true", "nq_open", "const_answer", "wikitext"]:
        for k in sorted({c["k"] for r in rows for c in r["restudy"]}):
            cs = [c for r in rows for c in r["restudy"] if c["arm"] == arm and c["k"] == k]
            if cs:
                arms[f"{arm}@k{k}"] = {"A": ms([c["A"] for c in cs]), "B": ms([c["B"] for c in cs]),
                                     "gap": ms([c["gap"] for c in cs]), "gap_pos": pos([c["gap"] for c in cs]),
                                     "labelA": ms([c["labelA"] for c in cs]),
                                     "own": ms([c["restorer_own_access"] for c in cs if "restorer_own_access" in c])}
    S["restorers"] = {"seeds": [r["seed"] for r in rows], "k0": k0, "arms": arms}

# zero-step (Fig. 4)
zs = [json.load(open(f)) for f in sorted(glob.glob(str(R / "zerostep/*.json")))]
if zs:
    S["zerostep"] = {}
    for d in sorted({z["depth"] for z in zs}):
        g = [z for z in zs if z["depth"] == d]
        S["zerostep"][d] = {"A_greedy": ms([z["A"]["greedy"] for z in g]),
                            "lpA": ms([z["A"]["gold_logprob_mean"] for z in g]),
                            "lpB": ms([z["B"]["gold_logprob_mean"] for z in g]),
                            "lpA-lpB": ms([z["A"]["gold_logprob_mean"] - z["B"]["gold_logprob_mean"] for z in g]),
                            "labelA": ms([z["A"]["label_rate"] for z in g]),
                            "per_seed_lpA-lpB": {z["seed"]: round(z["A"]["gold_logprob_mean"] - z["B"]["gold_logprob_mean"], 3) for z in g}}

def interaction_dir(d):
    out = {}
    for f in sorted(glob.glob(str(d / "realknow_interaction/*.json"))):
        x = json.load(open(f)); out[x["config"]["seed"]] = x
    return out

# article split
art = interaction_dir(R / "article_split")
if art:
    full = [x for x in art.values() if x.get("restudy")]
    S["article_split"] = {"seeds": sorted(art), "postA_A": ms([x["post_A"]["acquired_A"]["greedy"] for x in art.values()]),
                          "postB_A": ms([x["post_B"]["acquired_A"]["greedy"] for x in art.values()]),
                          "dbpedia": ms([x["b_task_acc"] for x in art.values()])}
    for k in [2, 8, 16, 32]:
        c = [[r for r in x["restudy"] if r["k"] == k][0] for x in full]
        if c:
            S["article_split"][f"k{k}"] = {
                "direct_gap": ms([r["acquired_direct"] - r["novice_direct"] for r in c]),
                "disjoint_gap": ms([r["acquired_disjoint"] - r["novice_disjoint"] for r in c]),
                "disjoint_pos": pos([r["acquired_disjoint"] - r["novice_disjoint"] for r in c])}

# generative
gen = {}
for d in sorted(glob.glob(str(R / "generative/*"))):
    runs = interaction_dir(Path(d))
    if runs:
        g = {"seeds": sorted(runs),
             "postA_A": [round(x["post_A"]["acquired_A"]["greedy"], 3) for x in runs.values()],
             "postB_A": [round(x["post_B"]["acquired_A"]["greedy"], 3) for x in runs.values()],
             "postB_B": [round(x["post_B"]["novice_B"]["greedy"], 3) for x in runs.values()],
             "task_utility_F1": [round(x["b_task_acc"], 3) for x in runs.values()]}
        full = [x for x in runs.values() if x.get("restudy")]
        for k in [8, 16]:
            c = [[r for r in x["restudy"] if r["k"] == k][0] for x in full]
            if c:
                g[f"k{k}_direct_gap"] = ms([r["acquired_direct"] - r["novice_direct"] for r in c])
                g[f"k{k}_disjoint_gap"] = ms([r["acquired_disjoint"] - r["novice_disjoint"] for r in c])
                g[f"k{k}_disjoint_pos"] = pos([r["acquired_disjoint"] - r["novice_disjoint"] for r in c])
        gen[Path(d).name] = g
if gen:
    S["generative"] = gen
(R / "summary.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
