"""Rebuttal (j6Ja Q1): SQuAD article / answer overlap between A, B, C and the
seen-vs-unseen decomposition of direct-restudy recall. CPU only; uses saved
per-item results and reproduces the restudy sampler exactly
(iter_sft_batches: random.Random(seed+k).shuffle(range(n)), batch 4)."""
import json, random, sys
from collections import Counter
from pathlib import Path
import numpy as np
from datasets import load_dataset
from recoverable_forgetting.data.realknow import _normalize

R = Path("results/recoverable_forgetting")
OUT = R / "rebuttal_20261110" / "leakage.json"
ds = load_dataset("rajpurkar/squad_v2", split="validation")
meta = {r["id"]: (r["title"], r["context"]) for r in ds}

def golds(i, by): return {_normalize(a) for a in by[i]}

def seen_idx(n, seed, k, bs=4):
    rng = random.Random(seed); order = list(range(n)); seen = []
    while len(seen) < k * bs:
        rng.shuffle(order); seen += order
    return set(seen[:k * bs])

def overlap(src, ref_ids, ans):
    ref_t = {meta[i][0] for i in ref_ids}; ref_c = {meta[i][1] for i in ref_ids}
    ref_a = set().union(*[ans[i] for i in ref_ids]) if ref_ids else set()
    return {"same_article": float(np.mean([meta[i][0] in ref_t for i in src])),
            "same_paragraph": float(np.mean([meta[i][1] in ref_c for i in src])),
            "same_answer": float(np.mean([bool(ans[i] & ref_a) for i in src]))}

pool_ans = {r["id"]: [a for a in r["answers"]["text"] if a.strip()] for r in ds}
ans = {i: {_normalize(a) for a in v} for i, v in pool_ans.items()}
out = {"n_articles_in_squad_v2_validation": len(set(ds["title"]))}

# --- three-set factorial: overlap of A and B with restorer C ---------------
inter = {}
for sp in sorted((R / "realknow_llama3b_interaction/realknow_memory").glob("*split_seed*.json")):
    s = json.loads(sp.read_text()); seed = int(sp.stem.split("seed")[-1])
    A, B, C = s["acquired_ids"], s["novice_ids"], s["disjoint_known_ids"]
    inter[seed] = {"A_vs_C": overlap(A, C, ans), "B_vs_C": overlap(B, C, ans),
                   "B_vs_AC": overlap(B, A + C, ans),
                   "n_articles": len({meta[i][0] for i in A + B + C})}
out["interaction_overlap"] = inter

# --- two-set randomized (Fig. 2b): seen vs unseen within direct restudy ----
two = {}
for seed in [42, 43, 44, 46, 47, 48, 49]:
    base = R / "realknow_llama3b_randomized/realknow_memory"
    s = json.loads((base / f"llama-3.2-3b__realknow_split_seed{seed}.json").read_text())
    row = {}
    for br, key in [("acquired", "acquired_ids"), ("novice", "novice_ids")]:
        ids = s[key]; d = json.loads((base / f"llama-3.2-3b__realknow_{br}_seed{seed}.json").read_text())
        pre = d["post_B"]["target_code"]["per_item"]
        cur = {}
        for r in d["restudy"]:
            k = r["k"]; pi = r["target_code"]["per_item"]
            if k * 4 >= len(ids): cur[k] = {"acc": float(np.mean(pi)), "all_seen": True}; continue
            S = seen_idx(len(ids), seed + k, k)
            U = [j for j in range(len(ids)) if j not in S]
            sa = set().union(*[ans[ids[j]] for j in S]); st = {meta[ids[j]][1] for j in S}
            U_ans = [j for j in U if ans[ids[j]] & sa]; U_par = [j for j in U if meta[ids[j]][1] in st]
            U_clean = [j for j in U if not (ans[ids[j]] & sa) and meta[ids[j]][1] not in st]
            m = lambda J: (float(np.mean([pi[j] for j in J])) if J else None)
            cur[k] = {"acc": float(np.mean(pi)), "n_seen": len(S), "acc_seen": m(sorted(S)),
                      "n_unseen": len(U), "acc_unseen": m(U),
                      "n_unseen_shared_answer": len(U_ans), "acc_unseen_shared_answer": m(U_ans),
                      "n_unseen_shared_paragraph": len(U_par), "acc_unseen_shared_paragraph": m(U_par),
                      "n_unseen_clean": len(U_clean), "acc_unseen_clean": m(U_clean),
                      "acc_unseen_postB": m([j for j in U if pre[j]] ) if False else float(np.mean([pre[j] for j in U]))}
        row[br] = cur
    row["A_vs_B_overlap"] = overlap(s["novice_ids"], s["acquired_ids"], ans)
    two[seed] = row
out["two_set_seen_unseen"] = two

# seed-mean table
def agg(br, k, f):
    v = [two[s][br][k].get(f) for s in two if two[s][br][k].get(f) is not None]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else None
summ = {}
for br in ["acquired", "novice"]:
    for k in [2, 4, 8, 16, 32]:
        summ[f"{br}_k{k}"] = {f: agg(br, k, f) for f in
            ["acc", "acc_seen", "acc_unseen", "acc_unseen_shared_answer", "acc_unseen_shared_paragraph",
             "acc_unseen_clean", "n_unseen_shared_answer", "n_unseen_clean", "acc_unseen_postB"]}
out["two_set_summary"] = summ
iv = lambda f, g: [inter[s][f][g] for s in inter]
out["interaction_summary"] = {f"{f}.{g}": (float(np.mean(iv(f, g))), float(np.std(iv(f, g), ddof=1)))
                              for f in ["A_vs_C", "B_vs_C"] for g in ["same_article", "same_paragraph", "same_answer"]}
OUT.write_text(json.dumps(out, indent=2))
print(json.dumps({"interaction": out["interaction_summary"], "two_set": summ}, indent=1))
