"""Generate every number quoted in the ICML paper from raw per-seed JSON.

Writes paper_icml2027/generated/numbers.tex (LaTeX macros) and numbers.json.
The paper must cite numbers only through these macros. Cells that have not
finished are skipped (their macros are left undefined, so LaTeX flags them).

Run: python -m recoverable_forgetting.analysis.resub_numbers
"""
import json
from pathlib import Path

import numpy as np

R = Path("results/recoverable_forgetting")
RB = R / "rebuttal_20261110"
MAP = R / "resub_map"
OUT = Path("paper_icml2027/generated")
EXISTING = {
    # macro prefix: (restorer dir, factorial dir, seeds)
    "dbp": (RB / "restorers", R / "realknow_llama3b_interaction/realknow_interaction",
            [42, 43, 44, 46, 47, 48, 49]),
    "alp": (RB / "restorers_alpaca_s800_lr0.001_acqfix_full",
            RB / "generative/alpaca_s800_lr0.001_acqfix_full/realknow_interaction",
            [42, 43, 44, 46, 47, 48, 49]),
}
MAP_PREFIX = {"llama3b_lora_agnews": "agn", "llama3b_lora_gsm8k": "gsm", "llama3b_lora_mbpp": "mbpp",
              "llama3b_lora_cpt": "cpt", "llama3b_lora_dpo": "dpo", "llama3b_lora_grpo": "grpo",
              "llama3b_full_dbpedia": "fdbp", "llama3b_full_alpaca": "falp",
              "qwen4b_lora_dbpedia": "qdbp", "qwen4b_lora_alpaca": "qalp"}
KS_DIRECT = [2, 4, 8, 16, 32]


def ms(x, d=2):
    x = np.asarray(x, float)
    return f"{x.mean():.{d}f} \\pm {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def cell_stats(rest_dir: Path, fac_dir: Path, seeds):
    fac, rest = {}, {}
    for s in seeds:
        f = list(fac_dir.glob(f"*interaction_seed{s}.json"))
        r = rest_dir / f"seed{s}.json"
        if not f or not r.exists():
            return None
        fac[s] = json.loads(f[0].read_text()); rest[s] = json.loads(r.read_text())
    out = {"n": len(seeds)}
    out["postA"] = [fac[s]["post_A"]["acquired_A"]["greedy"] for s in seeds]
    out["postB"] = [fac[s]["post_B"]["acquired_A"]["greedy"] for s in seeds]
    out["util"] = [fac[s]["b_task_acc"] for s in seeds]
    out["postB_B"] = [fac[s]["post_B"]["novice_B"]["greedy"] for s in seeds]
    head = [a - b for a, b in zip(out["postB"], out["postB_B"])]            # A0 - B0 per seed

    def fac_gap(s, k, arm):
        row = {x["k"]: x for x in fac[s]["restudy"]}[k]
        return row[f"acquired_{arm}"] - row[f"novice_{arm}"]

    def rest_gap(s, k, arm):
        return {(x["arm"], x["k"]): x for x in rest[s]["restudy"]}[(arm, k)]["gap"]

    out["direct8"] = [fac_gap(s, 8, "direct") for s in seeds]
    out["direct_peak"] = [max(fac_gap(s, k, "direct") for k in KS_DIRECT) for s in seeds]
    out["disjoint8"] = [fac_gap(s, 8, "disjoint") for s in seeds]
    out["cf8"] = [rest_gap(s, 8, "wikitext") for s in seeds]
    out["nq8"] = [rest_gap(s, 8, "nq_open") for s in seeds]
    out["const8"] = [rest_gap(s, 8, "const_answer") for s in seeds]
    out["lp0"] = [rest[s]["k0"]["A"]["gold_logprob_mean"] - rest[s]["k0"]["B"]["gold_logprob_mean"]
                  for s in seeds]
    out["label0"] = [rest[s]["k0"]["A"]["label_rate"] for s in seeds]
    out["cf8_gain"] = [c - h for c, h in zip(out["cf8"], head)]
    out["direct8_gain"] = [c - h for c, h in zip(out["direct8"], head)]
    out["direct_peak_gain"] = [c - h for c, h in zip(out["direct_peak"], head)]
    # pre-registered type rule (plan section 3)
    cf, dp = np.mean(out["cf8"]), np.mean(out["direct_peak"])
    pos = sum(v > 0 for v in out["direct_peak"])
    if cf >= 0.30:
        t = "format loss"
    elif cf <= 0.10 and dp >= 0.10 and pos >= int(np.ceil(0.8 * len(seeds))):
        t = "degraded memory"
    elif cf <= 0.10 and dp < 0.05:
        t = "erasure"
    else:
        t = "intermediate"
    out["type"] = t
    # same thresholds applied to gain gaps (removes the head start of partial settings)
    cfg_, dpg = np.mean(out["cf8_gain"]), np.mean(out["direct_peak_gain"])
    posg = sum(v > 0 for v in out["direct_peak_gain"])
    if cfg_ >= 0.30:
        tg = "format loss"
    elif cfg_ <= 0.10 and dpg >= 0.10 and posg >= int(np.ceil(0.8 * len(seeds))):
        tg = "degraded memory"
    elif cfg_ <= 0.10 and dpg < 0.05:
        tg = "erasure"
    else:
        tg = "intermediate"
    out["type_gain"] = tg
    return out


def _rows(pattern, key="rows"):
    out = {}
    for f in sorted(R.glob(pattern)):
        if "partial" in f.name:
            continue
        d = json.loads(f.read_text())
        for r in d[key]:
            out.setdefault(tuple(r[c] for c in ("scope", "arm", "k") if c in r), []).append(r)
    return out


def side_stats():
    """Rise-then-fall test, layer-restricted restudy, base-vs-instruct (whatever has finished)."""
    ex = {}
    f2 = lambda v: f"{np.mean(v):.2f}"
    S = _rows("resub_longk/squad_seed*.json")
    if S:
        m = lambda arm, k, x: f2([r[x] for r in S[(arm, k)]])
        ex.update(LkSqCThirtyTwo=m("restudy_C", 32, "C"), LkSqCTwoFiftySix=m("restudy_C", 256, "C"),
                  LkSqAPeak=f"{max(np.mean([r['A'] for r in S[('restudy_C', k)]]) for k in (8, 16, 32)):.2f}",
                  LkSqATwoFiftySix=m("restudy_C", 256, "A"),
                  LkSqDirThirtyTwo=m("restudy_A", 32, "A"), LkSqDirTwoFiftySix=m("restudy_A", 256, "A"),
                  LkSqSymCThirtyTwo=m("restudy_A", 32, "C"), LkSqSymCTwoFiftySix=m("restudy_A", 256, "C"),
                  LkSqN=len(S[("restudy_C", 256)]))
    W = _rows("resub_longk/wording_seed*.json")
    if W:
        m = lambda arm, k, x: f2([r[x] for r in W[(arm, k)]])
        ex.update(LkWdRestThirtyTwo=m("restudy_A", 32, "A_restoration"), LkWdRestTwoFiftySix=m("restudy_A", 256, "A_restoration"),
                  LkWdEvalThirtyTwo=m("restudy_A", 32, "A_evaluation"), LkWdEvalTwoFiftySix=m("restudy_A", 256, "A_evaluation"),
                  LkWdN=len(W[("restudy_A", 256)]))
    L = _rows("resub_side/layers/*_seed*.json", key="restudy")
    for cell, P in (("dbp_lora", "LyDbpLora"), ("dbp_full", "LyDbpFull"), ("alp_lora", "LyAlpLora")):
        rows = {}
        for f in sorted(R.glob(f"resub_side/layers/{cell}_seed*.json")):
            if "partial" in f.name:
                continue
            for r in json.loads(f.read_text())["restudy"]:
                rows.setdefault((r["scope"], r["arm"], r["k"]), []).append(r)
        if not rows:
            continue
        for sc, S2 in (("all", "All"), ("top4", "Top"), ("bottom4", "Bottom")):
            ex[f"{P}Wiki{S2}"] = f2([r["A"] for r in rows[(sc, "wikitext", 8)]])
            ex[f"{P}DirA{S2}"] = f2([r["A"] for r in rows[(sc, "direct_A", 32)]])
            ex[f"{P}DirB{S2}"] = f2([r["B"] for r in rows[(sc, "direct_B", 32)]])
        ex[f"{P}N"] = len(rows[("all", "wikitext", 8)])
    for pair, P in (("qwen", "InQwen"), ("llama", "InLlama")):
        sc = R / f"resub_side/instruct/screen_{pair}.json"
        runs = [json.loads(f.read_text()) for f in sorted(R.glob(f"resub_side/instruct/{pair}_seed*.json"))
                if "partial" not in f.name]
        if not sc.exists() or not runs:
            continue
        d = json.loads(sc.read_text()); b, i = np.array(d["base"]), np.array(d["instruct"])
        rows = {}
        for run in runs:
            for r in run["restudy"]:
                rows.setdefault((r["arm"], r["k"]), []).append(r)
        gap = lambda arm, k: [r["A"] - r["B"] for r in rows[(arm, k)]]
        dgap = lambda k: np.mean([r["A"] for r in rows[("direct_A", k)]]) - np.mean([r["B"] for r in rows[("direct_B", k)]])
        ex.update({f"{P}Lost": int((b & ~i).sum()), f"{P}Known": int(b.sum()),
                   f"{P}LostPct": f"{100 * (b & ~i).sum() / b.sum():.0f}\\%",
                   f"{P}CfK": ms(gap("wikitext", 8)), f"{P}NqK": ms(gap("nq_open", 8)),
                   f"{P}DirectK": f"{dgap(8):.2f}",
                   f"{P}LpZero": ms([r["k0"]["A"]["gold_logprob_mean"] - r["k0"]["B"]["gold_logprob_mean"] for r in runs], 1),
                   f"{P}N": len(runs)})
    ex.update(review_stats())
    return ex


def review_stats():
    """Review experiments (resub_review.py): fresh-LoRA restudy, full restudy, crossed, instruct controls."""
    ex, RV = {}, R / "resub_review"
    def rows(pattern):
        out, k0 = {}, []
        for f in sorted(RV.glob(pattern)):
            if "partial" in f.name:
                continue
            d = json.loads(f.read_text()); k0.append(d)
            for r in d["rows"]:
                out.setdefault((r["arm"], r["k"]), []).append(r)
        return out, k0
    g = lambda rw, arm, k: np.mean([r["A"] - r["B"] for r in rw[(arm, k)]])
    dg = lambda rw, k: np.mean([r["A"] for r in rw[("direct_A", k)]]) - np.mean([r["B"] for r in rw[("direct_B", k)]])
    for cell, P in (("llama3b_full_dbpedia", "FlFdbp"), ("llama3b_full_alpaca", "FlFalp")):
        rw, runs = rows(f"freshlora/{cell}_seed*.json")
        if not runs:
            continue
        for k, K in ((8, "Eight"), (32, "ThirtyTwo"), (64, "SixtyFour")):
            ex[f"{P}Wiki{K}"] = f"{g(rw, 'wikitext', k):.2f}"; ex[f"{P}Dir{K}"] = f"{dg(rw, k):.2f}"
            ex[f"{P}C{K}"] = f"{g(rw, 'C_true', k):.2f}"
        ex[f"{P}N"] = len(runs)
    rw, runs = rows("fullrestudy/fdbp_lr0.0001_seed*.json")
    if runs:
        ex["FrWikiThirtyTwo"] = f"{g(rw, 'wikitext', 32):.2f}"; ex["FrWikiEight"] = f"{g(rw, 'wikitext', 8):.2f}"
    for acq in ("lora", "full"):
        for itf in ("lora", "full"):
            fs = [json.loads(f.read_text()) for f in sorted(RV.glob(f"crossed/acq{acq}_int{itf}_seed*.json")) if "partial" not in f.name]
            if not fs:
                continue
            rw = {}
            for d in fs:
                for r in d["rows"]:
                    rw.setdefault((r["arm"], r["k"]), []).append(r)
            P = "Cx" + acq.capitalize() + itf.capitalize()
            ex[f"{P}PostB"] = f"{np.mean([d['post_B']['A'] for d in fs]):.2f}"
            ex[f"{P}WikiEight"] = f"{g(rw, 'wikitext', 8):.2f}"; ex[f"{P}WikiThirtyTwo"] = f"{g(rw, 'wikitext', 32):.2f}"
            ex[f"{P}N"] = len(fs)
    for pair, P in (("qwen", "IcQwen"), ("llama", "IcLlama")):
        fs = [json.loads(f.read_text()) for f in sorted(RV.glob(f"instructctl/{pair}_seed*.json")) if "partial" not in f.name]
        if not fs:
            continue
        rw = {}
        for d in fs:
            for r in d["rows"]:
                rw.setdefault((r["arm"], r["k"]), []).append(r)
        ex[f"{P}ChatA"] = f"{np.mean([d['k0_chat']['A'] for d in fs]):.2f}"; ex[f"{P}ChatB"] = f"{np.mean([d['k0_chat']['B'] for d in fs]):.2f}"
        ex[f"{P}Random"] = f"{g(rw, 'random_norm_matched', 8):.2f}"; ex[f"{P}Const"] = f"{g(rw, 'const_unknown', 8):.2f}"
        ex[f"{P}Wiki"] = f"{g(rw, 'wikitext', 8):.2f}"
    return ex


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = {}
    for p, (rd, fd, seeds) in EXISTING.items():
        cells[p] = cell_stats(rd, fd, seeds)
    for cell, p in MAP_PREFIX.items():
        st = MAP / cell / "orchestrator.json"
        if not st.exists():
            continue
        from ..resub_map import FINAL_SEEDS
        cells[p] = cell_stats(MAP / cell / "restorers", MAP / cell / "full" / "realknow_interaction",
                              FINAL_SEEDS)
    lines = ["% AUTO-GENERATED by recoverable_forgetting/analysis/resub_numbers.py -- do not edit"]
    summary = {}
    for p, c in cells.items():
        if c is None:
            continue
        summary[p] = {k: (v if isinstance(v, (str, int)) else [round(float(x), 4) for x in v]) for k, v in c.items()}
        def mac(name, val):
            lines.append(f"\\newcommand{{\\{p}{name}}}{{{val}}}")
        mac("N", c["n"])
        mac("PostA", f"{np.mean(c['postA']):.2f}"); mac("PostB", f"{np.mean(c['postB']):.3f}")
        mac("Util", ms(c["util"]))
        for k, name in (("direct8", "DirectK"), ("direct_peak", "DirectPeak"), ("disjoint8", "DisjointK"),
                        ("cf8", "CfK"), ("nq8", "NqK"), ("const8", "ConstK"), ("cf8_gain", "CfGain"),
                        ("direct8_gain", "DirectKGain"), ("direct_peak_gain", "DirectPeakGain")):
            mac(name, ms(c[k]))
        mac("DirectPeakPos", f"{sum(v > 0 for v in c['direct_peak'])}/{c['n']}")
        mac("CfPos", f"{sum(v > 0 for v in c['cf8'])}/{c['n']}")
        mac("LpZero", ms(c["lp0"], 1)); mac("LabelZero", f"{np.floor(100 * np.mean(c['label0']) + 0.5):.0f}\\%")
        mac("Type", c["type"]); mac("TypeGain", c["type_gain"])
    # cross-cell statistics (pre-registered H2) ---------------------------------
    def rk(a):  # average ranks for ties (proper Spearman)
        a = np.asarray(a, float); order = np.argsort(a, kind="mergesort"); r = np.empty(len(a))
        r[order] = np.arange(len(a)); out = r.copy()
        for v in np.unique(a):
            idx = np.where(a == v)[0]; out[idx] = r[idx].mean()
        return out
    sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
    forgot = [p for p, c in cells.items() if c is not None and np.mean(c["postB"]) < 0.5]   # excludes GRPO
    severe = [p for p in forgot if np.mean(cells[p]["postB"]) <= 0.10]
    lp = lambda ps: [np.mean(cells[p]["lp0"]) for p in ps]
    cf = lambda ps: [np.mean(cells[p]["cf8"]) for p in ps]
    lab = lambda ps: [np.mean(cells[p]["label0"]) for p in ps]
    extra = {"PredRho": f"{sp(lp(forgot), cf(forgot)):.2f}", "PredN": len(forgot),
             "PredRhoSevere": f"{sp(lp(severe), cf(severe)):.2f}", "PredNSevere": len(severe),
             "LabelRho": f"{sp(lab(forgot), cf(forgot)):.2f}"}
    # late savings in the MBPP cell (beyond the k<=32 window of the type rule)
    if cells.get("mbpp"):
        from ..resub_map import FINAL_SEEDS
        A, B = [], []
        for s in FINAL_SEEDS:
            f = next((MAP / "llama3b_lora_mbpp/full/realknow_interaction").glob(f"*seed{s}.json"))
            row = {q["k"]: q for q in json.loads(f.read_text())["restudy"]}
            A.append([row[k]["acquired_direct"] for k in (64, 128)]); B.append([row[k]["novice_direct"] for k in (64, 128)])
        A, B = np.array(A), np.array(B)
        extra.update(MbppASixtyFour=f"{A[:, 0].mean():.2f}", MbppBSixtyFour=f"{B[:, 0].mean():.2f}",
                     MbppAOneTwentyEight=f"{A[:, 1].mean():.2f}", MbppBOneTwentyEight=f"{B[:, 1].mean():.2f}",
                     MbppGapOneTwentyEight=ms(A[:, 1] - B[:, 1]))
    extra.update(side_stats())
    for k, v in extra.items():
        lines.append(f"\\newcommand{{\\{k[0].lower() + k[1:]}}}{{{v}}}")
    summary["_cross_cell"] = extra
    lines = [l.replace("{-0.00", "{0.00").replace("{-0.0 ", "{0.0 ") for l in lines]   # no negative zeros
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
