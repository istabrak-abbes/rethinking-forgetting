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
    out["lpA0"] = [rest[s]["k0"]["A"]["gold_logprob_mean"] for s in seeds]
    # restoration curves over the common budgets; AUC = mean gap over k in {2,4,8,16,32}
    out["cf_curve"] = [[rest_gap(s, k, "wikitext") for k in KS_DIRECT] for s in seeds]
    out["dir_curve"] = [[fac_gap(s, k, "direct") for k in KS_DIRECT] for s in seeds]
    out["cf_auc"] = [float(np.mean(c)) for c in out["cf_curve"]]
    out["dir_auc"] = [float(np.mean(c)) for c in out["dir_curve"]]
    out["cf8_gain"] = [c - h for c, h in zip(out["cf8"], head)]
    out["direct8_gain"] = [c - h for c, h in zip(out["direct8"], head)]
    out["direct_peak_gain"] = [c - h for c, h in zip(out["direct_peak"], head)]
    out["cf_auc_gain"] = [c - h for c, h in zip(out["cf_auc"], head)]
    out["dir_auc_gain"] = [c - h for c, h in zip(out["dir_auc"], head)]
    # pre-registered type rule (plan section 3)
    cf, dp = np.mean(out["cf8"]), np.mean(out["direct_peak"])
    pos = sum(v > 0 for v in out["direct_peak"])
    if cf >= 0.30:
        t = "blocked access"
    elif cf <= 0.10 and dp >= 0.10 and pos >= int(np.ceil(0.8 * len(seeds))):
        t = "residual savings"
    elif cf <= 0.10 and dp < 0.05:
        t = "no detectable savings"
    else:
        t = "intermediate"
    out["type"] = t
    # same thresholds applied to gain gaps (removes the head start of partial settings)
    cfg_, dpg = np.mean(out["cf8_gain"]), np.mean(out["direct_peak_gain"])
    posg = sum(v > 0 for v in out["direct_peak_gain"])
    if cfg_ >= 0.30:
        tg = "blocked access"
    elif cfg_ <= 0.10 and dpg >= 0.10 and posg >= int(np.ceil(0.8 * len(seeds))):
        tg = "residual savings"
    elif cfg_ <= 0.10 and dpg < 0.05:
        tg = "no detectable savings"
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
    ex.update(mechanism_stats())
    return ex


def mechanism_stats():
    """E5: does WikiText restudy shrink the LoRA update? (resub_review mechanism)"""
    ex = {}
    runs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/mechanism").glob("dbp_lora_seed*.json"))]
    if not runs:
        return ex
    row = lambda d, arm, k: next(r for r in d["rows"] if r["arm"] == arm and r["k"] == k)
    mean = lambda arm, k, key: float(np.mean([row(d, arm, k)[key] for d in runs]))
    gap = lambda arm, k: float(np.mean([row(d, arm, k)["A"] - row(d, arm, k)["B"] for d in runs]))
    ex.update(MechWiki=f"{gap('wikitext', 8):.2f}", MechRandom=f"{gap('random_norm_matched', 8):.2f}",
              MechCos=f"{mean('wikitext', 8, 'cos_update_vs_minus_dW'):.2f}",
              MechRel=f"{100 * mean('wikitext', 8, 'rel_change'):.0f}\\%",
              MechShrink=f"{100 * abs(mean('wikitext', 8, 'shrink_fraction')):.0f}\\%",
              MechCosDirect=f"{mean('direct_A', 8, 'cos_update_vs_minus_dW'):.2f}", MechN=len(runs))
    return ex


DOSE_NAMES = {100: "Hundred", 200: "TwoHundred", 400: "FourHundred", 800: "EightHundred", 1600: "SixteenHundred", 3200: "ThirtyTwoHundred"}


def _dose_cell(fac_dir, rest_dir):
    """Per-seed dose-cell statistics: post-interference access, k=8 direct gap, WikiText gaps, log-prob."""
    out = []
    for rf in sorted(Path(rest_dir).glob("seed??.json")):
        s = rf.stem[-2:]
        ff = list(Path(fac_dir).glob(f"*seed{s}.json"))
        if not ff:
            continue
        f, r = json.loads(ff[0].read_text()), json.loads(rf.read_text())
        fr = {q["k"]: q for q in f["restudy"]}; rr = {(q["arm"], q["k"]): q for q in r["restudy"]}
        out.append(dict(util=f["b_task_acc"], late=f["restudy"][-1]["acquired_direct"], A0=f["post_B"]["acquired_A"]["greedy"],
                        head=f["post_B"]["acquired_A"]["greedy"] - f["post_B"]["novice_B"]["greedy"],
                        d8=fr[8]["acquired_direct"] - fr[8]["novice_direct"],
                        dpk=max(fr[k]["acquired_direct"] - fr[k]["novice_direct"] for k in KS_DIRECT),
                        d32=fr[32]["acquired_direct"] - fr[32]["novice_direct"], nq8=rr[("nq_open", 8)]["gap"],
                        cf8=rr[("wikitext", 8)]["gap"], cf32=rr[("wikitext", 32)]["gap"],
                        lp=r["k0"]["A"]["gold_logprob_mean"] - r["k0"]["B"]["gold_logprob_mean"]))
    return out


def dose_stats():
    """Dose sweep (resub_map dose_* cells plus the two anchors): one axis or two kinds?"""
    ex, pts = {}, []
    cells = {("Alp", 800): (RB / "generative/alpaca_s800_lr0.001_acqfix_full/realknow_interaction",
                            RB / "restorers_alpaca_s800_lr0.001_acqfix_full"),
             ("Fdbp", 400): (MAP / "llama3b_full_dbpedia/full/realknow_interaction",
                             MAP / "llama3b_full_dbpedia/restorers")}
    for d in (100, 200, 400, 1600):
        cells[("Alp", d)] = (MAP / f"dose_alp_s{d}/full/realknow_interaction", MAP / f"dose_alp_s{d}/restorers")
    for d in (100, 200, 800, 1600):
        cells[("Fdbp", d)] = (MAP / f"dose_fdbp_s{d}/full/realknow_interaction", MAP / f"dose_fdbp_s{d}/restorers")
    # panel review: LoRA DBpedia dose sweeps (3e-4 = headline LR, anchor = 400 steps; 1e-3 = Alpaca LR)
    cells[("Dbp", 400)] = (R / "realknow_llama3b_interaction/realknow_interaction", RB / "restorers")
    for d in (800, 1600, 3200):
        cells[("Dbp", d)] = (MAP / f"dose_dbp_s{d}/full/realknow_interaction", MAP / f"dose_dbp_s{d}/restorers")
    # dose_dbphi_* (lr 1e-3) is excluded: interference diverged (DBpedia accuracy ~0, A not relearnable
    # at k=256), so those cells say nothing about forgetting depth. See the results notes, 2026-12-15.
    for d in ():
        cells[("DbpHi", d)] = (MAP / f"dose_dbphi_s{d}/full/realknow_interaction", MAP / f"dose_dbphi_s{d}/restorers")
    two_kinds = []
    for (m, d), (fd, rd) in sorted(cells.items()):
        c = _dose_cell(fd, rd)
        if not c:
            continue
        mean = lambda k: float(np.mean([x[k] for x in c]))
        P = f"Dose{m}{DOSE_NAMES[d]}"
        ex.update({f"{P}PostA": f"{mean('A0'):.2f}", f"{P}Dir": f"{mean('d8'):.2f}", f"{P}DirPeak": f"{mean('dpk'):.2f}", f"{P}DirPeakGain": f"{mean('dpk') - mean('head'):.2f}", f"{P}Wiki": f"{mean('cf8'):.2f}",
                   f"{P}WikiTT": f"{mean('cf32'):.2f}", f"{P}DirTT": f"{mean('d32'):.2f}", f"{P}Nq": f"{mean('nq8'):.2f}",
                   f"{P}WikiOverDirTT": f"{sum(x['cf32'] > x['d32'] for x in c)}/{len(c)}", f"{P}Lp": f"{mean('lp'):.1f}",
                   f"{P}DirGain": f"{mean('d8') - mean('head'):.2f}", f"{P}WikiGain": f"{mean('cf8') - mean('head'):.2f}",
                   f"{P}N": len(c), f"{P}Util": f"{mean('util'):.2f}", f"{P}Late": f"{mean('late'):.2f}",
                   f"{P}WikiMs": ms([x["cf8"] for x in c]), f"{P}DirPeakMs": ms([x["dpk"] for x in c])})
        pts.append((m, d, mean("lp"), mean("cf8"), mean("d8"), mean("dpk"), mean("A0"), mean("cf32"), mean("d32")))
        if m == "Alp" and mean("d8") >= 0.20 and mean("cf8") <= 0.10:
            two_kinds.append(d)
    ex["DoseTwoKindsMet"] = "yes" if two_kinds else "no"
    return ex, pts


RR_CELLS = {"dbp_lora": "Dbp", "agn_lora": "Agn", "fdbp_full": "Fdbp", "alp_lora": "Alp",
            "dose_alp_s100": "AlpHundred", "dose_alp_s200": "AlpTwoHundred", "dose_fdbp_s200": "FdbpTwoHundred"}
RR_ARMS = {"wikitext": "Wiki", "C_true": "C", "direct_A": "Dir"}


def repairrank_stats():
    """Repair rank (resub_review repairrank): per-module SVD truncation of the restudy update."""
    ex = {}
    for cell, P in RR_CELLS.items():
        runs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/repairrank").glob(f"{cell}_seed??.json"))]
        if not runs:
            continue
        ex[f"Rr{P}N"] = len(runs); ex[f"Rr{P}K"] = runs[0]["k"]
        for arm, A in RR_ARMS.items():
            def gap(rank):
                return float(np.mean([next(x["A"] - x["B"] for x in r["rows"] if x["arm"] == arm and x["rank"] == rank)
                                      for r in runs]))
            full = gap("full")
            ex[f"Rr{P}{A}Full"] = f"{full:.2f}"
            for rank, R_ in ((1, "One"), (4, "Four"), (16, "Sixteen")):
                ex[f"Rr{P}{A}{R_}"] = f"{gap(rank):.2f}"
            for rank, R_ in ((1, "One"), (4, "Four")):
                ex[f"Rr{P}{A}Share{R_}"] = (f"{np.floor(100 * gap(rank) / full + 0.5):.0f}\\%" if full >= 0.05 else "---")
            ex[f"Rr{P}{A}BFour"] = f"{np.mean([next(x['B'] for x in r['rows'] if x['arm'] == arm and x['rank'] == 4) for r in runs]):.2f}"
        ov = lambda k: float(np.mean([r["overlap_top4"][k] for r in runs]))
        ex[f"Rr{P}OvWikiC"] = f"{ov('wikitext_vs_C_true'):.2f}"; ex[f"Rr{P}OvWikiDir"] = f"{ov('wikitext_vs_direct_A'):.2f}"
    return ex


CURVE_ROWS = [("dbp", "DBpedia, LoRA"), ("agn", "AG News, LoRA"), ("qdbp", "DBpedia, LoRA (Qwen)"),
              ("fdbp", "DBpedia, full"), ("gsm", "GSM8K, LoRA"), ("alp", "Alpaca, LoRA"), ("falp", "Alpaca, full"),
              ("qalp", "Alpaca, LoRA (Qwen)$^\\ast$"), ("cpt", "Cont.\\ pretraining, LoRA"), ("mbpp", "MBPP+, LoRA"),
              ("dpo", "DPO, LoRA$^\\ast$")]


def _curves_table(cells):
    """Appendix table: full restoration curves (WikiText and direct), AUC and gain-adjusted AUC."""
    L = [r"\begin{tabular}{l" + "c" * 5 + "c|" + "c" * 5 + "c}", r"\toprule",
         r" & \multicolumn{6}{c|}{Unrelated text (WikiText)} & \multicolumn{6}{c}{Direct relearning} \\",
         r"Setting & " + " & ".join(f"$k{{=}}{k}$" for k in KS_DIRECT) + r" & AUC (gain) & "
         + " & ".join(f"{k}" for k in KS_DIRECT) + r" & AUC (gain) \\", r"\midrule"]
    for p, lab in CURVE_ROWS:
        c = cells.get(p)
        if c is None:
            continue
        cf = np.mean(c["cf_curve"], 0); dr = np.mean(c["dir_curve"], 0)
        f = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
        L.append(lab + " & " + " & ".join(f(v) for v in cf) + f" & {f(np.mean(c['cf_auc']))} ({f(np.mean(c['cf_auc_gain']))}) & "
                 + " & ".join(f(v) for v in dr) + f" & {f(np.mean(c['dir_auc']))} ({f(np.mean(c['dir_auc_gain']))}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "curves.tex").write_text("\n".join(L) + "\n")


def second_review_stats():
    """Second review (2026-12-13): fictional-fact WikiText, rank-constrained restudy, transfer, lr sensitivity."""
    ex, RV = {}, R / "resub_review"
    L = lambda pat: [json.loads(f.read_text()) for f in sorted(RV.glob(pat)) if "partial" not in f.name]
    R_ = L("fictwiki/seed*.json")
    if R_:
        gap = lambda arm, k: [next(x["A"] - x["B"] for x in r["rows"] if x["arm"] == arm and x["k"] == k) for r in R_]
        for k, K in ((4, "Four"), (8, "Eight"), (16, "Sixteen"), (32, "ThirtyTwo")):
            ex[f"FwWiki{K}"] = f"{np.mean(gap('wikitext', k)):.2f}"
        ex["FwWikiEightMs"] = ms(gap("wikitext", 8))
        ex["FwWikiEightPos"] = f"{sum(v > 0 for v in gap('wikitext', 8))}/{len(R_)}"
        ex["FwRandom"] = f"{np.mean(gap('random_norm_matched', 8)):.2f}"
        ex["FwC"] = f"{np.mean(gap('C_restudy', 8)):.2f}"; ex["FwN"] = len(R_)
        ex["FwAZero"] = f"{np.mean([r['k0']['A'] for r in R_]):.2f}"
    for cell, P in (("dbp_lora", "Dbp"), ("agn_lora", "Agn"), ("fdbp_full", "Fdbp"), ("alp_lora", "Alp")):
        R_ = L(f"rankrestudy/{cell}_seed*.json")
        if not R_:
            continue
        for r_, Rn in ((1, "One"), (4, "Four"), (64, "SixtyFour")):
            if cell == "alp_lora":
                g = [next(x["A"] for x in r["rows"] if x["arm"] == "direct_A" and x["rank"] == r_)
                     - next(x["B"] for x in r["rows"] if x["arm"] == "direct_B" and x["rank"] == r_) for r in R_]
            else:
                g = [next(x["A"] - x["B"] for x in r["rows"] if x["arm"] == "wikitext" and x["rank"] == r_) for r in R_]
            ex[f"Rk{P}{Rn}"] = f"{np.mean(g):.2f}"
        ex[f"Rk{P}N"] = len(R_)
    for cell, P in (("dbp_lora", "Dbp"), ("agn_lora", "Agn")):
        R_ = L(f"transfer/{cell}_seed*.json")
        if not R_:
            continue
        for d, D_ in (("self", "Self"), ("other_seed", "Seed"), ("other_task", "Task"), ("random_rank4", "Random"),
                      ("directA_projected_on_wiki4", "Proj"), ("directA_full", "DirFull")):
            ex[f"Tf{P}{D_}"] = f"{np.mean([next(x['A'] - x['B'] for x in r['rows'] if x['donor'] == d) for r in R_]):.2f}"
        ex[f"Tf{P}N"] = len(R_)
    rows = []
    for cell, lab in (("dbp_lora", "DBpedia, LoRA"), ("alp_lora", "Alpaca, LoRA"), ("fdbp_full", "DBpedia, full")):
        for lr, lrl in ((0.0001, "$10^{-4}$"), (0.001, "$10^{-3}$")):
            R_ = L(f"lrsens/{cell}_lr{lr:g}_seed*.json")
            if not R_:
                continue
            w = lambda k: np.mean([next(x["A"] - x["B"] for x in r["rows"] if x["arm"] == "wikitext" and x["k"] == k) for r in R_])
            d = lambda k: np.mean([next(x["A"] for x in r["rows"] if x["arm"] == "direct_A" and x["k"] == k)
                                   - next(x["B"] for x in r["rows"] if x["arm"] == "direct_B" and x["k"] == k) for r in R_])
            a64 = np.mean([next(x["A"] for x in r["rows"] if x["arm"] == "direct_A" and x["k"] == 64) for r in R_])
            P = {"dbp_lora": "Dbp", "alp_lora": "Alp", "fdbp_full": "Fdbp"}[cell] + ("LoLr" if lr < 3e-4 else "HiLr")
            for k, K in ((8, "Eight"), (32, "ThirtyTwo"), (64, "SixtyFour")):
                ex[f"Ls{P}Wiki{K}"] = f"{w(k):.2f}"; ex[f"Ls{P}Dir{K}"] = f"{d(k):.2f}"
            ex[f"Ls{P}AdirSixtyFour"] = f"{a64:.2f}"
            f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
            rows.append(f"{lab} & {lrl} & {f2(w(8))} & {f2(w(32))} & {f2(w(64))} & {f2(d(8))} & {f2(d(32))} & {f2(d(64))} & {f2(a64)} \\\\")
    if rows:
        T = [r"\begin{tabular}{llccccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{Unrelated text (WikiText)} & \multicolumn{3}{c}{Direct relearning} & \\",
             r"Setting & lr & $k{=}8$ & 32 & 64 & $k{=}8$ & 32 & 64 & $A$, direct, 64 \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
        (OUT / "lrsens.tex").write_text("\n".join(T) + "\n")
    return ex


def predictor_uncertainty(cells):
    """Hierarchical bootstrap (cells, then seeds) for the predictor, and item-level AUCs."""
    rng = np.random.default_rng(0)
    def avgrank(a):
        a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
        return np.array([r[a == v].mean() for v in a])
    sp = lambda x, y: float(np.corrcoef(avgrank(x), avgrank(y))[0, 1])
    forgot = [p for p, c in cells.items() if c is not None and np.mean(c["postB"]) < 0.5]
    B = []
    for _ in range(5000):
        cs = rng.choice(forgot, len(forgot), replace=True)
        x = [np.mean(rng.choice(cells[c]["lp0"], len(cells[c]["lp0"]))) for c in cs]
        y = [np.mean(rng.choice(cells[c]["cf8"], len(cells[c]["cf8"]))) for c in cs]
        if len(set(np.round(y, 6))) > 1:
            B.append(sp(x, y))
    lo, hi = np.percentile(B, [2.5, 97.5])
    seed_rho = sp(np.concatenate([cells[p]["lp0"] for p in forgot]), np.concatenate([cells[p]["cf8"] for p in forgot]))
    return {"PredCiLo": f"{lo:.2f}", "PredCiHi": f"{hi:.2f}", "PredSeedRho": f"{seed_rho:.2f}"}


def item_auc():
    """Within-cell: does an item's own k=0 margin predict its recovery? (format-loss cells, WikiText and C at k=8)"""
    def auc(score, label):
        score, label = np.asarray(score), np.asarray(label, bool)
        if label.all() or (~label).all():
            return np.nan
        pos, neg = score[label], score[~label]
        return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))
    dirs = [R / "rebuttal_20261110/restorers", MAP / "llama3b_lora_agnews/restorers", MAP / "qwen4b_lora_dbpedia/restorers"]
    out = {"wikitext": [], "C_true": []}
    for d in dirs:
        for f in sorted(d.glob("seed??.json")):
            x = json.loads(f.read_text())
            lp = np.array(x["k0"]["A"]["gold_logprob_per_item"]); m = ~np.array(x["k0"]["A"]["per_item"])
            for arm in out:
                y = np.array(next(r for r in x["restudy"] if r["arm"] == arm and r["k"] == 8)["A_per_item"])
                out[arm].append(auc(lp[m], y[m]))
    return {"ItemAucWiki": f"{np.nanmean(out['wikitext']):.2f}", "ItemAucC": f"{np.nanmean(out['C_true']):.2f}"}


# ------------------------------------------------------------------ panel review (2026-12-14)
def _label(cf, dp, pos, n):
    if cf >= 0.30:
        return "blocked access"
    if cf <= 0.10 and dp >= 0.10 and pos >= int(np.ceil(0.8 * n)):
        return "residual savings"
    if cf <= 0.10 and dp < 0.05:
        return "no detectable savings"
    return "intermediate"


def _pava(x, y):
    """Isotonic (non-decreasing) least-squares fit of y on x; returns a predictor (step interpolation)."""
    o = np.argsort(x); xs, ys = np.asarray(x, float)[o], np.asarray(y, float)[o]
    blocks = [[v, 1.0, i, i] for i, v in enumerate(ys)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            w = a[1] + b[1]; blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w, w, a[2], b[3]]; del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    fit = np.empty(len(ys))
    for v, _, lo, hi in blocks:
        fit[lo:hi + 1] = v
    return lambda q: float(np.interp(q, xs, fit))


def rankbase_stats():
    """Low-rank baseline: share of each restudy update's A-B gap and of its generic loss effect kept at rank r."""
    ex = {}
    CELLS_ = {"dbp_lora": "Dbp", "agn_lora": "Agn", "alp_lora8": "AlpEight", "alp_lora": "Alp"}
    ARMS = {"wikitext": "Wiki", "C_true": "C", "direct_A": "Dir", "direct_B": "DirB"}
    own_all = []
    for cell, P in CELLS_.items():
        runs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/rankbase").glob(f"{cell}_seed??.json"))]
        if not runs:
            continue
        ex[f"Rb{P}N"] = len(runs)
        for arm, A in ARMS.items():
            get = lambda r, rank, key: next(x[key] if key != "gap" else x["A"] - x["B"]
                                           for x in r["rows"] if x["arm"] == arm and x["rank"] == rank)
            for key, K in (("gap", "Gap"), ("own", "Own"), ("held", "Held")):
                full = float(np.mean([get(r, "full", key) for r in runs]))
                ex[f"Rb{P}{A}{K}Full"] = f"{full:.2f}" if key == "gap" else f"{full:.3f}"
                for rank, R_ in ((1, "One"), (4, "Four"), (16, "Sixteen")):
                    v = float(np.mean([get(r, rank, key) for r in runs]))
                    ok = abs(full) >= (0.05 if key == "gap" else 0.05)
                    ex[f"Rb{P}{A}{K}Share{R_}"] = f"{np.floor(100 * v / full + 0.5):.0f}\\%" if ok else "---"
                    if key == "own" and rank == 4 and ok:
                        own_all.append(v / full)
            ex[f"Rb{P}{A}Energy"] = f"{np.mean([get(r, 'full_adapter', 'top4_energy_mean') for r in runs]):.2f}"
    if own_all:
        ex["RbOwnFourMin"] = f"{np.floor(100 * min(own_all) + 0.5):.0f}\\%"
        ex["RbOwnFourMax"] = f"{np.floor(100 * max(own_all) + 0.5):.0f}\\%"
    return ex


def instructchat_stats():
    """Release instruct models: chat-template readout, A restricted to items failing the chat template at k=0."""
    ex = {}
    for pair, P in (("qwen", "Qwen"), ("llama", "Llama")):
        runs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/instructchat").glob(f"{pair}_seed??.json"))]
        if not runs:
            continue
        ex[f"Ich{P}N"] = len(runs)
        nA, g = [], {8: [], 32: []}; graw = {8: [], 32: []}; gall = {8: [], 32: []}
        for r in runs:
            a_ok = [not v for v in r["k0"]["chat_A"]]; b_ok = [not v for v in r["k0"]["chat_B"]]
            nA.append(sum(a_ok))
            for row in r["rows"]:
                k = row["k"]
                ca = np.mean([v for v, m in zip(row["chat_A"], a_ok) if m]); cb = np.mean([v for v, m in zip(row["chat_B"], b_ok) if m])
                g[k].append(ca - cb)
                graw[k].append(np.mean([v for v, m in zip(row["raw_A"], a_ok) if m]) - np.mean(row["raw_B"]))
                gall[k].append(np.mean(row["chat_A"]) - np.mean(row["chat_B"]) - (np.mean(r["k0"]["chat_A"]) - np.mean(r["k0"]["chat_B"])))
        for k, K in ((8, "Eight"),):
            z = [(np.array(r["k0"]["chat_A"], bool), np.array(next(q for q in r["rows"] if q["k"] == k)["chat_A"], bool)) for r in runs]
            ex[f"Ich{P}Gained{K}"] = f"{np.mean([(b & ~a).sum() for a, b in z]):.0f}"; ex[f"Ich{P}Lost{K}"] = f"{np.mean([(a & ~b).sum() for a, b in z]):.0f}"
        ex[f"Ich{P}NA"] = f"{np.mean(nA):.0f}"
        for k, K in ((8, "Eight"), (32, "ThirtyTwo")):
            ex[f"Ich{P}ChatGap{K}"] = ms(g[k]); ex[f"Ich{P}RawGap{K}"] = ms(graw[k]); ex[f"Ich{P}ChatGain{K}"] = ms(gall[k])
            ex[f"Ich{P}ChatGap{K}Pos"] = f"{sum(v > 0 for v in g[k])}/{len(g[k])}"
    return ex


def panel2_controls():
    """Second-panel controls: class labels forbidden at k=0; random update read with the chat template."""
    ex = {}
    for cell, P in (("dbp_lora", "Dbp"), ("agn_lora", "Agn")):
        rs = [json.loads(f.read_text()) for f in sorted((R / "resub_review/labelmask").glob(f"{cell}_seed??.json"))]
        if not rs:
            continue
        acc = lambda r, w, x, k: float(np.mean(r[w][x][k]))
        gap = [acc(r, "k0", "A", "masked") - acc(r, "k0", "B", "masked") for r in rs]
        ex.update({f"Lm{P}N": len(rs), f"Lm{P}Gap": ms(gap), f"Lm{P}A": f"{np.mean([acc(r, 'k0', 'A', 'masked') for r in rs]):.2f}",
                   f"Lm{P}WikiGap": ms([acc(r, "wikitext8", "A", "plain") - acc(r, "wikitext8", "B", "plain") for r in rs]),
                   f"Lm{P}Banned": f"{100 * np.mean([np.mean(r['k0']['A']['gold_banned']) for r in rs]):.1f}\\%"})
        for w, W in (("k0", "Pre"), ("wikitext8", "Post")):
            for x in "AB":
                ex[f"Lm{P}Gold{x}{W}"] = f"{np.mean([acc(r, w, x, 'gold_lp') for r in rs]):.1f}"
            ex[f"Lm{P}Label{W}"] = f"{np.mean([acc(r, w, 'A', 'label_lp') for r in rs]):.1f}"
    for pair, P in (("qwen", "Qwen"), ("llama", "Llama")):
        rand, wiki = [], []
        for f in sorted((R / "resub_review/chatrandom").glob(f"{pair}_seed??.json")):
            r = json.loads(f.read_text()); w = json.loads((R / "resub_review/instructchat" / f.name).read_text())
            def g(run, row):
                return np.mean(np.array(row["chat_A"])[~np.array(run["k0"]["chat_A"], bool)]) - np.mean(np.array(row["chat_B"])[~np.array(run["k0"]["chat_B"], bool)])
            rand.append(float(np.mean([g(r, q) for q in r["rows"]]))); wiki.append(float(g(w, next(q for q in w["rows"] if q["k"] == 8))))
        if rand:
            ex.update({f"Cr{P}N": len(rand), f"Cr{P}Gap": ms(rand), f"Cr{P}Wins": f"{sum(a > b for a, b in zip(wiki, rand))}/{len(rand)}"})
    return ex


def eightb_stats():
    """Llama-3.1-8B rows (3B recipes transferred, not re-gated); kept out of the 11-setting predictor."""
    ex = {}
    for cell, P in (("llama8b_lora_dbpedia", "EbDbp"), ("llama8b_lora_alpaca", "EbAlp")):
        rd, fd = MAP / cell / "restorers", MAP / cell / "full/realknow_interaction"
        seeds = sorted(int(f.stem[-2:]) for f in rd.glob("seed??.json"))
        seeds = [s for s in seeds if list(fd.glob(f"*seed{s}.json"))]
        if not seeds:
            continue
        c = cell_stats(rd, fd, seeds)
        ex.update({f"{P}N": len(seeds), f"{P}PostA": ms(c["postA"]), f"{P}PostB": ms(c["postB"]),
                   f"{P}CfK": ms(c["cf8"]), f"{P}DirectPeak": ms(c["direct_peak"]), f"{P}DirectK": ms(c["direct8"]),
                   f"{P}LpZero": f"{np.mean(c['lp0']):.2f}", f"{P}Type": c["type"], f"{P}TypeGain": c["type_gain"],
                   f"{P}WikiTT": f"{np.mean([v[-1] for v in c['cf_curve']]):.2f}", f"{P}CfGain": ms(c["cf8_gain"]), f"{P}Util": f"{np.mean(c['util']):.2f}"})
    return ex


def failed_seed_stats(cells, forgot, sp):
    """Final seeds whose interfering-task score is under half their setting's median: did not learn the task.
    Primary numbers keep every seed; this is the sensitivity check without them."""
    ex, keep, bad = {}, {}, {}
    for p in forgot:
        u = np.array(cells[p]["util"]); keep[p] = u >= 0.5 * np.median(u); bad[p] = int((~keep[p]).sum())
    ex["FsN"] = sum(bad.values()); ex["FsCells"] = " ".join(p for p in forgot if bad[p])
    v = lambda p, k: np.array(cells[p][k])[keep[p]]
    for p in forgot:
        if bad[p]:
            P = "Fs" + p.capitalize()
            ex.update({P + "Util": f"{np.array(cells[p]['util'])[~keep[p]].min():.2f}", P + "UtilMed": f"{np.median(cells[p]['util']):.2f}",
                       P + "CfK": ms(v(p, "cf8")), P + "CfGain": ms(v(p, "cf8_gain")), P + "DirectPeak": ms(v(p, "direct_peak")),
                       P + "DirectPeakGain": ms(v(p, "direct_peak_gain"))})
    for key, k in (("FsRho", "cf8"), ("FsRhoGain", "cf8_gain")):
        ex[key] = f"{sp([v(p, 'lp0').mean() for p in forgot], [v(p, k).mean() for p in forgot]):.2f}"
    ex["PredRhoTT"] = f"{sp([np.mean(cells[p]['lp0']) for p in forgot], [np.mean([c[-1] for c in cells[p]['cf_curve']]) for p in forgot]):.2f}"
    return ex


FAM_ = {"dbp": "cls", "agn": "cls", "qdbp": "cls", "fdbp": "cls", "gsm": "gen", "alp": "gen", "falp": "gen",
        "qalp": "gen", "cpt": "gen", "mbpp": "gen", "dpo": "pref"}


def panel_stats(cells, dpts, forgot, sp, rk, fam):
    """Label bootstrap, permutation p-values, one-latent (isotonic) fit, family-vs-severity partials."""
    ex, rng = {}, np.random.default_rng(0)
    NAME = {"dbp": "Dbp", "agn": "Agn", "qdbp": "Qdbp", "fdbp": "Fdbp", "gsm": "Gsm", "alp": "Alp", "falp": "Falp",
            "qalp": "Qalp", "cpt": "Cpt", "mbpp": "Mbpp", "dpo": "Dpo"}
    rows = []
    for p in forgot:
        c = cells[p]; n = len(c["cf8"])
        part = np.mean(c["postB"]) > 0.10        # partial forgetting: the paper reports gain-gap labels
        cf = np.array(c["cf8_gain" if part else "cf8"]); dp = np.array(c["direct_peak_gain" if part else "direct_peak"])
        typ = c["type_gain" if part else "type"]
        labs = []
        for _ in range(10000):
            i = rng.integers(0, n, n)
            labs.append(_label(cf[i].mean(), dp[i].mean(), int((dp[i] > 0).sum()), n))
        pr = float(np.mean([l == typ for l in labs]))
        ex[f"Lb{NAME[p]}"] = f"{pr:.2f}"
        rows.append((p, typ + (" (gain)" if part else ""), pr, {l: float(np.mean([x == l for x in labs])) for l in set(labs)}))
    ex["LbMin"] = f"{min(r[2] for r in rows):.2f}"
    ex["LbNBelowNinety"] = sum(r[2] < 0.90 for r in rows)
    T = ["\\begin{tabular}{llrrrr}", "\\toprule",
         "Setting & Label & blocked & residual & none & interm. \\\\", "\\midrule"]
    LBL = {"dbp": "DBpedia, LoRA", "agn": "AG News, LoRA", "qdbp": "DBpedia, LoRA (Qwen)", "fdbp": "DBpedia, full",
           "gsm": "GSM8K, LoRA", "alp": "Alpaca, LoRA", "falp": "Alpaca, full", "qalp": "Alpaca, LoRA (Qwen)",
           "cpt": "Cont. pretraining", "mbpp": "MBPP+, LoRA", "dpo": "DPO"}
    for p, t, pr, d in rows:
        g = lambda l: f"{d.get(l, 0.0):.2f}"
        T.append(f"{LBL[p]} & {t} & {g('blocked access')} & {g('residual savings')} & {g('no detectable savings')} & {g('intermediate')} \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "labelboot.tex").write_text("\n".join(T) + "\n")
    # permutation p-values for the predictor (two-sided)
    lp = np.array([np.mean(cells[p]["lp0"]) for p in forgot])
    for key, k in (("PredPermP", "cf8"), ("PredPermPGain", "cf8_gain")):
        y = np.array([np.mean(cells[p][k]) for p in forgot]); obs = sp(lp, y)
        null = np.array([sp(lp, rng.permutation(y)) for _ in range(20000)])
        ex[key] = f"{(1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (1 + len(null)):.2g}"
    # one latent: both gaps as monotone functions of the log-prob advantage, map + dose settings
    pts = [(np.mean(cells[p]["lp0"]), np.mean(cells[p]["cf8"]), np.mean(cells[p]["direct_peak"]), fam[p]) for p in forgot]
    anchors = {("Alp", 800), ("Fdbp", 400), ("Dbp", 400)}
    FM = {"Alp": "gen", "Fdbp": "cls", "Dbp": "cls", "DbpHi": "cls"}
    pts += [(x[2], x[3], x[5], FM[x[0]]) for x in dpts if (x[0], x[1]) not in anchors]
    clus = np.array(list(forgot) + [x[0].lower() for x in dpts if (x[0], x[1]) not in anchors])
    X = np.array([q[0] for q in pts]); fams = np.array([q[3] for q in pts])
    ex["OlN"] = len(pts)
    for key, j in (("Wiki", 1), ("Dir", 2)):
        Y = np.array([q[j] for q in pts]); pred = np.empty(len(Y))
        for i in range(len(Y)):
            m = np.arange(len(Y)) != i
            pred[i] = _pava(X[m], Y[m])(X[i])
        res = Y - pred
        ex[f"Ol{key}RTwo"] = f"{1 - (res ** 2).sum() / ((Y - Y.mean()) ** 2).sum():.2f}"
        cls_, gen_ = res[fams == "cls"], res[fams == "gen"]
        diff = cls_.mean() - gen_.mean()
        lab = np.array([f for f in fams if f in ("cls", "gen")]); rr = res[np.isin(fams, ["cls", "gen"])]
        null = []
        for _ in range(20000):
            pl = rng.permutation(lab); null.append(rr[pl == "cls"].mean() - rr[pl == "gen"].mean())
        ex[f"Ol{key}FamDiff"] = f"{diff:.2f}"
        ex[f"Ol{key}FamP"] = f"{(1 + (np.abs(null) >= abs(diff) - 1e-12).sum()) / (1 + len(null)):.3f}"
        from itertools import combinations
        cl = clus[np.isin(fams, ["cls", "gen"])]; U = sorted(set(cl)); n1 = len({c for c, l in zip(cl, lab) if l == "cls"})
        ex_null = [rr[np.isin(cl, co)].mean() - rr[~np.isin(cl, co)].mean() for co in combinations(U, n1)]
        ex[f"Ol{key}FamPClus"] = f"{np.mean(np.abs(ex_null) >= abs(diff) - 1e-12):.2g}"; ex[f"Ol{key}FamNClus"] = len(U)
        # rank-based partial correlation of family (cls=1) with the gap, controlling the log-prob advantage
        sel = np.isin(fams, ["cls", "gen"]); f1 = (fams[sel] == "cls").astype(float)
        rx, ry, rf = rk(X[sel]), rk(Y[sel]), rk(f1)
        def _res(a, b):
            bb = np.c_[np.ones_like(b), b]; return a - bb @ np.linalg.lstsq(bb, a, rcond=None)[0]
        ex[f"Fam{key}Partial"] = f"{np.corrcoef(_res(ry, rx), _res(rf, rx))[0, 1]:.2f}"
        ex[f"Fam{key}Raw"] = f"{np.corrcoef(ry, rf)[0, 1]:.2f}"
    # one latent read by two probes: WikiText gap as a monotone function of the peak direct gap
    D = np.array([q[2] for q in pts]); W = np.array([q[1] for q in pts])
    pred = np.array([_pava(np.delete(D, i), np.delete(W, i))(D[i]) for i in range(len(D))]); res = W - pred
    ex["OlWikiDirRTwo"] = f"{1 - (res ** 2).sum() / ((W - W.mean()) ** 2).sum():.2f}"
    sel = np.isin(fams, ["cls", "gen"]); lab = fams[sel]; rr = res[sel]
    diff = rr[lab == "cls"].mean() - rr[lab == "gen"].mean()
    null = [(lambda pl: rr[pl == "cls"].mean() - rr[pl == "gen"].mean())(rng.permutation(lab)) for _ in range(20000)]
    ex["OlWikiDirFamDiff"] = f"{diff:.2f}"
    ex["OlWikiDirFamP"] = f"{(1 + (np.abs(null) >= abs(diff) - 1e-12).sum()) / (1 + len(null)):.2f}"
    ex["OlWikiDirMaxRes"] = f"{np.abs(res).max():.2f}"
    # post hoc: same fit at the matched budget k=8 for both probes
    D8 = np.array([np.mean(cells[p]["direct8"]) for p in forgot] + [x[4] for x in dpts if (x[0], x[1]) not in anchors])
    pred = np.array([_pava(np.delete(D8, i), np.delete(W, i))(D8[i]) for i in range(len(D8))])
    ex["OlWikiDirEightRTwo"] = f"{1 - ((W - pred) ** 2).sum() / ((W - W.mean()) ** 2).sum():.2f}"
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
        summary[p] = {k: (v if isinstance(v, (str, int)) else
                          [([round(float(y), 4) for y in x] if isinstance(x, list) else round(float(x), 4)) for x in v])
                      for k, v in c.items()}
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
        mac("CfAuc", f"{np.mean(c['cf_auc']):.2f}"); mac("DirAuc", f"{np.mean(c['dir_auc']):.2f}")
        mac("CfAucGain", f"{np.mean(c['cf_auc_gain']):.2f}"); mac("DirAucGain", f"{np.mean(c['dir_auc_gain']):.2f}")
    # cross-cell statistics (pre-registered H2) ---------------------------------
    def rk(a):  # average ranks for ties (proper Spearman)
        a = np.round(np.asarray(a, float), 9); order = np.argsort(a, kind="mergesort"); r = np.empty(len(a))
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
    dex, dpts_all = dose_stats(); extra.update(dex)
    # LoRA DBpedia at 3200 steps can no longer learn A or B even at k=256 (lost plasticity), so its zero gaps
    # say nothing about depth: excluded from pooled statistics, with the inclusive version reported as a check.
    dpts = [x for x in dpts_all if (x[0], x[1]) != ("Dbp", 3200)]
    extra.update({k + "All": v for k, v in panel_stats(cells, dpts_all, forgot, sp, rk, FAM_).items() if k.startswith("Ol")})
    extra.update(panel2_controls()); extra.update(failed_seed_stats(cells, forgot, sp)); extra.update(repairrank_stats()); extra.update(second_review_stats())
    # one-axis check: predictor over the 11 settings plus the eight new dose settings
    pool = [(np.mean(cells[p]["lp0"]), np.mean(cells[p]["cf8"])) for p in forgot]
    pool += [(x[2], x[3]) for x in dpts if (x[0], x[1]) not in (("Alp", 800), ("Fdbp", 400), ("Dbp", 400))]
    _unused = [(lp_, cf_) for (m, d, lp_, cf_, *_) in dpts if (m, d) not in (("Alp", 800), ("Fdbp", 400))]
    extra.update(PredRhoDose=f"{sp([a for a, _ in pool], [b for _, b in pool]):.2f}", PredNDose=len(pool))
    # --- second review W6: robustness of the predictor (11 map settings) ---
    m_ = lambda p, k: float(np.mean(cells[p][k]))
    F = forgot
    extra["PredRhoGain"] = f"{sp([m_(p, 'lp0') for p in F], [m_(p, 'cf8_gain') for p in F]):.2f}"
    extra["PredRhoAuc"] = f"{sp([m_(p, 'lp0') for p in F], [m_(p, 'cf_auc') for p in F]):.2f}"
    extra["PredRhoAucGain"] = f"{sp([m_(p, 'lp0') for p in F], [m_(p, 'cf_auc_gain') for p in F]):.2f}"
    extra["PredRhoDirAuc"] = f"{sp([m_(p, 'lp0') for p in F], [m_(p, 'dir_auc') for p in F]):.2f}"
    extra["BaseRhoLpA"] = f"{sp([m_(p, 'lpA0') for p in F], [m_(p, 'cf8') for p in F]):.2f}"   # likelihood of A alone (no control)
    extra["BaseRhoPostB"] = f"{sp([m_(p, 'postB') for p in F], [m_(p, 'cf8') for p in F]):.2f}"
    FAM = {"dbp": "cls", "agn": "cls", "qdbp": "cls", "fdbp": "cls", "gsm": "gen", "alp": "gen", "falp": "gen",
           "qalp": "gen", "cpt": "gen", "mbpp": "gen", "dpo": "pref"}
    lofo = []
    for fam in ("cls", "gen"):
        keep = [p for p in F if FAM[p] != fam]
        r_ = sp([m_(p, 'lp0') for p in keep], [m_(p, 'cf8') for p in keep]); lofo.append((fam, r_, len(keep)))
    extra["PredLofoCls"] = f"{lofo[0][1]:.2f}"; extra["PredLofoClsN"] = lofo[0][2]
    extra["PredLofoGen"] = f"{lofo[1][1]:.2f}"; extra["PredLofoGenN"] = lofo[1][2]
    # within-family correlations (each family alone)
    for fam, key in (("cls", "PredWithinCls"), ("gen", "PredWithinGen")):
        keep = [p for p in F if FAM[p] == fam]
        extra[key] = f"{sp([m_(p, 'lp0') for p in keep], [m_(p, 'cf8') for p in keep]):.2f}"; extra[key + "N"] = len(keep)
    # ordering check on gain gaps across dose: does the content-free gain reach ~0 while direct gain persists?
    _curves_table(cells)
    summary["_dose"] = [dict(zip(("method", "steps", "lp", "cf8", "d8", "dpk", "A0", "cf32", "d32"), x)) for x in dpts]
    for m in ("Alp", "Fdbp", "Dbp"):
        q = [x for x in dpts if x[0] == m]
        extra[f"Dose{m}RhoWikiDir"] = f"{sp([x[3] for x in q], [x[4] for x in q]):.2f}"
        extra[f"Dose{m}RhoLpDir"] = f"{sp([x[2] for x in q], [x[4] for x in q]):.2f}"
    extra.update(predictor_uncertainty(cells)); extra.update(item_auc())
    extra.update(panel_stats(cells, dpts, F, sp, rk, FAM))
    extra.update(rankbase_stats()); extra.update(instructchat_stats()); extra.update(eightb_stats())
    for k, v in extra.items():
        lines.append(f"\\newcommand{{\\{k[0].lower() + k[1:]}}}{{{v}}}")
    summary["_cross_cell"] = extra
    lines = [l.replace("{-0.00", "{0.00").replace("{-0.0 ", "{0.0 ") for l in lines]   # no negative zeros
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
