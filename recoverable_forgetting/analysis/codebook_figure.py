"""Render the codebook-memory summary figure.

Usage:
  python -m recoverable_forgetting.analysis.codebook_figure \
      --results results/recoverable_forgetting \
      --out figures/
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from html import escape
from statistics import mean, stdev


BRANCH_ORDER = ["acquired", "novice", "exposure"]
BRANCH_LABEL = {
    "acquired": "acquired",
    "novice": "novice",
    "exposure": "exposure",
}
PHASE_LABEL = ["base", "after A", "after B"]


def _load_rows(results_dir: str):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "codebook_memory", "*.json"))):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if "config" not in d or "branch" not in d:
            continue
        rows.append(d)
    return rows


def _mean_sd(vals):
    vals = [v for v in vals if v == v]
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return vals[0], 0.0
    return mean(vals), stdev(vals)


def _agg(rows):
    out = defaultdict(lambda: defaultdict(list))
    for d in rows:
        b = d["branch"]
        out[b]["base"].append(d["base"]["target_code"]["greedy"])
        out[b]["after_a"].append(d["post_A"]["target_code"]["greedy"])
        out[b]["after_b"].append(d["post_B"]["target_code"]["greedy"])
        out[b]["reach"].append(d["post_B"]["target_code"]["reach"])
        out[b]["semantic"].append(d["post_B"]["semantic"]["closed_accuracy"])
        for row in d.get("restudy", []):
            out[b][f"restudy_{row['k']}"].append(row["target_code"]["greedy"])
    return out


def render(results_dir: str, out_dir: str):
    rows = _load_rows(results_dir)
    if not rows:
        print("no codebook-memory results found")
        return

    agg = _agg(rows)
    os.makedirs(out_dir, exist_ok=True)
    colors = {"acquired": "#2f6fdf", "novice": "#e07a1f", "exposure": "#2fa35c"}
    text_dark = "#1f2937"
    text_muted = "#6b7280"
    line = "#cfd6df"

    W, H = 1600, 560
    margin = 42
    panel_gap = 24
    panel_w = (W - 2 * margin - 2 * panel_gap) / 3.0
    panel_h = 420
    top = 80

    def panel_x(i):
        return margin + i * (panel_w + panel_gap)

    def svg_rect(x, y, w, h, fill="none", stroke="none", sw=1, rx=10):
        return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'

    def svg_text(x, y, s, size=14, fill=text_dark, anchor="start", weight="normal", rotate=None):
        extra = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                f'text-anchor="{anchor}" font-weight="{weight}"{extra}>'
                f'{escape(str(s))}</text>')

    def svg_line(x1, y1, x2, y2, stroke=line, sw=1.2, dash=None):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>')

    def y_map(val, y0, y1):
        return y1 - max(0.0, min(1.0, val)) * (y1 - y0)

    def draw_y_grid(x0, x1, y0, y1, ticks=(0, 0.25, 0.5, 0.75, 1.0)):
        parts = []
        for t in ticks:
            yy = y_map(t, y0, y1)
            parts.append(svg_line(x0, yy, x1, yy, stroke="#e8edf3", sw=1))
            parts.append(svg_text(x0 - 8, yy + 4, f"{t:.2f}" if t else "0", size=11,
                                  fill=text_muted, anchor="end"))
        return parts

    def draw_bar_group(x0, y0, y1, labels, branch_means, branch_errs, title, ylabel):
        parts = []
        parts += [svg_rect(x0, top, panel_w, panel_h, fill="#ffffff", stroke="#dfe5ec", sw=1.2)]
        parts += [svg_text(x0 + 18, top + 28, title, size=17, weight="600")]
        parts += [svg_text(x0 + 18, top + 52, ylabel, size=12, fill=text_muted)]
        plot_x0 = x0 + 56
        plot_x1 = x0 + panel_w - 18
        plot_y0 = y0
        plot_y1 = y1
        parts += draw_y_grid(plot_x0, plot_x1, plot_y0, plot_y1)
        parts += [svg_line(plot_x0, plot_y1, plot_x1, plot_y1, stroke="#94a3b8", sw=1.2)]
        n = len(labels)
        group_centers = [plot_x0 + (i + 0.5) * (plot_x1 - plot_x0) / n for i in range(n)]
        bw = 18
        offsets = [-22, 0, 22]
        for idx, label in enumerate(labels):
            cx = group_centers[idx]
            parts += [svg_text(cx, plot_y1 + 22, label, size=12, fill=text_muted, anchor="middle")]
            for b_i, branch in enumerate(BRANCH_ORDER):
                m = branch_means[branch][idx]
                e = branch_errs[branch][idx]
                bx = cx + offsets[b_i]
                yy = y_map(m, plot_y0, plot_y1)
                parts.append(f'<rect x="{bx - bw/2:.1f}" y="{yy:.1f}" width="{bw:.1f}" '
                             f'height="{plot_y1 - yy:.1f}" fill="{colors[branch]}" '
                             f'fill-opacity="0.88" rx="2"/>')
                if e == e:
                    ylo = y_map(max(0.0, m - e), plot_y0, plot_y1)
                    yhi = y_map(min(1.0, m + e), plot_y0, plot_y1)
                    parts.append(svg_line(bx, ylo, bx, yhi, stroke="#334155", sw=1.1))
                    parts.append(svg_line(bx - 5, ylo, bx + 5, ylo, stroke="#334155", sw=1.1))
                    parts.append(svg_line(bx - 5, yhi, bx + 5, yhi, stroke="#334155", sw=1.1))
        return parts

    # build aggregated statistics
    phase_means = defaultdict(list)
    phase_errs = defaultdict(list)
    for branch in BRANCH_ORDER:
        for key, out_key in (("base", 0), ("after_a", 1), ("after_b", 2)):
            m, s = _mean_sd(agg[branch][key])
            phase_means[branch].append(m)
            phase_errs[branch].append(s)

    restudy_means = defaultdict(dict)
    restudy_errs = defaultdict(dict)
    ks = [1, 4, 16, 64, 128]
    for branch in BRANCH_ORDER:
        for k in ks:
            m, s = _mean_sd(agg[branch].get(f"restudy_{k}", []))
            restudy_means[branch][k] = m
            restudy_errs[branch][k] = s

    post_means = defaultdict(list)
    post_errs = defaultdict(list)
    post_labels = ["post-B greedy", "best-of-16 reach", "semantic after B"]
    for branch in BRANCH_ORDER:
        for key in ("after_b", "reach", "semantic"):
            m, s = _mean_sd(agg[branch][key])
            post_means[branch].append(m)
            post_errs[branch].append(s)

    svg_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#f7f8fb"/>',
        svg_text(margin, 34, "Codebook-memory summary", size=24, weight="700"),
        svg_text(margin, 58, "Acquisition, interference, and recovery across three branches and three seeds.", size=13, fill=text_muted),
    ]

    # legend
    lx = W - 420
    ly = 28
    for i, branch in enumerate(BRANCH_ORDER):
        x = lx + i * 118
        svg_parts.append(svg_rect(x, ly - 12, 14, 14, fill=colors[branch], stroke=colors[branch], sw=1, rx=3))
        svg_parts.append(svg_text(x + 20, ly, BRANCH_LABEL[branch], size=12, fill=text_dark))

    svg_parts.extend(draw_bar_group(
        panel_x(0), top + 76, top + panel_h - 28,
        PHASE_LABEL,
        {b: phase_means[b] for b in BRANCH_ORDER},
        {b: phase_errs[b] for b in BRANCH_ORDER},
        "Code acquisition and interference",
        "target-code greedy accuracy",
    ))
    svg_parts.extend(draw_bar_group(
        panel_x(1), top + 76, top + panel_h - 28,
        post_labels,
        {b: post_means[b] for b in BRANCH_ORDER},
        {b: post_errs[b] for b in BRANCH_ORDER},
        "Post-interference recovery",
        "accuracy / reach / semantic",
    ))
    # custom restudy panel because it needs log-x spacing
    x0 = panel_x(2)
    svg_parts += [svg_rect(x0, top, panel_w, panel_h, fill="#ffffff", stroke="#dfe5ec", sw=1.2)]
    svg_parts += [svg_text(x0 + 18, top + 28, "Restudy sensitivity", size=17, weight="600")]
    svg_parts += [svg_text(x0 + 18, top + 52, "target-code greedy accuracy", size=12, fill=text_muted)]
    plot_x0 = x0 + 56
    plot_x1 = x0 + panel_w - 18
    plot_y0 = top + 76
    plot_y1 = top + panel_h - 52
    svg_parts += draw_y_grid(plot_x0, plot_x1, plot_y0, plot_y1)
    svg_parts += [svg_line(plot_x0, plot_y1, plot_x1, plot_y1, stroke="#94a3b8", sw=1.2)]
    import math

    def x_map(k):
        t = (math.log(k, 2) - math.log(min(ks), 2)) / (math.log(max(ks), 2) - math.log(min(ks), 2))
        return plot_x0 + t * (plot_x1 - plot_x0)

    for k in ks:
        xx = x_map(k)
        svg_parts += [svg_line(xx, plot_y1, xx, plot_y1 + 6, stroke="#94a3b8", sw=1.0),
                      svg_text(xx, plot_y1 + 22, str(k), size=11, fill=text_muted, anchor="middle")]
    for branch in BRANCH_ORDER:
        pts = [(x_map(k), y_map(restudy_means[branch][k], plot_y0, plot_y1), k) for k in ks]
        for (x1, y1v, _), (x2, y2v, _) in zip(pts[:-1], pts[1:]):
            svg_parts.append(svg_line(x1, y1v, x2, y2v, stroke=colors[branch], sw=2.6))
        for x, y, k in pts:
            svg_parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{colors[branch]}"/>')
            e = restudy_errs[branch][k]
            m = restudy_means[branch][k]
            if e == e:
                ylo = y_map(max(0.0, m - e), plot_y0, plot_y1)
                yhi = y_map(min(1.0, m + e), plot_y0, plot_y1)
                svg_parts.append(svg_line(x, ylo, x, yhi, stroke="#334155", sw=1.0))
                svg_parts.append(svg_line(x - 4, ylo, x + 4, ylo, stroke="#334155", sw=1.0))
                svg_parts.append(svg_line(x - 4, yhi, x + 4, yhi, stroke="#334155", sw=1.0))
    svg_parts.append(svg_text(x0 + 16, top + panel_h - 12, "seed means ± sd", size=11, fill=text_muted))

    svg_parts.append("</svg>")
    out = os.path.join(out_dir, "codebook_memory_summary.svg")
    with open(out, "w") as f:
        f.write("\n".join(svg_parts))
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/recoverable_forgetting")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args(argv)
    render(args.results, args.out)


if __name__ == "__main__":
    main()
