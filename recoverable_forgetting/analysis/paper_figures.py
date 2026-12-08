"""Rebuild the ICLR manuscript's static figures without running experiments.

Chart map / contracts
---------------------
Main recovery: stage comparisons plus independently restarted budget curves;
all 9/7/7/7 seeds, paired mean +/- sample SD, no continuous-trajectory inference.
Semantic transfer: two matched recovery panels, seven seeds, unseen phrasing.
Decoder diagnostics: sampled recovery distinct from analytical/extrapolated
values; four methods within the fixed Qwen3-4B extk experiment only.
Codebook: loss/accessibility, recovery, and paired observed examples-to-criterion
for three seeds. Facts/full tuning keep loss and recovery with their own units.
Temporal: paired final/trajectory fractions, validated against stored recovery.
Kernel: scatter, distributions, and run correlations; selected-run status is
explicit and no predictive superiority over confidence baselines is claimed.

Surface: existing ICLR LaTeX PDF, 5.5-inch figures, PNG companions. Blue/neutral
acquisition contrasts and blue/orange method contrasts; markers, dashes and
hatching retain grayscale distinctions. Multiple recovery curves are deliberate:
they ask the same learning-budget question under different interventions.
Inspect both exports and the rebuilt manuscript before delivery.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import figures
from .codebook_savings import _arm_savings, _draw, _load_arm
from .realknow_figure import build_figure
from .semantic_holdout_figure import _load_runs, build_figure as semantic_figure
from .uncertainty_figure import build_figure as uncertainty_figure
import json
from shutil import copy2


def build(results: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    build_figure(results, output / "fig_realknow_counterfactual.png")
    uncertainty_figure(output / "fig_realknow_counterfactual.statistics.json",
                       output / "fig_uncertainty_summary.pdf")
    semantic_runs = _load_runs(results / "semantic_holdout_llama3b/semantic_holdout")
    semantic_summary = json.loads((results / "semantic_holdout_llama3b" /
                                   "semantic_holdout_summary.json").read_text())
    semantic_figure(semantic_runs, semantic_summary, output / "fig_semantic_holdout.png")

    figures.apply_style()
    # Explicit experiment scope prevents accidental pooling across model/task
    # recipes and avoids incorporating unrelated new follow-up experiments.
    decoder_scope = results / "extk/qwen3-4b"
    figures.fig1_decomposition(figures.load_results(str(decoder_scope)), str(output))
    figures.fig_confound(str(decoder_scope), str(output))
    figures.fig_recovery(str(results), str(output))
    figures.fig_pareto(str(results), str(output))
    figures.fig_trace_eviction(str(results), str(output))
    for extension in ("png", "pdf"):
        copy2(output / "trace" / f"fig_trace_eviction.{extension}",
              output / f"fig_trace_eviction.{extension}")
    figures.fig_cure(str(results), str(output))
    figures.fig_sharpness(str(results), str(output))
    figures.fig_temporal(str(results), str(output))
    figures.fig3_mechanism("results/mechanism", str(output), results_dir=str(results))

    for family, subdir, filename, noun, xlabel, ylabel in (
        ("codebook_llama3b_sharp", "codebook_memory", "fig_counterfactual",
         "codebook", "restudy examples $k$ (log scale)", "target-code recall"),
        ("facts_llama3b", "facts_memory", "fig_facts_counterfactual",
         "acquired facts", "restudy microbatches $k$ (log scale)", "fact recall"),
        ("realknow_fullft_llama3b", "realknow_memory", "fig_fullft_counterfactual",
         "base-known set", "restudy microbatches $k$ (log scale)", "answer recall"),
    ):
        runs = _load_arm(str(results / family), subdir)
        rows = _arm_savings(runs, family)
        if {row["seed"] for row in rows} != {1, 2, 42}:
            raise ValueError(f"unexpected manuscript seed set: {family}")
        _draw(str(output / f"{filename}.png"), rows, [], {
            "noun": noun, "drop_lbl": "greedy recall drop", "xlbl": xlabel, "ylbl": ylabel,
        })


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/recoverable_forgetting"))
    parser.add_argument("--output", type=Path, default=Path("paper_iclr2027/figures"))
    args = parser.parse_args()
    build(args.results, args.output)


if __name__ == "__main__":
    main()
