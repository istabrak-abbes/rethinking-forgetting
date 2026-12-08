"""CPU-only checks for manuscript data selection and numerical annotations."""
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from recoverable_forgetting.analysis.realknow_figure import (
    PRETRAINED_SEEDS, _curves, _load_branches,
)
from recoverable_forgetting.analysis.codebook_savings import _load_arm
from recoverable_forgetting.analysis.paper_table_statistics import describe, latex_cell, summarize
from recoverable_forgetting.analysis.uncertainty_figure import load_rows
from recoverable_forgetting.analysis.realknow_review34 import (
    _load as load_review_runs, summarize_qwen, summarize_syntax,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/recoverable_forgetting"


def statistic_rows(value):
    """Visit numerical summaries without treating budgets/seeds as outcomes."""
    if isinstance(value, dict):
        if "mean" in value and ("per_seed" in value or "sd" in value):
            yield value
        else:
            for child in value.values():
                yield from statistic_rows(child)
    elif isinstance(value, list):
        for child in value:
            yield from statistic_rows(child)


def gsm_original_stages():
    """Recompute original stage summaries from the retained item flags."""
    root = RESULTS / "review_20260908_gsm8k_confirmation"
    runs = []
    for seed in (60, 61, 62, 63, 64):
        audit = json.loads((root / f"scoring_audit_seed{seed}.json").read_text())
        if audit["status"] != "complete":
            raise ValueError("incomplete GSM confirmation")
        source = json.loads(Path(audit["spec"]["source"]).read_text())
        if source["config"]["seed"] != seed:
            raise ValueError("unexpected GSM seed")
        runs.append(source)
    result = {}
    for target, label in (("acquired_A", r"Acquired $A$"),
                          ("acquired_C", r"Acquired $C$"),
                          ("novice_B", r"Withheld $B$")):
        before = [np.mean(run["post_A"][target]["per_item"]) for run in runs]
        after = [np.mean(run["post_B"][target]["per_item"]) for run in runs]
        result[label] = [describe(before), describe(after),
                         describe([a-b for a, b in zip(before, after)])]
    return result


class LoaderTests(unittest.TestCase):
    def test_sample_sd_uses_n_minus_one(self):
        self.assertEqual(describe([1, 2, 3])["sd"], 1.0)

    def test_small_nonzero_sd_remains_visible(self):
        self.assertEqual(latex_cell({"mean": .99777778, "sd": .003849}),
                         r"$0.998\pm0.004$")
        self.assertEqual(latex_cell({"mean": 1., "sd": 0.}), r"$1.00\pm0.00$")
        self.assertEqual(latex_cell({"mean": .99999, "sd": .00003}),
                         r"$0.99999\pm0.00003$")

    def test_sd_requires_multiple_finite_seeds(self):
        for values in ([1], [1, float("nan")]):
            with self.assertRaises(ValueError):
                describe(values)

    def test_missing_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                _load_branches(Path(directory), (42,))

    def test_duplicate_seed_branch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"branch": "acquired", "config": {"seed": 42},
                   "restudy": [{"k": 8, "target_code": {"greedy": .5}}]}
            for name in ("first.json", "second.json"):
                (root / name).write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _load_branches(root, (42,))

    def test_mismatched_budget_grids_are_rejected(self):
        runs = [{"restudy": [{"k": k, "target_code": {"greedy": .5}}]}
                for k in (2, 8)]
        with self.assertRaises(ValueError):
            _curves(runs)


@unittest.skipUnless(RESULTS.exists(), "local experimental artifacts unavailable")
class ManuscriptArtifactTests(unittest.TestCase):
    def test_gsm_confirmation_stages_match_raw_item_flags(self):
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        table = appendix.split(r"\label{tab:gsm-confirmation-stages}", 1)[1].split(r"\end{table}", 1)[0]
        for label, stats in gsm_original_stages().items():
            self.assertIn(label + " & " + " & ".join(latex_cell(s) for s in stats), table)

    def test_gsm_confirmation_budgets_match_all_scorers(self):
        from recoverable_forgetting.analysis.review_followup import summarize as audit_summary
        audit = audit_summary(RESULTS / "review_20260908_gsm8k_confirmation/audit_manifest.json")
        self.assertEqual(audit["completed"], {"review_20260908_gsm8k_confirmation": 5})
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        table = appendix.split(r"\label{tab:gsm-confirmation-budgets}", 1)[1].split(r"\end{table}", 1)[0]
        for metric, label in (("legacy", "Original verifier"),
                              ("strict_first_line", "Exact first answer"),
                              ("strict_full_completion", "Exact whole completion")):
            block = table.split(label, 1)[1].split(r"\midrule", 1)[0]
            rows = {(r["k"], r["restudy"]): r for r in audit["summary"]
                    if r["order"] == "historical" and r["metric"] == metric}
            self.assertEqual(len(rows), 10)
            for k in (2, 4, 8, 16, 32):
                values = [rows[k, arm] for arm in ("direct", "disjoint")]
                self.assertTrue(all(r["complete_family"] and r["n_seeds"] == 5 for r in values))
                cells = [latex_cell(r[field]) for r in values for field in ("final_gap", "gain_gap")]
                self.assertIn(str(k) + " & " + " & ".join(cells), block)

    def test_gsm_scoring_transition_counts_match_raw_items(self):
        root = RESULTS / "review_20260908_gsm8k_confirmation"
        counts = {}
        for arm in ("A", "C"):
            total = already_credited = 0
            for seed in (60, 61, 62, 63, 64):
                audit = json.loads((root / f"scoring_audit_seed{seed}.json").read_text())
                self.assertEqual(audit["status"], "complete")
                cells = {tuple(c["key"]): c for c in audit["cells"]}
                baseline = cells["baseline", 0, "none", 1.]["evaluation"]["canonical"]["A"]["items"]
                after = cells["historical", 8, arm, 1.]["evaluation"]["canonical"]["A"]["items"]
                self.assertEqual(len(baseline), len(after))
                for start, end in zip(baseline, after):
                    self.assertEqual(start["prompt_sha256"], end["prompt_sha256"])
                    if not start["strict_first_line"] and end["strict_first_line"]:
                        total += 1
                        already_credited += bool(start["legacy"])
            counts[arm] = total, already_credited
        self.assertEqual(counts, {"A": (422, 257), "C": (416, 260)})
        text = " ".join((ROOT / "paper_iclr2027/appendix.tex").read_text().split())
        self.assertIn("Of 422 acquired-target items", text)
        self.assertIn("257 were already credited", text)
        self.assertIn("the disjoint counts are 260 of 416", text)

    def test_semantic_audit_tables_match_all_views_and_budgets(self):
        from recoverable_forgetting.analysis.review_followup import summarize as audit_summary
        audit = audit_summary(RESULTS / "review_20260907/manifest.json")
        rows = {(row["view"], row["k"], row["restudy"]): row for row in audit["summary"]
                if row["family"] == "semantic_holdout_llama3b"
                and row["order"] == "historical" and row["metric"] == "strict_first_line"}
        self.assertTrue(rows and all(row["complete_family"] for row in rows.values()))
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        headline = appendix.split(r"\label{tab:semantic-exact-audit}", 1)[1].split(r"\end{table}", 1)[0]
        budgets = appendix.split(r"\label{tab:semantic-audit-budgets}", 1)[1].split(r"\end{table}", 1)[0]
        views = (("development", "Development"), ("record", "Record (new)"),
                 ("interview", "Interview (new)"))
        for view, label in views:
            cells = [latex_cell(rows[view, 8, arm][field])
                     for arm in ("direct", "disjoint") for field in ("final_gap", "gain_gap")]
            self.assertIn(label + " & " + " & ".join(cells), headline)
        for budget in (2, 4, 8, 16, 32):
            cells = [latex_cell(rows[view, budget, arm]["final_gap"])
                     for view, _ in views for arm in ("direct", "disjoint")]
            self.assertIn(str(budget) + " & " + " & ".join(cells), budgets)

    def test_headline_exact_table_matches_each_complete_family(self):
        from recoverable_forgetting.analysis.review_followup import summarize as audit_summary
        audit = audit_summary(RESULTS / "review_20260908_pairs/manifest.json")
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        table = appendix.split(r"\label{tab:pretrained-exact}", 1)[1].split(r"\end{table}", 1)[0]
        for family, label in (("realknow_llama3b", "Pretrained-answer selection"),
                              ("realknow_llama3b_randomized", "Randomized acquisition")):
            block = table.split(label, 1)[1].split(r"\midrule", 1)[0]
            for metric, scorer in (("legacy", "Original verifier"),
                                   ("strict_first_line", "Exact first answer"),
                                   ("strict_full_completion", "Exact whole completion")):
                rows = [row for row in audit["summary"] if row["family"] == family
                        and row["order"] == "historical" and row["k"] == 8
                        and row["metric"] == metric]
                self.assertEqual(len(rows), 1)
                row = rows[0]
                self.assertTrue(row["complete_family"])
                expected = scorer + " & " + " & ".join(
                    latex_cell(row[field]) for field in ("final_gap", "gain_gap"))
                self.assertIn(expected, block)

    def test_exact_budget_table_matches_each_complete_factorial(self):
        from recoverable_forgetting.analysis.review_followup import summarize as audit_summary
        audit = audit_summary(RESULTS / "review_20260907/manifest.json")
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        table = appendix.split(r"\label{tab:exact-budgets}", 1)[1].split(r"\end{table}", 1)[0]
        for family, label in (
            ("realknow_llama3b_interaction", "Llama-3.2-3B"),
            ("realknow_qwen1p7b_interaction_strong_b800", "Qwen3-1.7B, 800 interference microbatches"),
        ):
            block = table.split(label, 1)[1].split(r"\midrule", 1)[0]
            rows = {(r["k"], r["restudy"]): r for r in audit["summary"]
                    if r["family"] == family and r["order"] == "historical"
                    and r["metric"] == "strict_first_line"}
            for k in (2, 4, 8, 16, 32):
                direct, disjoint = rows[k, "direct"], rows[k, "disjoint"]
                self.assertTrue(direct["complete_family"] and disjoint["complete_family"])
                cells = [latex_cell(r[field]) for r in (direct, disjoint)
                         for field in ("final_gap", "gain_gap")]
                self.assertIn(str(k) + " & " + " & ".join(cells), block)

    def test_gsm_calibration_table_matches_complete_grid(self):
        from recoverable_forgetting.review_gsm_calibration import select
        from recoverable_forgetting.review_confirmation import eligibility
        manifest = RESULTS / "review_20260908_gsm8k_calibration/manifest.json"
        calibration = select(manifest)
        original = json.loads(Path(json.loads(manifest.read_text())["pilot"]).read_text())
        runs = [("400 (original pilot)", original)] + [
            (f"{d['depth']:,}", json.loads(Path(d["result"]).read_text()))
            for d in calibration["decisions"]]
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        for label, run in runs:
            a = run["post_B"]["acquired_A"]["greedy"]
            c = run["post_B"]["acquired_C"]["greedy"]
            utility = run["b_task_acc"]
            eligible = "Yes" if eligibility(run)["eligible"] else "No"
            self.assertIn(f"{label} & ${a:.2f}$ & ${c:.2f}$ & ${utility:.2f}$ & {eligible}",
                          appendix)
        self.assertEqual(calibration["selected"]["depth"], 800)

    def test_model_sds_match_table(self):
        # The model-scale comparison is deliberately secondary in this revision.
        manuscript = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        for family in ("llama1b", "llama3b", "llama8b_v2", "qwen1p7b", "qwen4b",
                       "fullft_llama1b", "fullft_llama3b"):
            seeds = PRETRAINED_SEEDS if family == "llama3b" else (1, 2, 42)
            runs = _load_branches(RESULTS / f"realknow_{family}/realknow_memory", seeds)
            k, a = _curves(runs[s]["acquired"] for s in seeds)
            _, b = _curves(runs[s]["novice"] for s in seeds)
            values = (a-b)[:, k == 8].ravel()
            cell = latex_cell(describe(values))
            self.assertIn(cell, manuscript, family)

    def test_control_and_model_sd_rows_match_source_statistics(self):
        manuscript = (ROOT / "paper_iclr2027/main.tex").read_text()
        appendix = (ROOT / "paper_iclr2027/appendix.tex").read_text()
        stats = summarize(RESULTS)
        saved = json.loads((ROOT / "paper_iclr2027/table_statistics.json").read_text())
        self.assertEqual(stats, saved)
        for section in ("controls", "models"):
            fields = ("final8", "gain8") if section == "controls" else ("drop", "final8", "gain8")
            for name, row in stats[section].items():
                cells = " & ".join(latex_cell(row[field]) for field in fields)
                if section == "models":
                    full = " & ".join(latex_cell(row[field]) for field in
                                      ("drop", "final8", "final16", "gain8"))
                    self.assertIn(full, appendix)
                elif name == "full":
                    # Full-tuning result moved to the budget-explicit model table.
                    block = appendix.split(r"\label{tab:models-budgets}", 1)[1].split(r"\end{table}", 1)[0]
                    self.assertIn(latex_cell(row["final8"]), block)
                    self.assertIn(latex_cell(row["gain8"]), block)
                else:
                    self.assertIn(cells, manuscript)
        self.assertNotIn("& Seeds &", manuscript)
        self.assertIsNone(stats["post_interference_matched"]["sd"])

    def test_uncertainty_summary_retains_source_intervals_and_interaction(self):
        source = ROOT / "paper_iclr2027/figures/fig_realknow_counterfactual.statistics.json"
        rows = load_rows(source)
        self.assertEqual([row["kind"] for row in rows],
                         ["observational"] + ["randomized"] * 4 + ["interaction"])
        self.assertTrue(all(row["ci95"][0] > 0 for row in rows[:-1]))
        self.assertLess(rows[-1]["ci95"][0], 0)
        self.assertGreater(rows[-1]["ci95"][1], 0)
        np.testing.assert_allclose(rows[-1]["per_seed"],
                                   np.subtract(rows[2]["per_seed"], rows[3]["per_seed"]))
        saved = json.loads((source.parent / "fig_uncertainty_summary.statistics.json").read_text())
        self.assertEqual(rows, saved["rows"])
        self.assertIn("sample SD", saved["interval"])
        for row in rows:
            self.assertAlmostEqual(row["sd"], np.std(row["per_seed"], ddof=1))

    def test_prose_mean_sd_values_are_supported_by_saved_seed_statistics(self):
        sources = (
            ROOT / "paper_iclr2027/table_statistics.json",
            ROOT / "paper_iclr2027/figures/fig_realknow_counterfactual.statistics.json",
            RESULTS / "review34_statistics.json",
            RESULTS / "review34_statistics_qwen_strong_b800.json",
            RESULTS / "realknow_llama3b_interaction/realknow_transfer/summary.json",
        )
        valid = set()
        def admit(values):
            self.assertGreaterEqual(len(values), 3)
            self.assertTrue(np.isfinite(values).all())
            for digits in (2, 3):
                valid.add((f"{np.mean(values):.{digits}f}", f"{np.std(values, ddof=1):.{digits}f}"))

        # New campaigns must supply complete seed-level evidence, not literal
        # manuscript numbers added to an allowlist.
        from recoverable_forgetting.analysis.severity_figure import load_campaign, DEPTHS, DOSES
        for axis, depths in (("interference", DEPTHS), ("severity", DOSES)):
            for depth in depths:
                rows = load_campaign(RESULTS, axis, depth)
                for key in ("after_acquisition", "after_interference", "withheld_after_interference", "dbpedia_training_pool"):
                    admit([r[key] for r in rows])
                for budget in rows[0]["budgets"]:
                    for key in rows[0]["budgets"][budget]:
                        admit([r["budgets"][budget][key] for r in rows])
        mechanism = [json.loads((RESULTS / "mechanism_20260910" / f"seed{s}/result.json").read_text())
                     for s in range(90, 95)]
        self.assertTrue(all(r["status"] == "complete" for r in mechanism))
        for arm in mechanism[0]["arms"]:
            for metric in mechanism[0]["arms"][arm]["means"]:
                admit([r["arms"][arm]["means"][metric] for r in mechanism])
        for arm in ("direct", "disjoint"):
            admit([r["arms"][arm]["means"]["strict_first_line"] -
                   r["arms"]["unrelated_qa"]["means"]["strict_first_line"] for r in mechanism])
        from collections import defaultdict
        for source, grouping, expected in (
            ("persistence_diagnostic_20260908/prediction_summary_verified.json", ("metric", "model", "subset"), (73, 74, 75)),
            ("nonclassification_20260909/summary.json", ("metric", "mode"), (82, 83, 84, 85, 86)),
        ):
            summary = json.loads((RESULTS / source).read_text())
            self.assertEqual(summary["status"], "complete")
            if source.startswith("nonclassification"):
                from recoverable_forgetting.nonclassification_confirmation import summarize as nonclass_summary
                # Reconstruct the stored summary from completed run artifacts.
                self.assertEqual(summary, nonclass_summary(RESULTS / "nonclassification_20260909/manifest.json"))
            groups = defaultdict(list)
            for row in summary["per_seed"]:
                groups[tuple(row[key] for key in grouping)].append(row)
            for rows in groups.values():
                self.assertEqual(tuple(sorted(r["seed"] for r in rows)), expected)
                for key, value in rows[0].items():
                    if isinstance(value, float):
                        admit([r[key] for r in rows])
        for source in sources:
            for row in statistic_rows(json.loads(source.read_text())):
                sd = np.std(row["per_seed"], ddof=1) if "per_seed" in row else row["sd"]
                for digits in (2, 3):
                    valid.add((f"{row['mean']:.{digits}f}", f"{sd:.{digits}f}"))
                # The main text expresses alternate-minus-canonical, while the
                # transfer source stores the opposite contrast. SD is unchanged.
                if source.name == "summary.json":
                    valid.add((f"{-row['mean']:.2f}", f"{sd:.2f}"))
        # New scoring audits are independent replays. Only complete families
        # may support manuscript estimates; do not admit interim seed means.
        from recoverable_forgetting.analysis.review_followup import summarize as audit_summary
        audit_rows = []
        for stats in gsm_original_stages().values():
            for stat in stats:
                for digits in (2, 3):
                    valid.add((f"{stat['mean']:.{digits}f}", f"{stat['sd']:.{digits}f}"))
        for manifest in ("review_20260907/manifest.json", "review_20260908_pairs/manifest.json",
                         "review_20260908_gsm8k_confirmation/audit_manifest.json"):
            audit = audit_summary(RESULTS / manifest)
            audit_rows.extend(audit["summary"] + audit["stage_summary"])
        for row in audit_rows:
            if not row["complete_family"]:
                continue
            stats = ([{"mean": row["mean"], "sd": row["sd"]}]
                     if "mean" in row else list(statistic_rows(row)))
            for stat in stats:
                if stat["sd"] is not None:
                    for digits in (2, 3):
                        valid.add((f"{stat['mean']:.{digits}f}", f"{stat['sd']:.{digits}f}"))
        for filename in ("main.tex", "appendix.tex", "generated/acquisition_dose_rows.tex",
                         "generated/severity_rows.tex", "generated/severity_gain_rows.tex"):
            manuscript = (ROOT / "paper_iclr2027" / filename).read_text()
            for pair in re.findall(r"(-?\d+\.\d+)\\pm(\d+\.\d+)", manuscript):
                self.assertTrue(pair in valid, (filename, pair))
            self.assertNotRegex(manuscript, r"\$\[-?\d+\.\d+,\d+\.\d+\]\$")
        main = (ROOT / "paper_iclr2027/main.tex").read_text()
        self.assertIn(r"gaps are $0.64\pm0.13$ and $0.65\pm0.13$", main)

    def test_review_sds_match_raw_paired_runs(self):
        for family, filename in (
            ("realknow_qwen1p7b_interaction", "review34_statistics.json"),
            ("realknow_qwen1p7b_interaction_strong_b800", "review34_statistics_qwen_strong_b800.json"),
        ):
            saved = json.loads((RESULTS / filename).read_text())
            runs = load_review_runs(RESULTS / family / "realknow_interaction", "randomized_interaction")
            self.assertEqual(len(runs), 7)
            qwen = summarize_qwen(runs, np.random.default_rng(0), 10)
            for actual, expected in zip(statistic_rows(qwen), statistic_rows(saved["qwen_factorial"]), strict=True):
                self.assertAlmostEqual(actual["mean"], expected["mean"])
                self.assertAlmostEqual(actual["sd"], expected["sd"])
        runs = load_review_runs(RESULTS / "realknow_llama3b_interaction/realknow_syntax",
                                "controlled_syntax_gradient_sweep")
        self.assertEqual(len(runs), 7)
        syntax = summarize_syntax(runs, np.random.default_rng(0), 10)
        for actual, expected in zip(statistic_rows(syntax), statistic_rows(saved["llama_syntax"]), strict=True):
            self.assertAlmostEqual(actual["mean"], expected["mean"])
            self.assertAlmostEqual(actual["sd"], expected["sd"])

    def test_codebook_cost_is_on_observed_grid(self):
        runs = _load_arm(str(RESULTS / "codebook_llama3b_sharp"))
        self.assertEqual(set(runs), {1, 2, 42})
        for branches in runs.values():
            tau = min(.8, .8 * branches["acquired"]["post_A"]["target_code"]["greedy"])
            costs = [next(row["k"] for row in branches[b]["restudy"]
                          if row["target_code"]["greedy"] >= tau)
                     for b in ("acquired", "novice")]
            self.assertEqual(costs, [16, 64])

    def test_temporal_percentage_matches_saved_fractions(self):
        for path in (RESULTS / "temporal2/temporal").glob("*.json"):
            row = json.loads(path.read_text())
            calculated = (row["evicted_sampling_final"] - row["evicted_after_temporal"]) / row["evicted_sampling_final"]
            self.assertAlmostEqual(calculated, row["temporal_recovers_of_evicted"])
            self.assertGreaterEqual(calculated, .21)
            self.assertLess(calculated, .37)

    def test_saved_plot_summaries_agree_with_seed_curves(self):
        summary = json.loads((ROOT / "paper_iclr2027/figures/fig_realknow_counterfactual.statistics.json").read_text())
        for key in ("headline", "randomized"):
            for row in summary[key]["savings_by_budget"].values():
                self.assertAlmostEqual(row["mean"], float(np.mean(row["per_seed"])), places=6)
                self.assertLessEqual(row["ci95"][0], row["mean"])
                self.assertGreaterEqual(row["ci95"][1], row["mean"])


if __name__ == "__main__":
    unittest.main()
