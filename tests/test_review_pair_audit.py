"""CPU-only preflight, execution/resume, and evidence-validation checks."""
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recoverable_forgetting.config import ExperimentConfig
from recoverable_forgetting.data.tasks import NewTask
from recoverable_forgetting.review_pair_audit import BUDGETS, preflight, run
from recoverable_forgetting.analysis.review_followup import expected_keys, summarize, validate_complete


class PairAuditTests(unittest.TestCase):
    def test_replay_includes_acquisition_and_all_budgets_then_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ExperimentConfig(output_dir=str(root), method_kwargs={
                "rk_design": "randomized", "rk_phase_a_steps": 3})
            sources = [root / "acquired.json", root / "novice.json"]
            original = []
            for path, branch in zip(sources, ("acquired", "novice")):
                row = {"config": cfg.to_dict(), "branch": branch,
                       "split": {"acquired": 1, "novice": 1},
                       "post_A": {"target_code": {"greedy": .5}},
                       "post_B": {"target_code": {"greedy": .5}},
                       "restudy": [{"k": k, "target_code": {"greedy": .5}} for k in BUDGETS]}
                path.write_text(json.dumps(row)); original.append(row)
            split_path = root / "split.json"; split_path.write_text("{}")
            split = {branch: [{"question": branch, "answers": ["gold"], "id": branch}]
                     for branch in ("acquired", "novice")}
            train_task = NewTask("dbpedia", [("train", "gold")], [], lambda p,r: 1, [])
            utility = NewTask("utility", [], [], lambda p,r: 1, [("test", "gold")])
            output = root / "audit.json"
            fake_score = {"n": 2, "means": {"legacy": .5, "strict_first_line": .5,
                "strict_full_completion": .5, "primary_gold_mean_token_logprob": -.5},
                "items": [{"item_index": x, "prompt": str(x),
                           "prompt_sha256": hashlib.sha256(str(x).encode()).hexdigest(),
                           "gold_variants": ["gold"], "legacy": x,
                           "strict_first_line": x, "strict_full_completion": x,
                           "primary_gold_mean_token_logprob": -.5} for x in (0, 1)]}
            with patch("recoverable_forgetting.review_pair_audit.preflight",
                       return_value=(cfg, original, root, "hash")), \
                 patch("recoverable_forgetting.pipeline.build_models", return_value=(None, None, None, None)), \
                 patch("recoverable_forgetting.pipeline._seed_everything"), \
                 patch("recoverable_forgetting.realknow_memory.build_realknow_split", return_value=split), \
                 patch("recoverable_forgetting.realknow_memory.split_path", return_value=split_path), \
                 patch("recoverable_forgetting.pipeline._eval_new_task", return_value=.7), \
                 patch("recoverable_forgetting.checkpoint.load_into", return_value=True), \
                 patch("recoverable_forgetting.data.tasks.load_task", return_value=train_task), \
                 patch("recoverable_forgetting.data.review_tasks.heldout_interference", return_value=utility), \
                 patch("recoverable_forgetting.review_followup.evaluate", return_value=fake_score), \
                 patch("recoverable_forgetting.facts_memory._train") as train:
                artifact = run(*sources, output)
                self.assertEqual(artifact["status"], "complete")
                self.assertTrue(artifact["spec"]["acquisition_reconstructed"])
                self.assertEqual(train.call_count, 11)
                self.assertEqual(len(artifact["cells"]), 12)
                validate_complete(artifact)
                bad = json.loads(json.dumps(artifact))
                bad["cells"][0]["evaluation"] = {}
                with self.assertRaisesRegex(ValueError, "evaluation view"):
                    validate_complete(bad)
                bad = json.loads(json.dumps(artifact))
                item = bad["cells"][0]["evaluation"]["canonical"]["A"]["items"][0]
                item["gold_variants"] = ["changed"]
                with self.assertRaisesRegex(ValueError, "items changed"):
                    validate_complete(bad)
                bad = json.loads(json.dumps(artifact))
                bad["cells"][0]["interference_task_accuracy"] = float("nan")
                with self.assertRaisesRegex(ValueError, "utility"):
                    validate_complete(bad)
                run(*sources, output)
                self.assertEqual(train.call_count, 11)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([{"output": str(output)}]))
            stats = summarize(manifest)
            self.assertEqual(stats["completed"], {root.name: 1})
            self.assertIsNone(stats["summary"][0]["final_gap"]["sd"])
            self.assertEqual(len(stats["stage_summary"]), 21)
            gaps = [r for r in stats["stage_summary"] if r["target"] == "A_minus_B"]
            self.assertEqual(len(gaps), 4)
            self.assertTrue(all(r["mean"] == 0 for r in gaps))
            utility = [r for r in stats["stage_summary"]
                       if r["metric"] == "interference_task_accuracy"]
            self.assertEqual(len(utility), 1)
            self.assertEqual(utility[0]["mean"], .7)
            acquisition = next(row for row in stats["stage_summary"] if
                row["stage"] == "acquisition" and row["target"] == "A" and row["metric"] == "legacy")
            self.assertEqual(acquisition["mean"], .5)
            self.assertIsNone(acquisition["sd"])
            artifact["cells"].pop()
            with self.assertRaisesRegex(ValueError, "missing cells"):
                validate_complete(artifact)

    def test_duplicate_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps([{"output": "same"}, {"output": "same"}]))
            with self.assertRaisesRegex(ValueError, "duplicate output"):
                summarize(path)

    def test_preflight_rejects_different_paired_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{branch}.json" for branch in ("acquired", "novice")]
            for seed, (path, branch) in enumerate(zip(paths, ("acquired", "novice"))):
                path.write_text(json.dumps({"branch": branch, "config": {"seed": seed}}))
            with self.assertRaisesRegex(ValueError, "configs differ"):
                preflight(*paths)

    def test_expected_original_audit_has_21_cells(self):
        self.assertEqual(len(expected_keys({"budgets": list(BUDGETS)})), 21)


if __name__ == "__main__":
    unittest.main()
