import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recoverable_forgetting import replay_forensics as f


class ReplayForensicsTests(unittest.TestCase):
    def test_frozen_input_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input"
            p.write_text("before")
            manifest = {"cells": [list(c) for c in f.CELLS], "repeats": 3,
                        "inputs": {str(p): f.sha(p)}}
            f.check_manifest(manifest)
            p.write_text("after")
            with self.assertRaises(ValueError):
                f.check_manifest(manifest)

    def test_partial_grid_cannot_be_summarized(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            f.atomic_json(p, {"runs": [{"output": str(Path(d)/f"r{i}.json")} for i in range(3)]})
            with self.assertRaises(ValueError):
                f.summarize(p)
            self.assertFalse(p.with_name("summary.json").exists())

    def test_weight_hash_handles_bfloat16_and_detects_change(self):
        import torch
        model = torch.nn.Linear(2, 2).to(torch.bfloat16)
        before = f.weight_digest(model)
        self.assertEqual(before, f.weight_digest(model))
        with torch.no_grad():
            model.weight.add_(1)
        self.assertNotEqual(before, f.weight_digest(model))

    def test_grid_is_bounded_not_extra_seeds(self):
        self.assertEqual(f.REPEATS, 3)
        self.assertEqual(f.CELLS, ((8, "A"), (8, "C"), (32, "A")))

    def test_cpu_mock_runs_reload_and_evaluation_order(self):
        import torch
        from contextlib import ExitStack
        from recoverable_forgetting.config import ExperimentConfig
        from recoverable_forgetting.data.tasks import NewTask

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            cfg = ExperimentConfig(seed=47, model_name="test", task="dbpedia")
            task = NewTask("test", [("q", " gold")], [], lambda p,c: 1, [("q", "gold")])
            utility = NewTask("utility", [], [], lambda p,c: 1, [("u", "gold")])
            reference = {"means": {"legacy": 1.0}, "items": [
                {"prompt": "q", "gold_variants": ["gold"], "legacy": 1.0}]}
            audit_cells = [{"key": ["baseline", 0, "none", 1.0],
                            "evaluation": {"canonical": {"A": reference, "B": reference}}}]
            for k, arm in f.CELLS:
                audit_cells.append({"key": ["historical", k, arm, 1.0],
                    "evaluation": {"canonical": {t: reference for t in ("AB" if arm == "C" else "A")}}})
            original = root / "original.json"
            f.atomic_json(original, {"restudy": [{"k": k, "acquired_direct": 1,
                "acquired_disjoint": 1, "novice_disjoint": 1} for k in (8,32)]})
            audit = root / "audit.json"
            f.atomic_json(audit, {"spec": {"source": str(original), "config": cfg.to_dict(),
                "new_task_examples": [["u", "gold"]]}, "cells": audit_cells})
            manifest = root / "manifest.json"
            f.atomic_json(manifest, {"audit": str(audit), "checkpoint": "fake",
                "runs": [{"output": str(root/f"repeat{i}.json")} for i in range(3)]})
            model = torch.nn.Linear(2,2)
            model.config = SimpleNamespace(_commit_hash="test")
            tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: "test"))
            def reload(*args):
                with torch.no_grad():
                    for p in model.parameters():
                        p.zero_()
                return True
            def train(*args):
                with torch.no_grad():
                    model.weight.add_(1)
                return {"steps": args[4]}
            mocks = {
                "recoverable_forgetting.replay_forensics.check_manifest": lambda m: None,
                "recoverable_forgetting.pipeline.build_models": lambda *a,**k: (None,None,model,tokenizer),
                "recoverable_forgetting.realknow_memory.build_realknow_split": lambda *a: {
                    k:[{"answers":["gold"]}] for k in ("acquired","novice","disjoint_known")},
                "recoverable_forgetting.data.realknow.build_qa_task": lambda *a: task,
                "recoverable_forgetting.data.tasks.load_task": lambda *a,**k: task,
                "recoverable_forgetting.data.review_tasks.heldout_interference": lambda *a: utility,
                "recoverable_forgetting.checkpoint.load_into": reload,
                "recoverable_forgetting.facts_memory._train": train,
                "recoverable_forgetting.facts_memory._eval_open": lambda *a: {"greedy":1.0,"per_item":[True]},
                "recoverable_forgetting.review_followup.evaluate": lambda *a: reference,
                "recoverable_forgetting.pipeline._eval_new_task": lambda *a: 1.0,
                "torch.cuda.get_device_name": lambda *a: "mock",
            }
            for target, fn in mocks.items():
                stack.enter_context(patch(target, side_effect=fn))
            for i in range(3):
                f.run(manifest, i)
            result = json.loads((root/"repeat0.json").read_text())
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["cells"]), 4)
            self.assertEqual(len({c["pre_train_hash"] for c in result["cells"]}), 1)
            self.assertNotEqual(result["cells"][1]["pre_train_hash"], result["cells"][1]["post_train_hash"])
            summary = f.summarize(manifest)
            self.assertTrue(all(c["evaluation_order_disagreements"] == [0,0,0] for c in summary["cells"]))
            # Completed invocation is a no-op, not a second technical repeat.
            f.run(manifest, 0)
            self.assertEqual(json.loads((root/"repeat0.json").read_text()), result)


if __name__ == "__main__":
    unittest.main()
