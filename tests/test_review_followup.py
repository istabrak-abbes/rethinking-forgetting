import unittest

from recoverable_forgetting.review_followup import FROZEN_VIEWS, frozen_task, strict_match
from recoverable_forgetting.data.realknow import answer_verifier
from recoverable_forgetting.data.synthfacts import build_entity_splits, build_semantic_fact_task


class ScoringAuditTests(unittest.TestCase):
    def test_full_audit_orchestration_and_resume_without_gpu(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from recoverable_forgetting.config import ExperimentConfig
        from recoverable_forgetting.data.tasks import NewTask
        from recoverable_forgetting.review_followup import run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = ExperimentConfig(task="dbpedia", output_dir=str(root),
                                   method_kwargs={"sh_entities_per_set": 1})
            source = root / "source.json"
            source.write_text(json.dumps({"config": cfg.to_dict(),
                "design": "randomized_ABC_three_view_semantic_holdout",
                "post_B": {"A": {"greedy": .1}, "B": {"greedy": .1}},
                "restudy": [{"k": 8, "acquired_direct": .1, "withheld_direct": .1,
                              "acquired_after_C": .1, "withheld_after_C": .1}]}))
            output = root / "output.json"
            training = NewTask("dbpedia", [("training", " gold")], [], lambda p,r: 1, [])
            utility = NewTask("utility", [], [], lambda p,r: 1, [("test", "gold")])
            fake_score = {"means": {"legacy": .1}, "items": []}
            with patch("recoverable_forgetting.pipeline.build_models", return_value=(None, None, None, None)), \
                 patch("recoverable_forgetting.pipeline._seed_everything"), \
                 patch("recoverable_forgetting.pipeline._eval_new_task", return_value=.7), \
                 patch("recoverable_forgetting.checkpoint.has_checkpoint", return_value=True), \
                 patch("recoverable_forgetting.checkpoint.load_into", return_value=True), \
                 patch("recoverable_forgetting.facts_memory._train") as train, \
                 patch("recoverable_forgetting.data.tasks.load_task", return_value=training), \
                 patch("recoverable_forgetting.data.review_tasks.heldout_interference", return_value=utility), \
                 patch("recoverable_forgetting.review_followup.evaluate", return_value=fake_score):
                run(source, output, [8])
                self.assertEqual(train.call_count, 8)
                artifact = json.loads(output.read_text())
                self.assertEqual(artifact["status"], "complete")
                self.assertEqual(len(artifact["cells"]), 9)
                self.assertEqual(artifact["spec"]["new_task_training_overlap"], 0)
                run(source, output, [8])
                self.assertEqual(train.call_count, 8, "resume must not redo completed cells")

    def test_utility_loader_excludes_training_prompts(self):
        from unittest.mock import patch
        from recoverable_forgetting.config import ExperimentConfig
        from recoverable_forgetting.data.tasks import NewTask
        from recoverable_forgetting.data.classification import _prompt
        from recoverable_forgetting.data.review_tasks import heldout_interference
        names = ["Company", "School"]
        old_prompt = _prompt("row0", names)
        original = NewTask("dbpedia", [(old_prompt, " Company")], [], lambda p, r: 1,
                           [(old_prompt, "Company")])
        with patch("recoverable_forgetting.data.classification._rows",
                   return_value=([(f"row{i}", i % 2) for i in range(200)], names)):
            task = heldout_interference(ExperimentConfig(task="dbpedia"), original)
        self.assertEqual(len(task.eval_examples), 128)
        self.assertNotIn(old_prompt, dict(task.eval_examples))
        self.assertEqual(task.reward(*task.eval_examples[0]), 1)

    def test_gsm8k_has_no_synthetic_fallback(self):
        from unittest.mock import patch
        from recoverable_forgetting.data.review_tasks import review_gsm8k
        with patch("recoverable_forgetting.data.review_tasks._try_hf", return_value=None):
            with self.assertRaises(RuntimeError):
                review_gsm8k(10, 59)

    def test_negation_and_extra_answers_are_not_exact(self):
        for text in ("not Paris", "Paris or London", "I do not know; Paris"):
            self.assertTrue(answer_verifier(["Paris"])(text))
            self.assertFalse(strict_match(text, ["Paris"]))

    def test_normalization_variants_and_full_completion(self):
        self.assertTrue(strict_match(" THE CAT. ", ["cat"]))
        self.assertTrue(strict_match("NYC", ["New York", "NYC"]))
        self.assertFalse(strict_match("", [""]))
        self.assertFalse(strict_match("Parisian", ["Paris"]))
        self.assertTrue(strict_match("Paris\nI am uncertain", ["Paris"]))
        self.assertFalse(strict_match("Paris\nI am uncertain", ["Paris"], first_line=False))

    def test_frozen_views_never_train_or_reuse_development_prompts(self):
        entities = build_entity_splits(42, n_per_split=3)["acquired"]
        old = build_semantic_fact_task("old", entities,
                                      ("acquisition", "acquisition_alt", "restoration"))
        seen = {p for p, _ in old.sft_examples + old.eval_examples}
        expected_golds = [g for _, g in old.eval_examples]
        for view in FROZEN_VIEWS:
            task = frozen_task(entities, view)
            self.assertEqual(task.sft_examples, [])
            self.assertEqual(task.rl_prompts, [])
            self.assertEqual([g for _, g in task.eval_examples], expected_golds)
            prompts = {p for p, _ in task.eval_examples}
            self.assertFalse(prompts & seen)
            seen.update(prompts)
            for prompt, gold in task.eval_examples:
                self.assertEqual(task.reward(prompt, gold), 1.0)

    def test_likelihood_is_full_vocab_question_conditioned_and_raw_is_retained(self):
        import math
        import torch
        from types import SimpleNamespace
        from recoverable_forgetting.config import ExperimentConfig
        from recoverable_forgetting.data.tasks import NewTask
        from recoverable_forgetting.review_followup import evaluate
        class Tokenizer:
            pad_token_id = 0
            def __call__(self, text, add_special_tokens=True):
                return SimpleNamespace(input_ids=[1, 2] if add_special_tokens else [3])
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
            def forward(self, input_ids, attention_mask):
                self.last_ids = input_ids.tolist()
                return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 5))
        model = Model()
        wrapped = SimpleNamespace(model=model, tokenizer=Tokenizer(),
                                  generate=lambda *a, **kw: ["not Paris"])
        task = NewTask("test", [], [], lambda p, r: float(answer_verifier(["Paris"])(r)),
                       [("Where?", "Paris")])
        result = evaluate(wrapped, task, ExperimentConfig())
        self.assertEqual(model.last_ids, [[1, 2, 3]])
        self.assertAlmostEqual(result["means"]["primary_gold_mean_token_logprob"], -math.log(5), places=6)
        self.assertEqual(result["means"]["legacy"], 1)
        self.assertEqual(result["means"]["strict_first_line"], 0)
        self.assertEqual(result["items"][0]["raw_completion"], "not Paris")


if __name__ == "__main__":
    unittest.main()
