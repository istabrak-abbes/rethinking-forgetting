import unittest
from pathlib import Path
from recoverable_forgetting.persistence_diagnostic import entities, make_manifest, SEEDS


class DesignTests(unittest.TestCase):
    def test_disjoint_entities_across_sets_and_seeds(self):
        names = [name for s in SEEDS for group in entities(s).values() for name, _ in group]
        self.assertEqual(len(names), 540)
        self.assertEqual(len(set(names)), 540)

    def test_restorers_disjoint_from_targets_and_each_other(self):
        for seed in SEEDS:
            d = entities(seed)
            groups = [d['A'], d['B'], d['C'][:15], d['C'][15:]]
            sets = [{name for name, _ in x} for x in groups]
            for i, a in enumerate(sets):
                for b in sets[i+1:]:
                    self.assertFalse(a & b)

    def test_frozen_grid(self):
        m = make_manifest(Path('/tmp/test-persistence-design-only'))
        self.assertEqual(len(m['runs']), 12)
        self.assertFalse(set(m['fit_seeds']) & set(m['test_seeds']))
        self.assertEqual(m['depths'], [0, 400, 800])
        self.assertFalse(m['human_validated'])
        self.assertEqual(len({r['result'] for r in m['runs']}), 12)

    def test_invalid_seed(self):
        with self.assertRaises(ValueError):
            entities(42)

    def test_predictor_intercept_and_constant_features(self):
        import numpy as np
        from recoverable_forgetting.analysis.persistence_diagnostic import fit_predict
        y = [0,0,1,1]
        np.testing.assert_allclose(fit_predict([[],[],[],[]], y, [[],[]]), [.5,.5])
        np.testing.assert_allclose(fit_predict([[1]]*4, y, [[1],[1]]), [.5,.5])

    def test_predictor_separates_but_regularizes(self):
        from recoverable_forgetting.analysis.persistence_diagnostic import fit_predict
        prediction = fit_predict([[0],[0],[1],[1]], [0,0,1,1], [[0],[1]])
        self.assertLess(prediction[0], .5)
        self.assertGreater(prediction[1], .5)
        self.assertGreater(prediction[0], 0)
        self.assertLess(prediction[1], 1)

    def test_incomplete_grid_cannot_publish(self):
        import tempfile
        from recoverable_forgetting.persistence_diagnostic import atomic_json
        from recoverable_forgetting.analysis.persistence_diagnostic import analyze
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest.json'
            atomic_json(manifest, make_manifest(directory))
            with self.assertRaisesRegex(ValueError, 'Incomplete grid'):
                analyze(manifest)

    def test_monitor_uses_array_labels_and_reports_missing_runs(self):
        import tempfile
        from unittest.mock import patch
        from types import SimpleNamespace
        from recoverable_forgetting.persistence_diagnostic import atomic_json
        from scripts.monitor_persistence_diagnostic import snapshot
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest.json'
            atomic_json(manifest, make_manifest(directory))
            reply = SimpleNamespace(returncode=0,stdout='123_0|RUNNING|0:0\n',stderr='')
            with patch('scripts.monitor_persistence_diagnostic.subprocess.run',return_value=reply) as call:
                state = snapshot(manifest, '123')
            self.assertIn('--format=JobID,State,ExitCode',call.call_args.args[0])
            self.assertEqual(len(state['runs']),12)
            self.assertTrue(all(r['status']=='not_started' for r in state['runs']))
            self.assertIsNone(state['accounting_error'])

    def test_monitor_detects_failed_subset_retry(self):
        from scripts.monitor_persistence_diagnostic import tracked_tasks_finished
        rows = ['456_5|COMPLETED|0:0', '456_6|FAILED|126:0']
        self.assertTrue(tracked_tasks_finished(rows, '456', [5,6]))
        self.assertFalse(tracked_tasks_finished(rows, '456', [5,6,7]))
        self.assertFalse(tracked_tasks_finished(['456_[5-6%2]|PENDING|0:0'], '456', [5,6]))
        self.assertFalse(tracked_tasks_finished(['456_5|RUNNING|0:0'], '456', [5]))
        self.assertFalse(tracked_tasks_finished(rows, '123', [5,6]))


if __name__ == '__main__':
    unittest.main()
