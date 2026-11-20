import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from comparison.protocol import regression_metrics, require_disjoint_pairs, seed_everything
from comparison.prepare_splits import prepare

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_metrics_against_pairwise_reference(self):
        rng = np.random.default_rng(11)
        for tied in [True, False]:
            y, p = rng.normal(size=(2, 40))
            if tied:
                y, p = np.round(y), np.round(p)
            scores = [float(p[i] > p[j]) + .5 * float(p[i] == p[j])
                      for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
            m = regression_metrics(y, p)
            self.assertAlmostEqual(m['ci'], np.mean(scores))
            self.assertAlmostEqual(m['mse'], np.mean((y - p) ** 2))
            r2 = np.corrcoef(y, p)[0, 1] ** 2
            k = np.dot(y, p) / np.dot(p, p)
            r02 = 1 - np.sum((y - k * p) ** 2) / np.sum((y - y.mean()) ** 2)
            self.assertAlmostEqual(m['rm2'], r2 * (1 - np.sqrt(abs(r2*r2 - r02*r02))))
        self.assertIsNone(regression_metrics([1, 1], [2, 3])['ci'])
        self.assertIsNone(regression_metrics([1, 2], [3, 3])['rm2'])

    def test_baseline_uses_shared_metrics(self):
        spec = importlib.util.spec_from_file_location('baseline_utils', ROOT / 'DMFF-DTA-main1/utils.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        y, p = np.array([1., 2., 2., 4.]), np.array([2., 3., 3., 1.])
        m = regression_metrics(y, p)
        self.assertEqual(module.get_ci(y, p), m['ci'])
        self.assertEqual(module.get_rm2(y, p), m['rm2'])
        self.assertEqual(module.get_mse(y, p), m['mse'])

    def test_grouped_splits_load_in_both_models(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            csv = folder / 'pairs.csv'
            # Unequal group sizes exercise variable row counts across folds.
            frame = pd.DataFrame([{'compound_iso_smiles': str(i), 'target_key': str(i % 3)}
                                  for i in range(20) for _ in range(1 + i % 4)])
            frame.to_csv(csv, index=False)
            reports = prepare(csv, folder / 'splits')
            self.assertTrue(all(not any(r['pair_overlap'].values()) for r in reports))
            tests = []
            for fold in range(5):
                p = folder / 'splits' / f'pairs_pair_fold{fold}.json'
                payload = json.loads(p.read_text())
                tests.extend(payload['test'])
                for source in ['DMFF-DTA-main1/frozen_split.py', 'DynaMol-DTA/dynamol/frozen_split.py']:
                    spec = importlib.util.spec_from_file_location('split_under_test', ROOT / source)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    mod._check(payload, str(p), len(frame), fold, 5, str(csv))
            self.assertEqual(sorted(tests), list(range(len(frame))))
            with self.assertRaisesRegex(ValueError, 'pairs cross'):
                require_disjoint_pairs(frame, {'train': [0], 'val': [1], 'test': [2]})
            with self.assertRaisesRegex(ValueError, 'new empty'):
                prepare(csv, folder / 'splits')


if __name__ == '__main__':
    unittest.main()
