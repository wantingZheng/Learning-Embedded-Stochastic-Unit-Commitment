"""Fast archive and inference checks. These do not optimize any UC model."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_results import verify
from frequency_scuc.power_response_nn import load_power_response_bundle, evaluate_response_nn


class ArtifactTests(unittest.TestCase):
    def test_archived_statistics(self):
        self.assertEqual(len(verify()), 7)

    def test_input_dimensions(self):
        frame = pd.read_excel(ROOT / 'data/inputs/dispatch_input_24h_selected7.xlsx')
        self.assertEqual(len(frame), 144)
        self.assertEqual(frame.groupby('scenario_id').size().tolist(), [24] * 6)
        for name in ('dispatch_input_24h_selected7.xlsx', 'branch_data.xlsx'):
            with pd.ExcelFile(ROOT / 'data/inputs' / name) as workbook:
                self.assertEqual(len(workbook.sheet_names), 1)

    def test_reserve_bundle_without_torch(self):
        param, bounds = load_power_response_bundle(ROOT / 'data/bundles/reserve_mimo.json')
        features = dict(zip(param['feature_cols'], np.asarray(param['x_mean'], float)))
        result = evaluate_response_nn(features, param)
        self.assertEqual(result.shape, (8,))
        self.assertTrue(np.isfinite(result).all())

    def test_file_manifest(self):
        manifest_path = ROOT / 'provenance/file_manifest.json'
        self.assertTrue(manifest_path.is_file(), 'Finalize the release file manifest before running tests.')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for entry in manifest['files']:
            path = ROOT / entry['path']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry['sha256'], entry['path'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
