"""Synthetic unit tests only; never used for reported performance."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soh.calibration import (calibration_prediction, empirical_quantile,
                             interval_metrics, predict_outer, select_model)
from soh.features import FEATURES
from soh.pipeline import run


def fixture():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, len(FEATURES)))
    d = pd.DataFrame(x, columns=FEATURES)
    d['cell'] = np.repeat(['A', 'B', 'C', 'D'], 6)
    d['capacity_Ah'] = 1.5 + 0.1 * x[:, 0] + rng.normal(0, .01, 24)
    return d


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.d = fixture()
        self.models = {'Linear': LinearRegression(), 'Mean': DummyRegressor()}

    def test_outer_labels_and_features_cannot_change_fit(self):
        original, pred, audit = predict_outer(self.d, 'D', self.models)
        altered = self.d.copy()
        altered.loc[altered.cell == 'D', 'capacity_Ah'] = 1000
        changed, p2, audit2 = predict_outer(altered, 'D', self.models)
        self.assertEqual(original['model_name'], changed['model_name'])
        self.assertEqual(original['calibration']['calibration_cells'], changed['calibration']['calibration_cells'])
        np.testing.assert_allclose(list(original['calibration']['cell_quantiles_Ah'].values()),
                                   list(changed['calibration']['cell_quantiles_Ah'].values()), rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(original['band_Ah'], changed['band_Ah'], places=12)
        pd.testing.assert_frame_equal(pd.DataFrame(audit), pd.DataFrame(audit2), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pred, p2)
        altered.loc[altered.cell == 'D', FEATURES] += 10
        changed, _, _ = predict_outer(altered, 'D', self.models)
        self.assertEqual(original['calibration']['calibration_cells'], changed['calibration']['calibration_cells'])
        np.testing.assert_allclose(list(original['calibration']['cell_quantiles_Ah'].values()),
                                   list(changed['calibration']['cell_quantiles_Ah'].values()), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(original['model'].predict(self.d[FEATURES]),
                                      changed['model'].predict(self.d[FEATURES]))
        for row in audit:
            self.assertNotIn('D', row['fit_cells'])
            self.assertNotIn(row['calibration_cell'], row['selection_cells'])
        self.assertEqual(original['band_Ah'], max(r['quantile_Ah'] for r in audit))

    def test_calibration_labels_cannot_change_its_predictor(self):
        train = self.d[self.d.cell != 'D'].copy()
        name, p = calibration_prediction(train, 'C', self.models)
        train.loc[train.cell == 'C', 'capacity_Ah'] = 1000
        name2, p2 = calibration_prediction(train, 'C', self.models)
        self.assertEqual(name, name2)
        np.testing.assert_allclose(p, p2)

    def test_equal_cell_scoring_and_ties(self):
        d = self.d.iloc[:4].copy()
        d['cell'] = ['A', 'A', 'A', 'B']
        d['capacity_Ah'] = 0.
        predictions = [pd.Series([0., 0., 0., 10.], index=d.index),
                       pd.Series([4., 4., 4., 4.], index=d.index)]
        with patch('soh.calibration.loco_predict', side_effect=predictions):
            name, scores = select_model(d, self.models)
        self.assertEqual(name, 'Mean')  # pooled scoring would incorrectly pick Linear
        self.assertEqual(scores, {'Linear': 5., 'Mean': 4.})
        with patch('soh.calibration.loco_predict', return_value=d.capacity_Ah):
            name, _ = select_model(d, self.models)
        self.assertEqual(name, 'Linear')

    def test_higher_quantile_and_metrics(self):
        self.assertEqual(empirical_quantile(np.arange(11)), 9.)
        self.assertEqual(empirical_quantile([0, 1, 2, 3]), 3.)
        with self.assertRaises(ValueError):
            empirical_quantile([])
        m = interval_metrics([1., 1.2], [1.1, 1.2], .2, 2.)
        self.assertAlmostEqual(m['MAE_soh_pts'], 2.5)
        self.assertEqual(m['band_soh_pts'], 10.)
        self.assertEqual(m['average_full_width_soh_pts'], 20.)
        self.assertEqual(m['coverage_pct'], 100.)
        self.assertTrue(m['R3_pass'])
        self.assertFalse(interval_metrics([1.]*10, [1.]*8+[2.]*2, .1, 2.)['R3_pass'])

    def test_pipeline_band_conversion_and_bundle_compatibility(self):
        features = {f: 1. for f in FEATURES}
        model = DummyRegressor(strategy='constant', constant=1.8).fit(self.d[FEATURES], self.d.capacity_Ah)
        bundle = {'model': model, 'band_Ah': .1, 'feat_min': features,
                  'feat_max': features, 'y_min': 1., 'y_max': 2.}
        with patch('soh.pipeline.run_checks', return_value=([], pd.DataFrame())), \
             patch('soh.pipeline.extract', return_value=features):
            result = run(pd.DataFrame(), 'nasa_18650_24C', bundle)
        self.assertEqual(result.status, 'Estimated')
        self.assertEqual(result.capacity_Ah, 1.8)
        self.assertEqual(result.soh_pct, 90.)
        self.assertEqual(result.band_pct, 5.)


class UncertaintyRuleTests(unittest.TestCase):
    def _bundle(self, subs):
        features = {f: 1. for f in FEATURES}
        fit = lambda c: DummyRegressor(strategy='constant', constant=c).fit(fixture()[FEATURES], fixture().capacity_Ah)
        return features, {'model': fit(1.8), 'band_Ah': .1, 'feat_min': features, 'feat_max': features,
                          'y_min': 1., 'y_max': 2., 'submodels': {i: fit(c) for i, c in enumerate(subs)}}

    def test_agreeing_submodels_keep_estimate(self):
        from soh.pipeline import decide
        f, b = self._bundle([1.78, 1.80, 1.85])          # spread 0.07 <= band 0.1
        self.assertEqual(decide(f, 1.8, b)[0], 'Estimated')

    def test_disagreeing_submodels_flag_out_of_range(self):
        from soh.pipeline import decide
        f, b = self._bundle([1.70, 1.80, 1.95])          # spread 0.25 > band 0.1
        status, reason = decide(f, 1.8, b)
        self.assertEqual(status, 'Out of range')
        self.assertIn('uncertain', reason)
        self.assertEqual(decide(f, 1.8, b, use_uncertainty=False)[0], 'Estimated')

    def test_fit_calibrated_returns_loco_submodels(self):
        from soh.calibration import fit_calibrated
        fitted, _ = fit_calibrated(fixture()[lambda x: x.cell != 'D'])
        self.assertEqual(sorted(fitted['submodels']), ['A', 'B', 'C'])


class PolicyTests(unittest.TestCase):
    def test_default_deploys_linear_regression_only(self):
        from soh.calibration import deployed_models, fit_calibrated
        self.assertEqual(list(deployed_models()), ['Linear regression'])
        fitted, audit = fit_calibrated(fixture()[lambda x: x.cell != 'D'])
        self.assertEqual(fitted['model_name'], 'Linear regression')
        self.assertTrue(all(r['selected_model'] == 'Linear regression' for r in audit))
        self.assertEqual(fitted['calibration']['model_policy'], 'fixed_linear_regression')


if __name__ == '__main__':
    unittest.main(verbosity=2)
