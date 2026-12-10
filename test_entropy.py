import unittest
import numpy as np
import pandas as pd
from regime_framework.entropy import compute_entropy, classify_regime, _quadrant_name
from regime_framework.entropy_reporting import print_danger_zone_periods

class EntropyTests(unittest.TestCase):
    def test_constant_changes(self):
        h, bins = compute_entropy(pd.Series(np.arange(30.0)))
        self.assertEqual(len(h), 9)
        self.assertTrue((h == 0).all())
        self.assertTrue((bins == 1).all())

    def test_uniform_bins(self):
        v = pd.Series(np.r_[30, 30 + np.cumsum([-5,-3,-1,1,3,5])])
        h, bins = compute_entropy(v, 6)
        self.assertAlmostEqual(h.iloc[0], 100)
        self.assertEqual(bins.iloc[0], 6)

    def test_boundary(self):
        self.assertTrue(classify_regime(65,22).startswith("DANGER"))
        self.assertTrue(_quadrant_name(22,65).startswith("DANGER"))

    def test_periods(self):
        dates = pd.date_range("2025-01-01", periods=4)
        df = pd.DataFrame({"Danger_Zone":[True,False,True,True]}, index=dates)
        self.assertEqual(print_danger_zone_periods(df), [(dates[0],dates[0]),(dates[2],dates[3])])
