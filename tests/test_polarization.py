import unittest
import pandas as pd
from src.analyze_polarization import gap_statistics


class PolarizationTests(unittest.TestCase):
    def test_unweighted_quantiles_and_household_weighting_differ(self):
        frame = pd.DataFrame({"rent_burden_pct": [10., 90.],
                              "computable_renter_households": [90., 10.],
                              "county_fips": ["42001", "42003"]})
        result = gap_statistics(frame)
        self.assertAlmostEqual(result["p90_minus_p10_pp"], 64.)
        self.assertAlmostEqual(result["equal_tract_mean_pct"], 50.)
        self.assertAlmostEqual(result["eligible_household_weighted_rate_pct"], 18.)

    def test_undefined_household_weights_rejected(self):
        frame = pd.DataFrame({"rent_burden_pct": [10.],
                              "computable_renter_households": [0.],
                              "county_fips": ["42001"]})
        with self.assertRaises(ValueError):
            gap_statistics(frame)
