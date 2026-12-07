"""Small synthetic cases test formulas; they are not project observations."""
import unittest
import pandas as pd
from src.collect_data import VARIABLES
from src.prepare_data import FEATURES, TARGET, prepare


def sample():
    row = dict.fromkeys(VARIABLES, "10")
    row.update(NAME="Synthetic tract", state="42", county="001", tract="000100",
               B25070_001E="120", B25070_011E="20",
               B23025_003E="100", B23025_005E="5",
               B15003_001E="200")
    return pd.DataFrame([row])


class PreparationTests(unittest.TestCase):
    def test_formulas_and_identifiers(self):
        clean, _, report = prepare(sample())
        self.assertEqual(clean.iloc[0].GEOID, "42001000100")
        self.assertEqual(clean.iloc[0][TARGET], 40)
        self.assertEqual(clean.iloc[0].unemployment_pct, 5)
        self.assertEqual(clean.iloc[0].bachelors_or_higher_pct, 20)
        self.assertEqual(report["retained_rows"], 1)
        self.assertNotIn(TARGET, FEATURES)

    def test_missing_burden_component_does_not_become_zero(self):
        data = sample()
        data.loc[0, "B25070_007E"] = "-666666666"
        clean, _, report = prepare(data)
        self.assertTrue(clean.empty)
        self.assertEqual(report["excluded_invalid_target"], 1)

    def test_zero_denominator(self):
        data = sample()
        data.loc[0, "B25070_011E"] = "120"
        self.assertTrue(prepare(data)[0].empty)

    def test_missing_feature_keeps_valid_target(self):
        data = sample()
        data.loc[0, "B19013_001E"] = "-666666666"
        clean, _, report = prepare(data)
        self.assertEqual(len(clean), 1)
        self.assertTrue(pd.isna(clean.iloc[0].median_household_income))
        self.assertEqual(report["missing_features_retained"]["median_household_income"], 1)

    def test_impossible_percentage_and_duplicate_geography(self):
        data = sample()
        data.loc[0, "B23025_005E"] = "101"
        self.assertTrue(pd.isna(prepare(data)[0].iloc[0].unemployment_pct))
        with self.assertRaises(RuntimeError):
            prepare(pd.concat([data, data], ignore_index=True))


if __name__ == "__main__":
    unittest.main()
