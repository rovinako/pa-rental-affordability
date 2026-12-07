import unittest
import numpy as np
import pandas as pd
from src.train_model import candidates, split_counties


class TrainingTests(unittest.TestCase):
    def test_split_reproducible_and_county_disjoint(self):
        data = pd.DataFrame({"county_fips": [f"42{i:03}" for i in range(20) for _ in range(3)]})
        train, test = split_counties(data)
        self.assertEqual((train, test), split_counties(data))
        self.assertFalse(set(train) & set(test))
        self.assertEqual(len(test), 4)

    def test_imputation_uses_training_only(self):
        pipeline, _ = candidates()["linear_regression"]
        x = pd.DataFrame({"feature": [1., 3., np.nan]})
        pipeline.fit(x, [10., 20., 15.])
        pipeline.predict(pd.DataFrame({"feature": [1000., np.nan]}))
        self.assertEqual(pipeline.named_steps["imputer"].statistics_[0], 2.)
