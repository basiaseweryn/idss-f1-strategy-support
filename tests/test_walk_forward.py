import unittest

import pandas as pd

from modeling.features import FEATURES, TARGET
from modeling.walk_forward import walk_forward


class WalkForwardTests(unittest.TestCase):
    def test_each_fold_trains_only_on_earlier_seasons(self):
        rows = [
            {"season": season, "round_number": 1, "driver_id": f"d{i}", TARGET: i % 3, **{f: i for f in FEATURES}}
            for season in range(2011, 2016)
            for i in range(10)
        ]
        results, predictions = walk_forward(pd.DataFrame(rows), min_train_seasons=2, n_estimators=5)

        self.assertEqual(list(results["test_season"]), [2013, 2014, 2015])
        self.assertEqual(list(results["train_rows"]), [20, 30, 40])
        self.assertEqual(sorted(predictions["season"].unique()), [2013, 2014, 2015])


if __name__ == "__main__":
    unittest.main()
