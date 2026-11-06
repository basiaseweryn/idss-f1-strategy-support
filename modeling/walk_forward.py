"""Expanding-window walk-forward validation of a random forest on places gained."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from modeling.features import FEATURES, TARGET, build_features


def walk_forward(data=None, min_train_seasons=3, **forest_params):
    """Train on all earlier seasons, test on the next one; never look ahead."""
    data = build_features() if data is None else data
    seasons = sorted(data["season"].unique())
    params = {"n_estimators": 300, "min_samples_leaf": 5, "random_state": 0, "n_jobs": -1}
    params.update(forest_params)

    folds, predictions = [], []
    for season in seasons[min_train_seasons:]:
        train, test = data[data["season"] < season], data[data["season"] == season]
        model = RandomForestRegressor(**params).fit(train[FEATURES], train[TARGET])
        pred = model.predict(test[FEATURES])
        mean_baseline = np.full(len(test), train[TARGET].mean())
        folds.append(
            {
                "test_season": season,
                "train_rows": len(train),
                "test_rows": len(test),
                "mae": mean_absolute_error(test[TARGET], pred),
                "rmse": mean_squared_error(test[TARGET], pred) ** 0.5,
                "mae_mean_baseline": mean_absolute_error(test[TARGET], mean_baseline),
            }
        )
        predictions.append(test.assign(predicted=pred))
    return pd.DataFrame(folds), pd.concat(predictions, ignore_index=True)


if __name__ == "__main__":
    results, _ = walk_forward()
    print(results.round(3).to_string(index=False))
    print(f"\nMean MAE: {results['mae'].mean():.3f} (baseline {results['mae_mean_baseline'].mean():.3f})")
