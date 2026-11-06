"""Team-ready charts for the places-gained model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from modeling.features import FEATURES, TARGET

FIGURES = Path(__file__).resolve().parents[1] / "figures"
COLOR, ACCENT = "#1f77b4", "#d62728"


def plot_walk_forward_error(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(results["test_season"], results["mae"], "o-", color=COLOR, label="Random forest")
    ax.plot(results["test_season"], results["mae_mean_baseline"], "s--", color=ACCENT, label="Train-mean baseline")
    ax.set(xlabel="Test season", ylabel="Mean absolute error (places)",
           title="Walk-forward error: trained only on earlier seasons")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_predicted_vs_actual(predictions):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(predictions[TARGET], predictions["predicted"], s=8, alpha=0.3, color=COLOR)
    limit = [predictions[TARGET].min(), predictions[TARGET].max()]
    ax.plot(limit, limit, "--", color=ACCENT, label="Perfect prediction")
    ax.set(xlabel="Actual places gained", ylabel="Predicted places gained",
           title="Predicted vs actual (out-of-sample)")
    ax.legend()
    return fig


def plot_feature_importance(data, **forest_params):
    params = {"n_estimators": 300, "min_samples_leaf": 5, "random_state": 0, "n_jobs": -1, **forest_params}
    model = RandomForestRegressor(**params).fit(data[FEATURES], data[TARGET])
    order = np.argsort(model.feature_importances_)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(FEATURES)[order], model.feature_importances_[order], color=COLOR)
    ax.set(xlabel="Importance", title="What drives places gained?")
    return fig


def plot_gain_by_stops(data):
    stops = data[data["n_stops"] <= 4]
    groups = [stops.loc[stops["n_stops"] == n, TARGET] for n in sorted(stops["n_stops"].unique())]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(groups, tick_labels=[int(n) for n in sorted(stops["n_stops"].unique())])
    ax.axhline(0, color="grey", lw=1)
    ax.set(xlabel="Number of pit stops", ylabel="Places gained",
           title="Places gained by number of stops (4 or fewer)")
    return fig


def plot_gain_by_stop_timing(data):
    stopped = data[data["first_stop_frac"] >= 0]
    bins = np.linspace(0, 1, 11)
    stopped = stopped.assign(bin=np.digitize(stopped["first_stop_frac"], bins[1:-1]))
    means = stopped.groupby("bin")[TARGET].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar((bins[means.index] + bins[means.index + 1]) / 2, means.values, width=0.09, color=COLOR)
    ax.axhline(0, color="grey", lw=1)
    ax.set(xlabel="First stop (fraction of race distance)", ylabel="Mean places gained",
           title="When the first stop happens")
    return fig


def plot_weather_effect(data):
    wet = data["precipitation_sum"] > 0
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, column, label in zip(axes, ("n_stops", TARGET), ("Mean pit stops", "Mean places gained")):
        values = [data.loc[~wet, column].mean(), data.loc[wet, column].mean()]
        ax.bar(["Dry", "Wet"], values, color=[COLOR, ACCENT])
        ax.set(ylabel=label)
    fig.suptitle(f"Dry vs wet races (wet = rain in race window; {int(wet.sum())} wet driver-results)")
    return fig


def save_all(data, results, predictions, folder=FIGURES):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    figures = {
        "walk_forward_error": plot_walk_forward_error(results),
        "predicted_vs_actual": plot_predicted_vs_actual(predictions),
        "feature_importance": plot_feature_importance(data),
        "gain_by_stops": plot_gain_by_stops(data),
        "gain_by_stop_timing": plot_gain_by_stop_timing(data),
        "weather_effect": plot_weather_effect(data),
    }
    for name, fig in figures.items():
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=150)
    return figures
