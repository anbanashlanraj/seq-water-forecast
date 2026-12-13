"""Rolling-origin (walk-forward) backtest.

For each test year the models are trained only on rows whose *target date* falls
before 1 January of that year, then asked to forecast every day of the year.
This mirrors how the forecast would actually have been used, and it prevents
the classic time-series leak where a training target overlaps the test period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import BEST_MODEL, cap_at_full, make_interval_models, make_models

INTERVAL = (0.1, 0.9)  # an 80% prediction interval


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # one row per (date, model)
    metrics: pd.DataFrame  # one row per model
    yearly: pd.DataFrame  # MAE per model per test year
    intervals: pd.DataFrame  # 80% interval for the best model, per test day
    interval_coverage: float  # share of actual outcomes inside the 80% interval


def split_for_year(table: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows end before the test year; test rows are inside it."""
    usable = table.dropna(subset=["target", "level"])
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year, month=12, day=31)
    train = usable[usable["target_date"] < start]
    test = usable[(usable.index >= start) & (usable.index <= end)]
    return train, test


def run_backtest(table: pd.DataFrame, first_test_year: int, last_test_year: int) -> BacktestResult:
    rows, interval_rows = [], []

    for year in range(first_test_year, last_test_year + 1):
        train, test = split_for_year(table, year)
        if train.empty or test.empty:
            continue
        level = test["level"].to_numpy()

        for name, spec in make_models().items():
            spec.estimator.fit(train[spec.features], train["target"])
            pred = cap_at_full(spec.estimator.predict(test[spec.features]), level)
            rows.append(
                pd.DataFrame(
                    {
                        "date": test.index,
                        "model": name,
                        "year": year,
                        "level": level,
                        "actual_change": test["target"].to_numpy(),
                        "predicted_change": pred,
                    }
                )
            )

        low_spec, high_spec = make_interval_models(*INTERVAL)
        bounds = []
        for spec in (low_spec, high_spec):
            spec.estimator.fit(train[spec.features], train["target"])
            bounds.append(cap_at_full(spec.estimator.predict(test[spec.features]), level))
        interval_rows.append(
            pd.DataFrame(
                {
                    "date": test.index,
                    "low_change": np.minimum(bounds[0], bounds[1]),
                    "high_change": np.maximum(bounds[0], bounds[1]),
                    "actual_change": test["target"].to_numpy(),
                }
            )
        )

    predictions = pd.concat(rows, ignore_index=True)
    predictions["abs_error"] = (predictions["actual_change"] - predictions["predicted_change"]).abs()

    metrics = (
        predictions.groupby("model")
        .agg(
            mae=("abs_error", "mean"),
            rmse=("abs_error", lambda e: float(np.sqrt(np.mean(np.square(e))))),
            n=("abs_error", "size"),
        )
        .sort_values("mae")
    )
    baseline_mae = metrics.loc["No change (baseline)", "mae"]
    metrics["skill_vs_no_change"] = 1 - metrics["mae"] / baseline_mae

    yearly = predictions.pivot_table(index="year", columns="model", values="abs_error", aggfunc="mean")

    intervals = pd.concat(interval_rows, ignore_index=True)
    hit = (intervals["actual_change"] >= intervals["low_change"]) & (
        intervals["actual_change"] <= intervals["high_change"]
    )
    return BacktestResult(predictions, metrics, yearly, intervals, float(hit.mean()))


def forecast_latest(table: pd.DataFrame, model_name: str = BEST_MODEL) -> dict:
    """Fit on all labelled history and forecast from the most recent day."""
    usable = table.dropna(subset=["target", "level"])
    latest = table.dropna(subset=["level"]).iloc[[-1]]
    level_now = float(latest["level"].iloc[0])

    spec = make_models()[model_name]
    spec.estimator.fit(usable[spec.features], usable["target"])
    centre = float(cap_at_full(spec.estimator.predict(latest[spec.features]), np.array([level_now]))[0])

    bounds = []
    for edge in make_interval_models(*INTERVAL):
        edge.estimator.fit(usable[edge.features], usable["target"])
        bounds.append(float(cap_at_full(edge.estimator.predict(latest[edge.features]), np.array([level_now]))[0]))

    return {
        "as_of": latest.index[0].date().isoformat(),
        "target_date": latest["target_date"].iloc[0].date().isoformat(),
        "level_now": level_now,
        "predicted_level": level_now + centre,
        "interval_low": level_now + min(bounds + [centre]),
        "interval_high": level_now + max(bounds + [centre]),
        "model": model_name,
    }
