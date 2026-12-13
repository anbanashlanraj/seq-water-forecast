"""Forecasting models, from naive baselines to gradient boosting.

All models share the scikit-learn ``fit(X, y)`` / ``predict(X)`` interface so the
backtest can treat them identically. Baselines matter: a model is only useful
if it beats "no change" and "what usually happens this time of year".

Design choices, each tested in the backtest:

* Models are fitted to the *median* (absolute-error loss), not the mean. Thirty-day
  storage changes are heavy-tailed: most months move a point or two, while a
  flood can add 20+ points. Squared-error models chase those floods and do worse
  on ordinary months.
* The linear model uses a small set of robust features (current level, recent
  drawdown, season). Past rainfall adds little once recent storage change is
  known, because the next 30 days depend mostly on rain that has not fallen yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS

CORE_FEATURES = ["level", "change_30d", "change_90d", "month_sin", "month_cos"]
BEST_MODEL = "Median linear regression"


class PersistenceModel(BaseEstimator, RegressorMixin):
    """Predicts no change: storage in 30 days equals storage today."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class SeasonalMedianModel(BaseEstimator, RegressorMixin):
    """Predicts the median historical change for the same calendar month."""

    def fit(self, X, y):
        months = _months(X)
        self.monthly_median_ = pd.Series(np.asarray(y)).groupby(months).median()
        self.overall_median_ = float(np.median(y))
        return self

    def predict(self, X):
        months = _months(X)
        return np.array(
            [self.monthly_median_.get(m, self.overall_median_) for m in months], dtype=float
        )


def _months(X) -> np.ndarray:
    if not isinstance(X, pd.DataFrame) or not isinstance(X.index, pd.DatetimeIndex):
        raise TypeError("SeasonalMedianModel needs a DataFrame with a DatetimeIndex")
    return X.index.month.to_numpy()


@dataclass
class ModelSpec:
    """An estimator plus the feature columns it uses."""

    estimator: BaseEstimator
    features: list[str]


def _linear_quantile(quantile: float) -> BaseEstimator:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs"),
    )


def make_models(random_state: int = 0) -> dict[str, ModelSpec]:
    """The models compared in the backtest, keyed by display name."""
    return {
        "No change (baseline)": ModelSpec(PersistenceModel(), CORE_FEATURES),
        "Seasonal median (baseline)": ModelSpec(SeasonalMedianModel(), CORE_FEATURES),
        BEST_MODEL: ModelSpec(_linear_quantile(0.5), CORE_FEATURES),
        "Gradient boosting": ModelSpec(
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=200,
                learning_rate=0.03,
                max_leaf_nodes=7,
                min_samples_leaf=200,
                random_state=random_state,
            ),
            FEATURE_COLUMNS,
        ),
    }


def make_interval_models(low: float, high: float) -> tuple[ModelSpec, ModelSpec]:
    """Linear quantile models for the lower and upper edge of the forecast interval."""
    return (
        ModelSpec(_linear_quantile(low), CORE_FEATURES),
        ModelSpec(_linear_quantile(high), CORE_FEATURES),
    )


def cap_at_full(predicted_change: np.ndarray, level: np.ndarray, full: float = 100.0) -> np.ndarray:
    """The grid cannot hold more than 100%: cap forecasts at full supply."""
    return np.minimum(predicted_change, full - level)
