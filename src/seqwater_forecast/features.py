"""Turn the cleaned daily series into a supervised-learning table.

Every feature for day ``t`` uses only information available on day ``t``.
The target is the change in storage (percentage points) from ``t`` to
``t + horizon`` days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "level",
    "change_7d",
    "change_30d",
    "change_90d",
    "rain_7d",
    "rain_30d",
    "rain_90d",
    "month_sin",
    "month_cos",
]

MAX_INTERPOLATION_DAYS = 3
MIN_RAIN_COVERAGE = 0.8


def fill_short_gaps(level: pd.Series, limit: int = MAX_INTERPOLATION_DAYS) -> pd.Series:
    """Linearly fill gaps of up to ``limit`` consecutive missing days only.

    Longer gaps stay missing so the model never trains on invented storage.
    """
    is_na = level.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(run_id).transform("sum")
    filled = level.interpolate(method="time", limit_area="inside")
    long_gap = is_na & (run_len > limit)
    filled[long_gap] = np.nan
    return filled


def rolling_rain(rain: pd.Series, days: int) -> pd.Series:
    """Rolling rainfall total, or NaN when too many days in the window are missing."""
    total = rain.rolling(days, min_periods=1).sum()
    observed = rain.notna().rolling(days, min_periods=1).sum()
    total[observed < MIN_RAIN_COVERAGE * days] = np.nan
    return total


def build_features(level: pd.Series, rain: pd.Series, horizon: int = 30) -> pd.DataFrame:
    """Build the feature/target table.

    Parameters
    ----------
    level: daily storage, % full.
    rain: daily rainfall, mm.
    horizon: forecast horizon in days.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")

    idx = pd.date_range(level.index.min(), level.index.max(), freq="D", name="date")
    level = fill_short_gaps(level.reindex(idx))
    rain = rain.reindex(idx)

    df = pd.DataFrame(index=idx)
    df["level"] = level
    for k in (7, 30, 90):
        df[f"change_{k}d"] = level - level.shift(k)
        df[f"rain_{k}d"] = rolling_rain(rain, k)

    angle = 2 * np.pi * (idx.dayofyear - 1) / 365.25
    df["month_sin"] = np.sin(angle)
    df["month_cos"] = np.cos(angle)

    df["target"] = level.shift(-horizon) - level
    df["target_date"] = idx + pd.Timedelta(days=horizon)
    df.attrs["horizon"] = horizon
    return df[FEATURE_COLUMNS + ["target", "target_date"]]
