"""Unit tests for the parts of the pipeline most likely to go silently wrong:
date parsing, data cleaning, look-ahead leakage and the physical cap."""

import numpy as np
import pandas as pd
import pytest

from seqwater_forecast.backtest import split_for_year
from seqwater_forecast.data import clean_grid_storage, load_bom_rainfall, load_storage
from seqwater_forecast.features import build_features, fill_short_gaps, rolling_rain
from seqwater_forecast.models import PersistenceModel, SeasonalMedianModel, cap_at_full


def write_storage_csv(path, rows):
    lines = ["Name,Date,Last Observation (%),Last Observation (ML)"]
    lines += [f'"Test Dam","{d}","{p}","{m}"' for d, p, m in rows]
    path.write_text("\n".join(lines))


def test_load_storage_parses_day_first_dates_and_keeps_gaps(tmp_path):
    csv = tmp_path / "dam.csv"
    write_storage_csv(csv, [("01-02-2020", 50, 500), ("03-02-2020", 52, 520)])
    df = load_storage(csv)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2020-02-01", "2020-02-02", "2020-02-03"]
    assert np.isnan(df.loc["2020-02-02", "pct"])  # the gap stays explicit
    assert df.attrs["name"] == "Test Dam"


def test_clean_grid_rejects_records_whose_volume_contradicts_percent():
    idx = pd.date_range("2010-01-01", periods=5, freq="D")
    pct = pd.Series([50.0, 50.0, 69.0, 50.0, 50.0], index=idx)
    ml = pct / 100 * 2_000_000
    ml.iloc[2] = 1_000_000  # 69% full but only half the volume: impossible
    cleaned, rejected = clean_grid_storage(pd.DataFrame({"pct": pct, "ml": ml}), start="2010-01-01")
    assert np.isnan(cleaned.iloc[2])
    assert cleaned.drop(idx[2]).notna().all()
    assert list(rejected.index) == [idx[2]]


def test_bom_multi_day_totals_are_spread_over_their_period(tmp_path):
    csv = tmp_path / "rain.csv"
    csv.write_text(
        "Product code,Bureau of Meteorology station number,Year,Month,Day,"
        "Rainfall amount (millimetres),Period over which rainfall was measured (days),Quality\n"
        "IDCJAC0009,040075,2020,01,01,,,\n"
        "IDCJAC0009,040075,2020,01,02,,,\n"
        "IDCJAC0009,040075,2020,01,03,30.0,3,Y\n"
        "IDCJAC0009,040075,2020,01,04,2.0,1,Y\n"
    )
    df = load_bom_rainfall(csv)
    assert df["rain_mm"].tolist() == [10.0, 10.0, 10.0, 2.0]
    assert df["accumulated"].tolist() == [True, True, True, False]


def test_fill_short_gaps_does_not_invent_long_stretches():
    idx = pd.date_range("2020-01-01", periods=12, freq="D")
    s = pd.Series([1.0, np.nan, np.nan, 4.0] + [np.nan] * 5 + [10.0, 11.0, 12.0], index=idx)
    filled = fill_short_gaps(s, limit=3)
    assert filled.iloc[1] == pytest.approx(2.0)  # 2-day gap filled
    assert filled.iloc[4:9].isna().all()  # 5-day gap left alone


def test_rolling_rain_is_missing_when_window_is_mostly_missing():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    rain = pd.Series([1.0] * 5 + [np.nan] * 5, index=idx)
    total = rolling_rain(rain, 10)
    assert np.isnan(total.iloc[-1])  # only 50% of the window observed


def test_target_is_future_change_and_features_use_only_the_past():
    idx = pd.date_range("2020-01-01", periods=60, freq="D")
    level = pd.Series(np.arange(60, dtype=float), index=idx)
    rain = pd.Series(0.0, index=idx)
    table = build_features(level, rain, horizon=10)
    assert table.loc["2020-01-01", "target"] == 10.0
    assert np.isnan(table["target"].iloc[-1])  # no future value to learn from

    # Changing a future value must not change any feature for earlier days.
    level_future_changed = level.copy()
    level_future_changed.iloc[-1] = 999.0
    altered = build_features(level_future_changed, rain, horizon=10)
    features = ["level", "change_7d", "change_30d", "rain_7d"]
    pd.testing.assert_frame_equal(table[features].iloc[:-1], altered[features].iloc[:-1])


def test_backtest_training_targets_end_before_the_test_year():
    idx = pd.date_range("2015-01-01", "2018-12-31", freq="D")
    level = pd.Series(np.sin(np.arange(len(idx)) / 30) * 10 + 50, index=idx)
    table = build_features(level, pd.Series(1.0, index=idx), horizon=30)
    train, test = split_for_year(table, 2017)
    assert train["target_date"].max() < pd.Timestamp("2017-01-01")
    assert test.index.min() >= pd.Timestamp("2017-01-01")


def test_cap_at_full_never_predicts_above_100_percent():
    capped = cap_at_full(np.array([5.0, 5.0]), np.array([98.0, 50.0]))
    assert capped.tolist() == [2.0, 5.0]


def test_baselines():
    idx = pd.date_range("2020-01-01", periods=4, freq="MS")
    X = pd.DataFrame({"level": [1, 2, 3, 4]}, index=idx)
    assert PersistenceModel().fit(X, [1, 2, 3, 4]).predict(X).tolist() == [0, 0, 0, 0]
    model = SeasonalMedianModel().fit(X, np.array([1.0, 2.0, 3.0, 4.0]))
    assert model.predict(X).tolist() == [1.0, 2.0, 3.0, 4.0]
