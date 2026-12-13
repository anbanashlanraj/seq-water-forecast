"""End-to-end run: raw files -> cleaned data -> backtest -> forecast -> results.json."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import pandas as pd

from .backtest import INTERVAL, forecast_latest, run_backtest
from .data import (
    GRID_STABLE_FROM,
    clean_grid_storage,
    coverage,
    last_valid,
    load_bom_rainfall,
    load_storage_dir,
)
from .features import build_features
from .models import BEST_MODEL

HORIZON_DAYS = 30
FIRST_TEST_YEAR = 2013
BRISBANE_STATION = "IDCJAC0009_040913_1800_Data.csv"
ESK_STATION = "IDCJAC0009_040075_1800_Data.csv"
SHOWCASE_FROM = "2024-01-01"


def _round(values, digits=2):
    return [None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), digits) for v in values]


def run(raw_dir: str | Path = "data/raw", out_path: str | Path = "docs/results.json") -> dict:
    raw_dir = Path(raw_dir)
    warnings.filterwarnings("ignore", category=UserWarning)

    storages = load_storage_dir(raw_dir / "seqwater")
    grid_raw = storages["SEQ Water Grid"]
    grid, rejected = clean_grid_storage(grid_raw)

    brisbane = load_bom_rainfall(raw_dir / "bom" / BRISBANE_STATION)
    esk = load_bom_rainfall(raw_dir / "bom" / ESK_STATION)

    table = build_features(grid, brisbane["rain_mm"], horizon=HORIZON_DAYS)
    last_year = int(table.dropna(subset=["target"]).index.max().year)
    result = run_backtest(table, FIRST_TEST_YEAR, last_year)
    forecast = forecast_latest(table)

    # --- data for the charts -------------------------------------------------
    level = table["level"]
    monthly_rain = brisbane["rain_mm"].loc[GRID_STABLE_FROM:].resample("MS").sum(min_count=25)

    best = result.predictions[result.predictions["model"] == BEST_MODEL].set_index("date")
    show = best.loc[SHOWCASE_FROM:]
    band = result.intervals.set_index("date").loc[SHOWCASE_FROM:]
    target_dates = show.index + pd.Timedelta(days=HORIZON_DAYS)

    # --- data-quality findings ---------------------------------------------
    joint = pd.concat(
        [
            brisbane["rain_mm"].loc["2009-08":"2023-12"].resample("MS").sum(min_count=25),
            esk["rain_mm"].loc["2009-08":"2023-12"].resample("MS").sum(min_count=25),
        ],
        axis=1,
    ).dropna()
    rain_since = brisbane.loc[GRID_STABLE_FROM:]
    over_full = {
        name: int((frame["pct"] > 100).sum())
        for name, frame in storages.items()
        if name != "SEQ Water Grid"
    }
    rejected_by_year = rejected.groupby(rejected.index.year).size()

    worst = rejected.sort_values("deviation", ascending=False).iloc[0]
    quality = {
        "grid_rejected_example": {
            "date": rejected["deviation"].idxmax().date().isoformat(),
            "pct": float(worst["pct"]),
            "ml": round(float(worst["ml"])),
            "pct_implied_by_volume": round(float(worst["ml"]) / rejected.attrs["capacity_ml"] * 100, 1),
        },
        "grid_capacity_ml": round(rejected.attrs["capacity_ml"]),
        "grid_rows_rejected": int(len(rejected)),
        "grid_rows_checked": int(grid_raw.loc[GRID_STABLE_FROM:, "pct"].notna().sum()),
        "grid_rejected_by_year": {str(k): int(v) for k, v in rejected_by_year.items()},
        "grid_days_missing_after_cleaning": int(level.loc[GRID_STABLE_FROM:].isna().sum()),
        "pre_2009_capacity_ml": [
            round(float((grid_raw["ml"] / (grid_raw["pct"] / 100)).loc["2008-07":"2008-12"].median())),
            round(float((grid_raw["ml"] / (grid_raw["pct"] / 100)).loc["2009-01":"2009-06"].median())),
        ],
        "days_over_100pct": over_full,
        "brisbane_missing_days": int(rain_since["rain_mm"].isna().sum()),
        "brisbane_coverage": round(coverage(rain_since["rain_mm"]), 4),
        "brisbane_unchecked_share": round(float((rain_since["quality"] == "N").mean()), 3),
        "esk_last_date": last_valid(esk["rain_mm"]).date().isoformat(),
        "esk_accumulated_days": int(esk.loc[GRID_STABLE_FROM:, "accumulated"].sum()),
        "brisbane_esk_monthly_corr": round(float(joint.corr().iloc[0, 1]), 3),
        "brisbane_esk_months": int(len(joint)),
    }

    metrics = result.metrics.reset_index()
    results = {
        "horizon_days": HORIZON_DAYS,
        "interval_pct": int(round((INTERVAL[1] - INTERVAL[0]) * 100)),
        "best_model": BEST_MODEL,
        "backtest_years": [FIRST_TEST_YEAR, last_year],
        "backtest_days": int(result.metrics["n"].iloc[0]),
        "interval_coverage": round(result.interval_coverage, 4),
        "metrics": [
            {
                "model": r.model,
                "mae": round(r.mae, 3),
                "rmse": round(r.rmse, 3),
                "skill": round(r.skill_vs_no_change, 4),
            }
            for r in metrics.itertuples()
        ],
        "yearly_mae": {
            str(year): {m: round(float(v), 3) for m, v in row.items()}
            for year, row in result.yearly.iterrows()
        },
        "forecast": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in forecast.items()},
        "series": {
            "grid_dates": [d.date().isoformat() for d in level.loc[GRID_STABLE_FROM:].index],
            "grid_pct": _round(level.loc[GRID_STABLE_FROM:].to_numpy(), 1),
            "rain_months": [d.date().isoformat() for d in monthly_rain.index],
            "rain_mm": _round(monthly_rain.to_numpy(), 1),
            "backtest_dates": [d.date().isoformat() for d in target_dates],
            "backtest_actual": _round(show["level"].to_numpy() + show["actual_change"].to_numpy(), 2),
            "backtest_predicted": _round(show["level"].to_numpy() + show["predicted_change"].to_numpy(), 2),
            "backtest_low": _round(show["level"].to_numpy() + band["low_change"].to_numpy(), 2),
            "backtest_high": _round(show["level"].to_numpy() + band["high_change"].to_numpy(), 2),
        },
        "quality": quality,
        "data_as_of": last_valid(grid_raw["pct"]).date().isoformat(),
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    summary = run()
    print(json.dumps({k: summary[k] for k in ("metrics", "interval_coverage", "forecast")}, indent=2))
