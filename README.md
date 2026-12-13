# How full will South East Queensland's water grid be in 30 days?

An end-to-end data science project: public Seqwater storage records and Bureau of Meteorology rainfall, validated and cleaned, turned into a 30-day storage forecast with a calibrated uncertainty range, and evaluated with a walk-forward backtest over 2013–2026.

**Live dashboard:** https://anbanashlanraj.github.io/seq-water-forecast/

## Results (data to 12 December 2026)

| Model | Mean absolute error (percentage points) | vs "no change" |
|---|---|---|
| Median linear regression | 1.69 | 12% better |
| Seasonal median (baseline) | 1.71 | 11% better |
| Gradient boosting | 1.77 | 8% better |
| No change (baseline) | 1.93 | – |

*5,064 out-of-sample daily forecasts, 2013–2026. Each year is forecast by models trained only on earlier years.*

- **Thirty-day storage is fairly predictable, but mostly from seasonality.** A simple seasonal median is within 0.01 points of the best model, and gradient boosting does worse than both. The next month depends mostly on rain that has not fallen yet, so a simple, explainable model is the right recommendation.
- **The uncertainty range is calibrated.** The 80% forecast range contained 79.6% of actual outcomes in the backtest.
- **Latest forecast:** grid storage of 82.9% on 12 Dec 2026, forecast 82.5% for 11 Jan 2027 (80% range 80.6–88.1%).

## Data quality findings

Most of the effort went into deciding what in the public data can be trusted:

1. **The grid's definition changed in 2008–09.** Volume ÷ % full implies a total capacity of ~1.78 million ML in late 2008, ~1.87 million ML in early 2009 and ~2.20 million ML from August 2009. The analysis starts in August 2009.
2. **77 grid records contradict their own volume** (mostly in 2011). Example: 31 Oct 2009 reads 75.4% full, but its volume is 35.1% of capacity. Records more than 1% off the stable capacity are removed, not trusted.
3. **Individual dams report more than 100% full** (Somerset 938 days, Wivenhoe 165, North Pine 90) because of flood storage and reduced full supply levels, so the project forecasts the grid total instead.
4. **Rainfall has gaps and is mostly not yet quality-controlled** (Brisbane: 98.5% coverage since Aug 2009; 91% of values unchecked by BoM). Rolling totals are left blank when more than 20% of a window is missing.
5. **Brisbane city rainfall is a reasonable catchment proxy**: monthly correlation of 0.83 with Esk (inside the Wivenhoe catchment). Esk could not be used directly because its daily record stops in January 2024.

## Method

1. **Ingest** daily storage (Seqwater) and daily rainfall (BoM IDCJAC0009, stations 040913 Brisbane and 040075 Esk).
2. **Validate and clean**: cross-check % against volume, fill only gaps of 3 days or less, spread multi-day rainfall totals.
3. **Features known on the forecast day**: current level, change over 7/30/90 days, rainfall over 7/30/90 days, time of year.
4. **Models vs baselines**: no change, seasonal median, median (quantile) linear regression, gradient boosting with absolute-error loss. Forecasts are capped at 100% full.
5. **Walk-forward backtest**: for each year, train only on rows whose 30-day outcome was known before 1 January.
6. **Uncertainty**: 10th and 90th percentile quantile regressions, checked for calibration.

## Project structure

```
src/seqwater_forecast/
  data.py       load + validate Seqwater and BoM files
  features.py   leak-free feature table
  models.py     baselines, quantile regression, gradient boosting
  backtest.py   walk-forward evaluation and latest forecast
  pipeline.py   end-to-end run -> docs/results.json
  report.py     renders the dashboard -> docs/index.html
tests/          unit tests (cleaning, leakage, physical cap, baselines)
site/           dashboard template (plain HTML/SVG/JS, no dependencies)
data/raw/       source files as downloaded
.github/        CI: tests + full pipeline run on every push
```

## Run it

```bash
pip install -e ".[dev]"
pytest -q
python -m seqwater_forecast --repo-url https://github.com/<you>/seq-water-forecast
```

Or with Docker:

```bash
docker build -t seq-water-forecast .
docker run --rm -v "$PWD/docs:/app/docs" seq-water-forecast
```

## Limitations and next steps

- Add rainfall forecasts and seasonal outlooks as inputs: that is where real accuracy gains would come from.
- Grid storage is actively managed (transfers, desalination, flood releases). A utility's own operations data would explain much of the remaining error.
- Replace single-gauge rainfall with gridded catchment-average rainfall.
- Schedule the pipeline as a daily cloud job (e.g. Databricks or Azure) to refresh data and forecasts automatically.

## Data sources and attribution

- Storage: [Seqwater historic dam levels](https://www.seqwater.com.au/historic-dam-levels). Seqwater notes this is automated daily data that has not been verified.
- Rainfall: [Bureau of Meteorology Climate Data Online](https://www.bom.gov.au/climate/data/), daily rainfall product IDCJAC0009. © Commonwealth of Australia, Bureau of Meteorology.

Independent portfolio project, not affiliated with or endorsed by Seqwater or the Bureau of Meteorology, and not an operational water-supply forecast.

*Author: Anban Ashlan Raj · [LinkedIn](https://www.linkedin.com/in/anbanraj)*
