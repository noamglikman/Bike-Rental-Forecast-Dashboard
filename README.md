# Bike-Rental Forecast Dashboard

Historical replay of hourly system-wide bike rentals using the UCI Bike Sharing dataset. Python 3.12 is the project environment. The five fitted methods are seasonal baseline, Ridge, Lasso, Poisson regression and Bayesian linear regression.

## Installation and run

From the repository root, with Python 3.12 available:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_evaluate.py
.\.venv\Scripts\python.exe -m pytest checks -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use the original `data/hour.csv` (17,379 rows), obtained from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). See `data/Readme.txt` for the original dataset attribution. Weather variables retain their supplied normalized units. The app loads saved artifacts and never refits the models. Regeneration time depends on the computer; record measured time from the training script. Restart the app after regenerating saved results to clear caches. Only load joblib files generated locally or from a trusted repository.

## Chronological protocol

Training: Jan 2011–Apr 2012. Validation: May–Jul 2012. Test: Aug–Dec 2012. The input builders use exact earlier timestamps and complete previous 24-hour windows. Missing predictors use training medians with original missing flags. Calendar categories use training-fitted one-hot encoding and numeric history is standardized using training only. Unknown categories have all-zero encoded columns; constant numeric columns are handled by StandardScaler. No target count or same-hour weather enters the single-hour input builder. Previous completed test outcomes may become inputs for subsequent test hours without fitting again.

`train_evaluate.py` fits candidate models on training only, selects each by validation MAE, freezes a validation-selected default, then replays test forecasts. Ties keep the first candidate in the declared grid and the first model in the documented model order. The Bayesian noise grid is based on training residual MSE from a fixed alpha=1 Ridge fit. Negative Gaussian interval endpoints are retained. Negative linear point means are clipped at zero; fractional values are not rounded for scoring.

## Outputs and code

- `data.py` / `features.py`: source data, audit, calendar and exact historical predictors.
- `preprocessing.py`: training-only transformation and feature names.
- `models/`: existing seasonal baseline and direct Bayesian posterior implementation.
- `forecast_engine.py`: shared predictor and single-hour replay; source/replacement table.
- `train_evaluate.py`: fitting, selection, evaluation and persistence.
- `app.py`: four interactive screens; forecasts are recomputed with loaded models.
- `saved_models/forecast_bundle.joblib`: selected fitted models and preprocessing, including posterior and baseline lookup.
- `outputs/config.json`: selected settings, default, feature order, period boundaries, tie rule and numeric tolerance.
- `outputs/predictions.csv`: period, model, target timestamp, calendar groups, actual, raw mean, unrounded scored point forecast, signed and absolute errors, 80/95% endpoints and Bayesian variance components. Blank interval/variance cells mean unavailable; variance is in squared rental units.
- `outputs/metrics.csv`: model/period, scored count, MAE/RMSE in rentals, selected fit time in seconds (excludes preprocessing and candidate search), Poisson mean negative log probability (natural log).
- `outputs/validation_results.csv`: candidate settings, input variant, validation n/MAE, fit time, selected flag and available coefficient counts.
- `outputs/coverage.csv`: test model, nominal level, group/value, n, observed coverage fraction and mean interval width (rentals).
- `outputs/lasso_coefficients.csv`: penalty, encoded feature, coefficient; intercept separately named.
- `outputs/count_distribution.csv`: frozen training-derived bins and training/validation counts and proportions.
- `outputs/baseline_lookup.csv`, `outputs/data_audit.csv`: training lookup and data quality audit.
- `checks/`: executable tests. Integration fixtures are artificial and do not represent measured UCI performance.

See [Streamlit documentation](https://docs.streamlit.io/) and [scikit-learn documentation](https://scikit-learn.org/stable/).

## Submission checklist

After generating outputs on the original dataset, verify the running app and exports against the saved predictions. Finish and review `report.pdf`, `ai_log.md`, and the approximately three-minute screen recording; link the final recording and commit/tag here. Do not mark these items complete before reviewing actual results. The supplied upgrade does not include the original dataset or a completed recording.
