# End-to-End Weather Forecasting with Machine Learning

## Overview and objectives
Forecast **next-day rain (yes/no)** and **next-day temperature** for four Tamil Nadu cities (Chennai, Coimbatore, Erode, Madurai) from daily weather records, using leakage-safe features and chronological validation.

> **The dataset is synthetic practice data** (its `Project_Info` sheet says so). Results demonstrate the workflow; they are not real-world forecasts.

## Dataset
`dataset/weather_data_tamilnadu.xlsx` - sheet `Weather_Data`: 5,844 rows x 12 columns (4 cities x 1,461 days, 2022-01-01 to 2025-12-31): date, city, temperature, humidity, rainfall, wind_speed, pressure, cloud_cover, rain_today, rain_tomorrow, month, season. Only 4 `rain_tomorrow` cells are blank (2025-12-31, next day is outside the data); they are never imputed. Only one dataset was available, so nothing was combined. The raw file is never modified.

## Architecture
| File | Purpose |
|---|---|
| `common.py` | Paths, split dates, logging, loaders |
| `features.py` | Reusable feature builder (shared by training and forecasting) |
| `01_understanding.py` | Inspection: shape, dtypes, stats, missing, duplicates, date coverage, candidate targets -> `output/reports/` |
| `02_cleaning.py` | Validation checks, type fixes, duplicate checks, outlier investigation (retained), saves `output/processed/weather_cleaned.csv` |
| `03_eda.py` | Summaries by city/season/month/year, correlations, key observations -> `output/reports/eda_summary.txt` |
| `04_visualization.py` | 9 Matplotlib/Seaborn figures -> `graphs/` |
| `05_feature_engineering.py` | Lags (1,2,3,7), rolling means (3,7,14), cyclical month/day-of-year/weekday, city and season indicators -> `output/processed/weather_features.csv` |
| `06_model_training.py` | Baselines + models, chronological split, comparison, saves models and `output/reports/model_comparison_report.md` |
| `07_forecasting.py` | Loads saved models, forecasts next day per city, saves CSV and `graphs/prediction_comparison.png` |
| `main.py` | Runs all stages with logging, skip-if-done and error stops |

## Technologies
Python 3.10+, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, openpyxl, joblib. XGBoost is used automatically if installed (optional).

## Installation (Windows PowerShell, existing `env`)
```powershell
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```
Without activating: `.\env\Scripts\python.exe main.py`. If script execution is blocked: `Set-ExecutionPolicy -Scope Process Bypass`.

## Running
- `python main.py` - run everything; stages whose outputs exist are skipped.
- `python main.py --force` - re-run all stages.
- `python main.py --from 5` - start at a stage number.
- `python 07_forecasting.py --city Chennai --as-of 2025-06-30` - custom forecast (saved to `forecast_custom.csv`).

## Methodology
- **Split (chronological):** train 2022-2023, validation 2024, test 2025. Models are chosen on validation, refit on train+validation, and scored once on test.
- **Leakage control:** features use today and earlier days only; targets are next-day labels; no imputation uses future data.
- **Classification (`rain_tomorrow`):** majority-class and persistence baselines, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (+ XGBoost if installed). Metrics: Accuracy, Precision, Recall, F1, ROC-AUC.
- **Regression (next-day temperature):** persistence baseline, Linear Regression, Decision Tree, Random Forest, Gradient Boosting. Metrics: MAE, MSE, RMSE, R2.
- ARIMA was not used: four parallel city series with many predictors are handled more simply with lag features.

## Outputs
- `output/reports/` inspection, cleaning log, EDA, feature notes, model comparison report
- `output/model_metrics/` metrics CSVs and top features
- `output/predictions/` held-out test predictions and `forecast_next_day.csv` (labelled MODEL PREDICTION)
- `models/` `rain_model.joblib`, `temperature_model.joblib` (full pipelines including scaling), `model_metadata.json` (feature list, split)
- `graphs/` all figures

## Limitations and future work
Synthetic data; 1-day horizon only (multi-day needs recursive forecasting of every variable); four cities and four years; single test year; default hyperparameters (could add time-series cross-validation and tuning); rain threshold of 0.5 could be tuned for the precision/recall trade-off you prefer.
