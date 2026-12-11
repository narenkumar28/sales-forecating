"""Stage 6 - model training, chronological validation, comparison and saving."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common import FEATURES, METRICS, MODELS, RANDOM_STATE, REPORTS, TRAIN_END, VAL_END, get_logger
from features import TARGET_CLASS, TARGET_REG, feature_columns

log = get_logger("training")
RS = RANDOM_STATE


class PersistenceClassifier:
    """Baseline: predict tomorrow = today's rain_today (uses the first feature column order lookup)."""
    def __init__(self, idx): self.idx = idx
    def fit(self, X, y): return self
    def predict(self, X): return np.asarray(X)[:, self.idx].astype(int)
    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.c_[1 - p, p]


class PersistenceRegressor:
    """Baseline: predict tomorrow's temperature = today's temperature."""
    def __init__(self, idx): self.idx = idx
    def fit(self, X, y): return self
    def predict(self, X): return np.asarray(X)[:, self.idx].astype(float)


def classifiers(cols):
    models = {
        "Baseline: majority class": DummyClassifier(strategy="most_frequent"),
        "Baseline: persistence (rain_today)": PersistenceClassifier(cols.index("rain_today")),
        "Logistic Regression": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=RS),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=RS),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=RS)
    except ImportError:
        log.info("xgboost not installed - skipped (optional)")
    return models


def regressors(cols):
    models = {
        "Baseline: persistence (today's temperature)": PersistenceRegressor(cols.index("temperature")),
        "Linear Regression": Pipeline([("s", StandardScaler()), ("m", LinearRegression())]),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=RS),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=RS),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=RS),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=RS)
    except ImportError:
        pass
    return models


def cls_metrics(y, pred, proba):
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0), F1=f1_score(y, pred, zero_division=0),
                ROC_AUC=roc_auc_score(y, proba))


def reg_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return dict(MAE=mean_absolute_error(y, pred), MSE=mse, RMSE=float(np.sqrt(mse)), R2=r2_score(y, pred))


def main() -> None:
    df = pd.read_csv(FEATURES, parse_dates=["date"])
    cols = feature_columns(df)
    data = df.dropna(subset=cols + [TARGET_CLASS, TARGET_REG]).copy()
    data[TARGET_CLASS] = data[TARGET_CLASS].astype(int)
    train = data[data.date <= TRAIN_END]
    val = data[(data.date > TRAIN_END) & (data.date <= VAL_END)]
    test = data[data.date > VAL_END]
    trval = data[data.date <= VAL_END]
    split = f"train {train.date.min().date()}..{train.date.max().date()} ({len(train)}), validation {val.date.min().date()}..{val.date.max().date()} ({len(val)}), test {test.date.min().date()}..{test.date.max().date()} ({len(test)})"
    log.info("Chronological split: %s", split)
    results = {"split": split, "classification": [], "regression": []}

    # ---------- Classification: rain_tomorrow ----------
    rows, fitted = [], {}
    for name, m in classifiers(cols).items():
        m.fit(train[cols].values if name.startswith("Baseline") else train[cols], train[TARGET_CLASS])
        X = (lambda d: d[cols].values) if name.startswith("Baseline") else (lambda d: d[cols])
        v = cls_metrics(val[TARGET_CLASS], m.predict(X(val)), m.predict_proba(X(val))[:, 1])
        rows.append({"Model": name, "Split": "validation", **v})
        fitted[name] = m
        log.info("[cls] %-38s val AUC=%.3f F1=%.3f Acc=%.3f", name, v["ROC_AUC"], v["F1"], v["Accuracy"])
    cv = pd.DataFrame(rows)
    best_c = cv[~cv.Model.str.startswith("Baseline")].sort_values("ROC_AUC", ascending=False).iloc[0].Model
    log.info("Best classifier on validation (ROC-AUC): %s", best_c)
    # Refit every model on train+validation, evaluate once on the untouched test year
    test_rows = []
    pred_out = test[["date", "city", TARGET_CLASS]].rename(columns={TARGET_CLASS: "actual_rain_tomorrow"})
    for name, m in classifiers(cols).items():
        base = name.startswith("Baseline")
        m.fit(trval[cols].values if base else trval[cols], trval[TARGET_CLASS])
        Xt = test[cols].values if base else test[cols]
        pr = m.predict_proba(Xt)[:, 1]
        t = cls_metrics(test[TARGET_CLASS], m.predict(Xt), pr)
        test_rows.append({"Model": name, "Split": "test", **t})
        if name == best_c:
            final_c = m
            pred_out["predicted_probability"] = pr
            pred_out["predicted_rain_tomorrow"] = m.predict(Xt)
    cls_table = pd.concat([cv, pd.DataFrame(test_rows)])
    cls_table.to_csv(METRICS / "classification_metrics.csv", index=False)
    pred_out.assign(type="MODEL PREDICTION on held-out 2025 test data").to_csv(
        METRICS.parent / "predictions" / "test_predictions_rain_tomorrow.csv", index=False)
    joblib.dump(final_c, MODELS / "rain_model.joblib")

    # ---------- Regression: next-day temperature ----------
    rows = []
    for name, m in regressors(cols).items():
        base = name.startswith("Baseline")
        m.fit(train[cols].values if base else train[cols], train[TARGET_REG])
        p = m.predict(val[cols].values if base else val[cols])
        rows.append({"Model": name, "Split": "validation", **reg_metrics(val[TARGET_REG], p)})
        log.info("[reg] %-44s val RMSE=%.3f R2=%.3f", name, rows[-1]["RMSE"], rows[-1]["R2"])
    rv = pd.DataFrame(rows)
    best_r = rv[~rv.Model.str.startswith("Baseline")].sort_values("RMSE").iloc[0].Model
    log.info("Best regressor on validation (RMSE): %s", best_r)
    test_rows = []
    pred_t = test[["date", "city", TARGET_REG]].rename(columns={TARGET_REG: "actual_temp_tomorrow"})
    for name, m in regressors(cols).items():
        base = name.startswith("Baseline")
        m.fit(trval[cols].values if base else trval[cols], trval[TARGET_REG])
        p = m.predict(test[cols].values if base else test[cols])
        test_rows.append({"Model": name, "Split": "test", **reg_metrics(test[TARGET_REG], p)})
        if name == best_r:
            final_r = m
            pred_t["predicted_temp_tomorrow"] = p
    reg_table = pd.concat([rv, pd.DataFrame(test_rows)])
    reg_table.to_csv(METRICS / "regression_metrics.csv", index=False)
    pred_t.assign(type="MODEL PREDICTION on held-out 2025 test data").to_csv(
        METRICS.parent / "predictions" / "test_predictions_temperature.csv", index=False)
    joblib.dump(final_r, MODELS / "temperature_model.joblib")
    meta = {"feature_columns": cols, "best_classifier": best_c, "best_regressor": best_r, "split": split,
            "final_models_trained_on": f"train+validation up to {VAL_END}"}
    (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Feature importance of the chosen models, when available
    for tag, mdl in (("rain", final_c), ("temperature", final_r)):
        est = mdl.steps[-1][1] if hasattr(mdl, "steps") else mdl
        imp = getattr(est, "feature_importances_", None)
        if imp is None and hasattr(est, "coef_"):
            imp = np.abs(np.ravel(est.coef_))
        if imp is not None:
            pd.Series(imp, index=cols).sort_values(ascending=False).head(15).to_csv(METRICS / f"top_features_{tag}.csv", header=["importance"])

    write_report(cls_table, reg_table, best_c, best_r, split, test, cols)
    log.info("Models saved to %s", MODELS)


def write_report(cls_table, reg_table, best_c, best_r, split, test, cols):
    fmt = lambda t: t.round(4).to_markdown(index=False) if hasattr(t, "to_markdown") else t.round(4).to_string(index=False)
    try:
        import tabulate  # noqa: F401
    except ImportError:
        fmt = lambda t: "```\n" + t.round(4).to_string(index=False) + "\n```"
    tc = cls_table[cls_table.Split == "test"]
    tr = reg_table[reg_table.Split == "test"]
    bc = tc[tc.Model == best_c].iloc[0]
    br = tr[tr.Model == best_r].iloc[0]
    base_t = tr[tr.Model.str.startswith("Baseline")].iloc[0]
    base_c = tc[tc.Model.str.contains("persistence")].iloc[0]
    text = f"""# Model Comparison Report

## Methodology
- Data: `dataset/weather_data_tamilnadu.xlsx` (5,844 daily records, 4 cities, 2022-2025). **Synthetic practice data** per its Project_Info sheet.
- Split (chronological, no shuffling): {split}.
- Features: {len(cols)} leakage-safe features (lags, rolling means, cyclical calendar terms, city/season indicators).
- Model selection used **validation** results only. Selected models were then refit on train+validation and scored once on the held-out 2025 test year.
- Tasks: (1) classification of `rain_tomorrow`; (2) regression of next-day temperature. ARIMA was not used: with 4 parallel city series and many exogenous predictors, a lag-feature approach was simpler and equally valid here.

## Classification - rain_tomorrow
Validation and test metrics:

{fmt(cls_table)}

**Selected model: {best_c}** (highest validation ROC-AUC among non-baseline models). Test: Accuracy {bc.Accuracy:.3f}, Precision {bc.Precision:.3f}, Recall {bc.Recall:.3f}, F1 {bc.F1:.3f}, ROC-AUC {bc.ROC_AUC:.3f}.
Persistence baseline on test: F1 {base_c.F1:.3f}, ROC-AUC {base_c.ROC_AUC:.3f}.

## Regression - next-day temperature (deg C)
{fmt(reg_table)}

**Selected model: {best_r}** (lowest validation RMSE among non-baseline models). Test: MAE {br.MAE:.3f}, RMSE {br.RMSE:.3f}, R2 {br.R2:.3f}. Persistence baseline test RMSE: {base_t.RMSE:.3f}.

## Limitations
- Data are synthetic; results say nothing about real Tamil Nadu weather.
- Only a 1-day horizon is supported: multi-day forecasts would require forecasting every input variable recursively, with compounding error.
- Only 4 cities and 4 years of data; the test year is a single year.
- Rain classes are imbalanced (about 21% rainy); accuracy alone is misleading, so precision, recall, F1 and ROC-AUC are reported.

Actual-vs-predicted rows: `output/predictions/test_predictions_*.csv`. Graph: `graphs/prediction_comparison.png`.
"""
    (REPORTS / "model_comparison_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
