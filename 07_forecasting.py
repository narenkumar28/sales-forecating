"""Stage 7 - forecasting. Loads saved models and predicts the NEXT DAY for each city.

Usage:  python 07_forecasting.py [--city Chennai] [--as-of 2025-12-31]
All outputs are model predictions, labelled as such - they are not observations.
"""
import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from common import CITIES, GRAPHS, MODELS, PREDICTIONS, get_logger, load_cleaned
from features import build_features

log = get_logger("forecasting")


def forecast(as_of: str | None = None, city: str | None = None) -> pd.DataFrame:
    for f in ("rain_model.joblib", "temperature_model.joblib", "model_metadata.json"):
        if not (MODELS / f).exists():
            raise FileNotFoundError(f"models/{f} missing - run 06_model_training.py first")
    meta = json.loads((MODELS / "model_metadata.json").read_text())
    cols = meta["feature_columns"]
    rain_m, temp_m = joblib.load(MODELS / "rain_model.joblib"), joblib.load(MODELS / "temperature_model.joblib")
    feats = build_features(load_cleaned())
    last = pd.Timestamp(as_of) if as_of else feats.date.max()
    rows = feats[feats.date == last]
    if city:
        if city not in CITIES:
            raise ValueError(f"Unknown city '{city}'. Choose from {CITIES}")
        rows = rows[rows.city == city]
    if rows.empty:
        raise ValueError(f"No observations for {last.date()} (city={city})")
    if rows[cols].isna().any().any():
        raise ValueError("Not enough history (need 14 prior days) to build features for that date")
    out = pd.DataFrame({
        "city": rows.city.values, "last_observed_date": last.date(), "forecast_date": (last + pd.Timedelta(days=1)).date(),
        "predicted_rain_probability": rain_m.predict_proba(rows[cols])[:, 1].round(3),
        "predicted_rain_tomorrow": rain_m.predict(rows[cols]),
        "predicted_temperature_c": temp_m.predict(rows[cols]).round(1),
        "data_type": "MODEL PREDICTION (not an observation)"})
    return out


def comparison_graph() -> None:
    t = pd.read_csv(PREDICTIONS / "test_predictions_temperature.csv", parse_dates=["date"])
    r = pd.read_csv(PREDICTIONS / "test_predictions_rain_tomorrow.csv", parse_dates=["date"])
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    c = t[t.city == "Chennai"]
    axes[0].plot(c.date, c.actual_temp_tomorrow, label="Actual (observed)", lw=1)
    axes[0].plot(c.date, c.predicted_temp_tomorrow, label="Predicted (model)", lw=1, ls="--")
    axes[0].set(title="Next-day temperature, Chennai, 2025 test set", xlabel="Date of last observation (prediction is for the next day)", ylabel="°C")
    axes[0].legend()
    RocCurveDisplay.from_predictions(r.actual_rain_tomorrow, r.predicted_probability, ax=axes[1])
    axes[1].set_title("Rain-tomorrow ROC (test)")
    ConfusionMatrixDisplay.from_predictions(r.actual_rain_tomorrow, r.predicted_rain_tomorrow, ax=axes[2], colorbar=False)
    axes[2].set_title("Rain-tomorrow confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "prediction_comparison.png", dpi=130)
    plt.close(fig)
    log.info("Saved graphs/prediction_comparison.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city")
    ap.add_argument("--as-of", help="last observed date to forecast from (YYYY-MM-DD)")
    a = ap.parse_args()
    try:
        out = forecast(a.as_of, a.city)
    except (ValueError, FileNotFoundError) as exc:
        log.error("%s", exc)
        raise SystemExit(2)
    print("\n" + out.to_string(index=False) + "\n")
    custom = a.city or a.as_of  # custom queries must not overwrite the default latest forecast
    name = "forecast_custom.csv" if custom else "forecast_next_day.csv"
    path = PREDICTIONS / name
    out.to_csv(path, index=False)
    log.info("Saved %s", path)
    comparison_graph()


if __name__ == "__main__":
    main()
