"""Leakage-safe feature engineering. Every feature uses only today's and earlier observations."""
import numpy as np
import pandas as pd

from common import CITIES, NUMERIC, SEASONS

TARGET_CLASS = "rain_tomorrow"
TARGET_REG = "temp_tomorrow"
LAGS = (1, 2, 3, 7)
WINDOWS = (3, 7, 14)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["city", "date"]).reset_index(drop=True).copy()
    g = df.groupby("city", sort=False)
    new = {}
    for col in NUMERIC + ["rain_today"]:
        for k in LAGS:
            new[f"{col}_lag{k}"] = g[col].shift(k)
    for col in ("temperature", "humidity", "rainfall", "pressure", "cloud_cover"):
        for w in WINDOWS:
            new[f"{col}_roll{w}_mean"] = g[col].transform(lambda s, w=w: s.rolling(w).mean())
    new["temperature_roll7_std"] = g["temperature"].transform(lambda s: s.rolling(7).std())
    new["rain_days_last7"] = g["rain_today"].transform(lambda s: s.rolling(7).sum())
    new["pressure_change_1d"] = df["pressure"] - g["pressure"].shift(1)
    new["temperature_change_1d"] = df["temperature"] - g["temperature"].shift(1)
    doy, dow = df.date.dt.dayofyear, df.date.dt.dayofweek
    for name, val, period in (("month", df.month, 12), ("doy", doy, 366), ("dow", dow, 7)):
        new[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        new[f"{name}_cos"] = np.cos(2 * np.pi * val / period)
    new["year"] = df.date.dt.year
    for c in CITIES:
        new[f"city_{c}"] = (df.city == c).astype(int)
    for s in SEASONS:
        new[f"season_{s.replace(' ', '_')}"] = (df.season == s).astype(int)
    out = pd.concat([df, pd.DataFrame(new)], axis=1)
    # Targets look one day AHEAD, so they are labels only and never used as inputs.
    out[TARGET_REG] = out.groupby("city", sort=False)["temperature"].shift(-1)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    base = NUMERIC + ["rain_today"]
    engineered = [c for c in df.columns if any(c.startswith(p) for p in (
        tuple(f"{b}_lag" for b in base) + tuple(f"{b}_roll" for b in NUMERIC) +
        ("rain_days_last7", "pressure_change", "temperature_change", "month_", "doy_", "dow_", "city_", "season_")))]
    cols = base + engineered
    banned = {TARGET_CLASS, TARGET_REG}
    assert not banned & set(cols), "target leaked into features"
    return list(dict.fromkeys(cols))
