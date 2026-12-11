"""Shared paths, logging and data-loading helpers for the weather forecasting project."""
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "weather_data_tamilnadu.xlsx"
SHEET = "Weather_Data"
GRAPHS = ROOT / "graphs"
MODELS = ROOT / "models"
REPORTS = ROOT / "output" / "reports"
PROCESSED = ROOT / "output" / "processed"
PREDICTIONS = ROOT / "output" / "predictions"
METRICS = ROOT / "output" / "model_metrics"
CLEANED = PROCESSED / "weather_cleaned.csv"
FEATURES = PROCESSED / "weather_features.csv"

NUMERIC = ["temperature", "humidity", "rainfall", "wind_speed", "pressure", "cloud_cover"]
CITIES = ["Chennai", "Coimbatore", "Erode", "Madurai"]
SEASONS = ["Winter", "Summer", "Southwest Monsoon", "Northeast Monsoon"]
# Chronological split: train 2022-2023, validation 2024, test 2025
TRAIN_END, VAL_END = "2023-12-31", "2024-12-31"
RANDOM_STATE = 42

for _d in (GRAPHS, MODELS, REPORTS, PROCESSED, PREDICTIONS, METRICS):
    _d.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    return logging.getLogger(name)


def load_raw() -> pd.DataFrame:
    """Read the original workbook (never modified)."""
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")
    return pd.read_excel(DATASET, sheet_name=SHEET)


def load_cleaned() -> pd.DataFrame:
    if not CLEANED.exists():
        raise FileNotFoundError(f"{CLEANED} missing - run 02_cleaning.py first")
    return pd.read_csv(CLEANED, parse_dates=["date"])
