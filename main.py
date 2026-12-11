"""Run the complete weather forecasting workflow:  python main.py  [--force] [--from N]"""
import argparse
import logging
import subprocess
import sys
import time

from common import (CLEANED, FEATURES, GRAPHS, METRICS, MODELS, PREDICTIONS, REPORTS, ROOT, get_logger)

log = get_logger("main")
# (script, title, outputs that prove the stage already ran)
STAGES = [
    ("01_understanding.py", "Dataset inspection", [REPORTS / "dataset_inspection.json"]),
    ("02_cleaning.py", "Data cleaning", [CLEANED]),
    ("03_eda.py", "Exploratory data analysis", [REPORTS / "eda_summary.txt"]),
    ("04_visualization.py", "Data visualisation", [GRAPHS / "correlation_heatmap.png", GRAPHS / "outlier_analysis.png"]),
    ("05_feature_engineering.py", "Feature engineering", [FEATURES]),
    ("06_model_training.py", "Model development and evaluation", [MODELS / "rain_model.joblib", MODELS / "temperature_model.joblib", METRICS / "classification_metrics.csv"]),
    ("07_forecasting.py", "Forecast generation", [PREDICTIONS / "forecast_next_day.csv", GRAPHS / "prediction_comparison.png"]),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-run every stage even if outputs exist")
    ap.add_argument("--from", dest="start", type=int, default=1, help="first stage number to run (1-7)")
    args = ap.parse_args()
    t0 = time.time()
    for n, (script, title, outputs) in enumerate(STAGES, 1):
        if n < args.start:
            continue
        if not args.force and all(p.exists() for p in outputs):
            log.info("[%d/%d] %s - outputs exist, skipping (use --force to re-run)", n, len(STAGES), title)
            continue
        log.info("[%d/%d] %s (%s)", n, len(STAGES), title, script)
        res = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
        if res.returncode != 0:
            log.error("Stage %d (%s) FAILED with exit code %d - stopping.", n, script, res.returncode)
            return res.returncode
        missing = [p.name for p in outputs if not p.exists()]
        if missing:
            log.error("Stage %d finished but did not create: %s", n, missing)
            return 1
    log.info("Pipeline finished in %.1fs. Reports: output/reports | Graphs: graphs | Models: models | Predictions: output/predictions", time.time() - t0)
    return 0


if __name__ == "__main__":
    logging.captureWarnings(True)
    sys.exit(main())
