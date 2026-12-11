"""Stage 1 - data understanding: dimensions, types, missing, duplicates, dates, targets."""
import json

import pandas as pd

from common import NUMERIC, REPORTS, DATASET, get_logger, load_raw

log = get_logger("understanding")


def main() -> None:
    df = load_raw()
    log.info("File: %s (%.1f KB)", DATASET.name, DATASET.stat().st_size / 1024)
    log.info("Shape: %d rows x %d columns", *df.shape)
    print(df.head(), "\n")
    print(df.dtypes, "\n")
    desc = df.describe(include="all").T
    print(desc, "\n")
    missing = df.isna().sum()
    dup_exact = int(df.duplicated().sum())
    dup_key = int(df.duplicated(["date", "city"]).sum())
    per_city = df.groupby("city")["date"].agg(["min", "max", "count", "nunique"])
    gaps = int(df.sort_values(["city", "date"]).groupby("city")["date"].diff().dt.days.dropna().ne(1).sum())
    profile = {
        "file": DATASET.name, "rows": len(df), "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in missing.items() if v},
        "exact_duplicates": dup_exact, "duplicate_date_city_keys": dup_key,
        "date_min": str(df.date.min().date()), "date_max": str(df.date.max().date()),
        "date_gaps_within_city": gaps,
        "numeric_columns": NUMERIC, "categorical_columns": ["city", "season"],
        "binary_labels": ["rain_today", "rain_tomorrow"],
        "datasets_found": 1,
        "possible_targets": {
            "rain_tomorrow": "classification (will it rain >1 mm tomorrow?) - the dataset's own TARGET column",
            "temperature (next day)": "regression - derived by shifting temperature one day within city",
            "rainfall (next day)": "regression - heavily zero-inflated, harder",
        },
        "notes": "Source is synthetic practice data (see Project_Info sheet); results are not real-world forecasts.",
    }
    desc.to_csv(REPORTS / "descriptive_statistics.csv")
    per_city.to_csv(REPORTS / "date_coverage_by_city.csv")
    (REPORTS / "dataset_inspection.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    with open(REPORTS / "dataset_inspection.txt", "w", encoding="utf-8") as f:
        f.write("DATASET INSPECTION REPORT\n=========================\n")
        for k, v in profile.items():
            f.write(f"{k}: {v}\n")
        f.write("\nDate coverage per city\n" + per_city.to_string() + "\n")
        f.write("\nDescriptive statistics\n" + desc.to_string() + "\n")
    log.info("Missing: %s | exact dups: %d | key dups: %d | gaps: %d", profile["missing_values"], dup_exact, dup_key, gaps)
    log.info("Saved inspection report to %s", REPORTS)


if __name__ == "__main__":
    main()
