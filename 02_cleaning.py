"""Stage 2 - cleaning. Validates, standardises types, never imputes using future data."""
import pandas as pd

from common import CITIES, CLEANED, NUMERIC, REPORTS, SEASONS, get_logger, load_raw

log = get_logger("cleaning")


def season_of(month: int) -> str:
    if month in (1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Southwest Monsoon"
    return "Northeast Monsoon"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    log_lines: list[str] = []
    n0 = len(df)
    df = df.copy()
    for col in ("city", "season"):
        df[col] = df[col].astype(str).str.strip()
    df["city"] = df["city"].str.title()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="raise")
    exact = int(df.duplicated().sum())
    df = df.drop_duplicates()
    key_dups = int(df.duplicated(["date", "city"]).sum())
    if key_dups:
        raise ValueError(f"{key_dups} conflicting date+city rows - needs manual review")
    log_lines.append(f"Exact duplicates removed: {exact}; conflicting date+city keys: {key_dups}")

    # Validity checks (flag/report, never silently alter)
    checks = {
        "negative rainfall": int((df.rainfall < 0).sum()),
        "humidity outside 0-100": int((~df.humidity.between(0, 100)).sum()),
        "cloud_cover outside 0-100": int((~df.cloud_cover.between(0, 100)).sum()),
        "unknown city": int((~df.city.isin(CITIES)).sum()),
        "unknown season": int((~df.season.isin(SEASONS)).sum()),
        "month != date month": int((df.date.dt.month != df.month).sum()),
        "season != month rule": int((df.month.map(season_of) != df.season).sum()),
        "rain_today != (rainfall>1)": int(((df.rainfall > 1).astype(int) != df.rain_today).sum()),
    }
    for k, v in checks.items():
        log_lines.append(f"Check - {k}: {v}")
        if v:
            log.warning("%s: %d rows", k, v)

    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    nxt = df.groupby("city")["rain_today"].shift(-1)
    mismatch = int(((nxt != df["rain_tomorrow"]) & nxt.notna() & df["rain_tomorrow"].notna()).sum())
    log_lines.append(f"Check - rain_tomorrow != next-day rain_today: {mismatch}")

    # Missing values: only rain_tomorrow on the final date is blank. It is a structural
    # blank (next day is outside the data), so it is kept as NaN - never filled.
    miss = df.isna().sum()
    miss = miss[miss > 0]
    log_lines.append(f"Missing values kept as NaN (no imputation): {miss.to_dict()}")

    # Outliers: investigated with IQR per city+season; retained (all physically plausible).
    out_total = 0
    for col in NUMERIC:
        # Rainfall is zero-inflated, so it is assessed on rainy days (>1 mm) per city only.
        sub = df[df.rainfall > 1] if col == "rainfall" else df
        keys = ["city"] if col == "rainfall" else ["city", "season"]
        g = sub.groupby(keys)[col]
        q1, q3 = g.transform(lambda s: s.quantile(.25)), g.transform(lambda s: s.quantile(.75))
        n = int(((sub[col] < q1 - 1.5 * (q3 - q1)) | (sub[col] > q3 + 1.5 * (q3 - q1))).sum())
        out_total += n
        log_lines.append(f"Outlier investigation - {col}: {n} rows beyond 1.5xIQR (retained)")
    df["rain_tomorrow"] = df["rain_tomorrow"].astype("Int64")
    df = df.sort_values(["date", "city"]).reset_index(drop=True)
    log_lines.append(f"Rows before: {n0}, after: {len(df)}")
    return df, log_lines


def main() -> None:
    cleaned, lines = clean(load_raw())
    cleaned.to_csv(CLEANED, index=False)
    (REPORTS / "cleaning_log.txt").write_text("\n".join(lines), encoding="utf-8")
    for line in lines:
        log.info(line)
    log.info("Saved %s", CLEANED)


if __name__ == "__main__":
    main()
