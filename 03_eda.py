"""Stage 3 - exploratory data analysis (numeric summaries; plots are in 04_visualization.py)."""
import pandas as pd

from common import NUMERIC, REPORTS, get_logger, load_cleaned

log = get_logger("eda")


def main() -> None:
    df = load_cleaned()
    df["year"] = df.date.dt.year
    out = []
    out.append("== Summary by city ==\n" + df.groupby("city")[NUMERIC].mean().round(2).to_string())
    out.append("== Summary by season ==\n" + df.groupby("season")[NUMERIC + ["rain_today"]].mean().round(2).to_string())
    monthly = df.groupby("month")[NUMERIC + ["rain_today"]].mean().round(2)
    out.append("== Monthly means ==\n" + monthly.to_string())
    yearly = df.groupby("year")[NUMERIC + ["rain_today"]].mean().round(2)
    out.append("== Yearly means ==\n" + yearly.to_string())
    corr = df[NUMERIC + ["rain_today"]].corr().round(3)
    out.append("== Correlation matrix ==\n" + corr.to_string())
    miss = df.isna().sum()
    out.append("== Missing data pattern ==\n" + miss[miss > 0].to_string() +
               f"\n(dates affected: {sorted(df[df.rain_tomorrow.isna()].date.dt.date.astype(str).unique())})")
    # Observations computed from data
    rain_rate = df.groupby("city").rain_today.mean().round(3)
    rain_by_season = df.groupby("season").rain_today.mean().round(3)
    # persistence of rain: P(rain tomorrow | rain today)
    d = df.dropna(subset=["rain_tomorrow"])
    p_rr = d[d.rain_today == 1].rain_tomorrow.astype(int).mean()
    p_dr = d[d.rain_today == 0].rain_tomorrow.astype(int).mean()
    top = corr["rain_today"].drop("rain_today").abs().sort_values(ascending=False)
    obs = [
        f"Rain-day rate by city: {rain_rate.to_dict()}",
        f"Rain-day rate by season: {rain_by_season.to_dict()}",
        f"P(rain tomorrow | rain today) = {p_rr:.3f} vs P(rain tomorrow | dry today) = {p_dr:.3f}",
        f"Strongest correlates of rain_today: {top.head(3).round(3).to_dict()}",
        f"Rainfall is zero-inflated: {(df.rainfall == 0).mean():.1%} of days have exactly 0 mm; max {df.rainfall.max()} mm.",
    ]
    out.append("== Key observations ==\n" + "\n".join("- " + o for o in obs))
    text = "\n\n".join(out)
    (REPORTS / "eda_summary.txt").write_text(text, encoding="utf-8")
    monthly.to_csv(REPORTS / "eda_monthly_means.csv")
    corr.to_csv(REPORTS / "eda_correlations.csv")
    for o in obs:
        log.info(o)
    log.info("Saved EDA summary to %s", REPORTS)


if __name__ == "__main__":
    main()
