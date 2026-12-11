"""Stage 4 - visualisations saved to graphs/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from common import GRAPHS, NUMERIC, SEASONS, get_logger, load_cleaned

log = get_logger("visualization")
sns.set_theme(style="whitegrid")


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(GRAPHS / name, dpi=130)
    plt.close(fig)
    log.info("Saved graphs/%s", name)


def main() -> None:
    df = load_cleaned()
    df["year"] = df.date.dt.year
    monthly = df.set_index("date").groupby("city").resample("MS")[NUMERIC].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly, x="date", y="temperature", hue="city", ax=ax)
    ax.set(title="Monthly mean temperature by city", xlabel="Date", ylabel="Temperature (°C)")
    save(fig, "temperature_trends.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.histplot(df[df.rainfall > 1].rainfall, bins=40, ax=axes[0]).set(title="Rainy-day rainfall (>1 mm)", xlabel="Rainfall (mm)")
    sns.barplot(data=df, x="month", y="rainfall", hue="city", errorbar=None, ax=axes[1]).set(title="Mean daily rainfall by month", xlabel="Month", ylabel="mm")
    sns.barplot(data=df, x="city", y="rain_today", order=sorted(df.city.unique()), errorbar=None, ax=axes[2]).set(title="Share of rainy days", ylabel="Proportion")
    save(fig, "rainfall_analysis.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly, x="date", y="humidity", hue="city", ax=ax)
    ax.set(title="Monthly mean humidity by city", xlabel="Date", ylabel="Humidity (%)")
    save(fig, "humidity_trends.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df, x="city", y="wind_speed", ax=axes[0]).set(title="Wind speed by city", ylabel="km/h")
    sns.lineplot(data=monthly, x="date", y="wind_speed", hue="city", ax=axes[1]).set(title="Monthly mean wind speed", ylabel="km/h")
    save(fig, "wind_speed_analysis.png")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(df[NUMERIC + ["rain_today"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap")
    save(fig, "correlation_heatmap.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col in zip(axes.ravel(), ["temperature", "humidity", "rainfall", "pressure"]):
        sns.boxplot(data=df, x="season", y=col, order=SEASONS, ax=ax)
        ax.set(title=f"{col} by season", xlabel="")
        ax.tick_params(axis="x", rotation=15)
    save(fig, "seasonal_analysis.png")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), NUMERIC):
        sns.boxplot(data=df, y=col, x="city", ax=ax)
        ax.set(title=f"Outlier view: {col}", xlabel="")
    save(fig, "outlier_analysis.png")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), NUMERIC):
        sns.histplot(data=df, x=col, kde=True, ax=ax).set(title=f"Distribution: {col}")
    save(fig, "distributions.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    ch = df[df.city == "Chennai"]
    ax.plot(ch.date, ch.temperature, lw=.5, label="Daily", alpha=.6)
    ax.plot(ch.date, ch.temperature.rolling(30).mean(), lw=2, label="30-day mean")
    ax.set(title="Chennai daily temperature (observed)", xlabel="Date", ylabel="°C")
    ax.legend()
    save(fig, "timeseries_chennai_temperature.png")

    log.info("All visualisations generated")


if __name__ == "__main__":
    main()
