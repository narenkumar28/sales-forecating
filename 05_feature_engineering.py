"""Stage 5 - feature engineering (lags, rolling means, cyclical calendar encodings)."""
from common import FEATURES, REPORTS, get_logger, load_cleaned
from features import TARGET_CLASS, TARGET_REG, build_features, feature_columns

log = get_logger("features")


def main() -> None:
    feats = build_features(load_cleaned())
    cols = feature_columns(feats)
    feats.to_csv(FEATURES, index=False)
    complete = feats.dropna(subset=cols + [TARGET_CLASS, TARGET_REG])
    lines = [f"Feature rows: {len(feats)}; usable for training (complete features + targets): {len(complete)}",
             f"Rows dropped because early-history lags are unavailable or the target is unknown: {len(feats) - len(complete)}",
             f"Number of input features: {len(cols)}", "Features: " + ", ".join(cols),
             f"Targets: {TARGET_CLASS} (classification), {TARGET_REG} (regression, next-day temperature)",
             "Leakage control: lags/rolling windows use only today and earlier; targets are next-day labels, excluded from inputs."]
    (REPORTS / "feature_engineering.txt").write_text("\n".join(lines), encoding="utf-8")
    for line in lines[:4]:
        log.info(line)
    log.info("Saved %s", FEATURES)


if __name__ == "__main__":
    main()
