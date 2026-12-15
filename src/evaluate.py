"""Step 3: Evaluate weather, weather_only, and no_weather models with XGBoost quantile intervals."""

# 1. Imports
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor


PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
WEATHER_ONLY_DIR = MODELS_DIR / "weather_only"
RESULTS_DIR = Path("results")
TARGET_COL = "target_energy_kwh"


def compute_metrics(y_true, y_pred, lower, upper, daylight_mask):
    """Compute regression and optional quantile-interval metrics."""
    r2_all = float(r2_score(y_true, y_pred))
    mae_all = float(mean_absolute_error(y_true, y_pred))
    rmse_all = float(root_mean_squared_error(y_true, y_pred))
    if lower is not None and upper is not None:
        covered = (y_true >= lower) & (y_true <= upper)
        widths = upper - lower
        coverage = float(np.mean(covered))
        mean_width = float(np.mean(widths))
        if np.any(daylight_mask):
            coverage_daylight = float(np.mean(covered[daylight_mask]))
            mean_width_daylight = float(np.mean(widths[daylight_mask]))
        else:
            coverage_daylight = None
            mean_width_daylight = None
    else:
        coverage = None
        mean_width = None
        coverage_daylight = None
        mean_width_daylight = None

    if np.any(daylight_mask):
        r2_daylight = float(r2_score(y_true[daylight_mask], y_pred[daylight_mask]))
        mae_daylight = float(mean_absolute_error(y_true[daylight_mask], y_pred[daylight_mask]))
    else:
        r2_daylight = None
        mae_daylight = None

    return {
        "n": int(len(y_true)),
        "r2": r2_all,
        "r2_daylight": r2_daylight,
        "mae": mae_all,
        "mae_daylight": mae_daylight,
        "rmse": rmse_all,
        "interval_coverage": coverage,
        "mean_interval_width": mean_width,
        "interval_coverage_daylight": coverage_daylight,
        "mean_interval_width_daylight": mean_width_daylight,
    }


def evaluate_split(df, mask_col, feature_cols, model_dir, model_prefix, has_intervals=True):
    """Run all 48 horizon models on a split and return overall + per-horizon metrics."""
    eval_df = df.loc[df[mask_col] == 1].copy()
    per_horizon = []
    all_y = []
    all_pred = []
    all_lower = []
    all_upper = []
    all_daylight = []

    for horizon in range(1, 49):
        h_mask = eval_df["forecast_horizon_h"] == horizon
        if not h_mask.any():
            continue
        X_h = eval_df.loc[h_mask, feature_cols]
        y_h = eval_df.loc[h_mask, TARGET_COL].to_numpy()
        day_h = (eval_df.loc[h_mask, "target_is_daylight"] == 1).to_numpy()

        model = XGBRegressor()
        model.load_model(model_dir / f"{model_prefix}_h{horizon:02d}.json")
        pred_h = np.maximum(0.0, model.predict(X_h))

        if has_intervals:
            lower_model = XGBRegressor()
            lower_model.load_model(model_dir / f"{model_prefix}_lower_h{horizon:02d}.json")
            upper_model = XGBRegressor()
            upper_model.load_model(model_dir / f"{model_prefix}_upper_h{horizon:02d}.json")

            lower_h = np.maximum(0.0, lower_model.predict(X_h))
            upper_h = np.maximum(0.0, upper_model.predict(X_h))
            lower_h = np.minimum(lower_h, pred_h)
            upper_h = np.maximum(upper_h, pred_h)
            all_lower.append(lower_h)
            all_upper.append(upper_h)
        else:
            lower_h = None
            upper_h = None

        row_metrics = compute_metrics(y_h, pred_h, lower_h, upper_h, day_h)
        row_metrics["horizon"] = horizon
        per_horizon.append(row_metrics)

        all_y.append(y_h)
        all_pred.append(pred_h)
        all_daylight.append(day_h)

    overall = compute_metrics(
        np.concatenate(all_y),
        np.concatenate(all_pred),
        np.concatenate(all_lower) if has_intervals else None,
        np.concatenate(all_upper) if has_intervals else None,
        np.concatenate(all_daylight),
    )
    return {"overall": overall, "by_horizon": per_horizon}


# 2. Load data and feature definitions
print("Step 2: Loading processed evaluation splits and feature definitions...")
val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
test_normal_df = pd.read_parquet(PROCESSED_DIR / "test_normal.parquet")
test_outage_df = pd.read_parquet(PROCESSED_DIR / "test_outage.parquet")

with open(PROCESSED_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
    feature_meta = json.load(f)

all_features = feature_meta["all_features"]
weather_only_features = feature_meta["weather_only_features"]
no_weather_features = feature_meta["no_weather_features"]


# 3. Evaluate weather, weather_only, and no_weather on validation and normal test
print("Step 3: Evaluating weather, weather_only, and no_weather on val and test...")
metrics = {
    "interval_method": "xgboost_quantile_5_95",
    "val_weather": evaluate_split(val_df, "mask_val_eval", all_features, MODELS_DIR, "xgb_weather", True),
    "test_weather": evaluate_split(test_normal_df, "mask_test_eval_normal", all_features, MODELS_DIR, "xgb_weather", True),
    "val_weather_only": evaluate_split(
        val_df, "mask_val_eval", weather_only_features, WEATHER_ONLY_DIR, "xgb_weather_only", True
    ),
    "test_weather_only": evaluate_split(
        test_normal_df, "mask_test_eval_normal", weather_only_features, WEATHER_ONLY_DIR, "xgb_weather_only", True
    ),
    "val_no_weather": evaluate_split(
        val_df, "mask_val_eval", no_weather_features, MODELS_DIR, "xgb_no_weather", False
    ),
    "test_no_weather": evaluate_split(
        test_normal_df, "mask_test_eval_normal", no_weather_features, MODELS_DIR, "xgb_no_weather", False
    ),
}


# 4. Evaluate September 2023 outage test separately for weather and weather_only
print("Step 4: Evaluating outage split separately for weather and weather_only...")
metrics["test_outage_weather"] = evaluate_split(
    test_outage_df, "mask_test_eval_outage", all_features, MODELS_DIR, "xgb_weather", True
)
metrics["test_outage_weather_only"] = evaluate_split(
    test_outage_df, "mask_test_eval_outage", weather_only_features, WEATHER_ONLY_DIR, "xgb_weather_only", True
)


# 5. Save metrics to results/metrics.json
print("Step 5: Saving results to results/metrics.json...")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)


# 6. Print short summary table (overall + horizons 1, 6, 24, 48)
print("\nStep 6: Summary Table (val / test overall & horizons 1, 6, 24, 48):")
header = (
    f"{'Split / Model':22s} | {'R2':>6s} | {'DayR2':>6s} | {'MAE':>5s} | "
    f"{'h1 R2/Cov/W':>17s} | {'h6 R2/Cov/W':>17s} | {'h24 R2/Cov/W':>17s} | {'h48 R2/Cov/W':>17s}"
)
print(header)
print("-" * len(header))

for key in [
    "val_weather",
    "test_weather",
    "val_weather_only",
    "test_weather_only",
    "val_no_weather",
    "test_no_weather",
    "test_outage_weather",
    "test_outage_weather_only",
]:
    ov = metrics[key]["overall"]
    by_h = {row["horizon"]: row for row in metrics[key]["by_horizon"]}
    h_cells = []
    for h in (1, 6, 24, 48):
        row = by_h[h]
        if row["interval_coverage"] is not None:
            h_cells.append(f"{row['r2']:.3f}/{row['interval_coverage']:.2f}/{row['mean_interval_width']:.2f}")
        else:
            h_cells.append(f"{row['r2']:.3f}/  - /   -")
    print(
        f"{key:22s} | {ov['r2']:6.4f} | {ov['r2_daylight']:6.4f} | {ov['mae']:5.3f} | "
        f"{h_cells[0]:>17s} | {h_cells[1]:>17s} | {h_cells[2]:>17s} | {h_cells[3]:>17s}"
    )

print("\nTest Daylight Coverage & Mean Width at horizons 1, 6, 24, 48:")
for key in ["test_weather", "test_weather_only"]:
    ov = metrics[key]["overall"]
    by_h = {row["horizon"]: row for row in metrics[key]["by_horizon"]}
    parts = [
        f"h{h}: {by_h[h]['interval_coverage_daylight']:.3f} (W={by_h[h]['mean_interval_width_daylight']:.2f})"
        for h in (1, 6, 24, 48)
    ]
    print(
        f"  {key:18s} | overall={ov['interval_coverage_daylight']:.3f} (W={ov['mean_interval_width_daylight']:.2f}) | "
        + " | ".join(parts)
    )

print("Done evaluating models.")
