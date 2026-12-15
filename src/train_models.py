"""Step 2: Train 48 horizon-specific XGBoost models (weather, weather_only, no_weather) and solar lookup."""

# 1. Imports
import json
from pathlib import Path
import pandas as pd
from xgboost import XGBRegressor


PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
WEATHER_ONLY_DIR = MODELS_DIR / "weather_only"
TARGET_COL = "target_energy_kwh"


def train_point_model(X_train, y_train, out_path):
    """Train and save a squared-error XGBoost point regressor."""
    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    model.save_model(out_path)


def train_quantile_model(X_train, y_train, alpha, out_path):
    """Train and save an XGBoost quantile regressor for a given alpha."""
    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=200,
        max_depth=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    model.save_model(out_path)


# 2. Load data
print("Step 2: Loading processed training dataset and feature definitions...")
train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
with open(PROCESSED_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
    feature_meta = json.load(f)

all_features = feature_meta["all_features"]
weather_only_features = feature_meta["weather_only_features"]
no_weather_features = feature_meta["no_weather_features"]
print(f"  train rows: {len(train_df):,}")
print(
    f"  features -> weather: {len(all_features)}, "
    f"weather_only: {len(weather_only_features)}, no_weather: {len(no_weather_features)}"
)


# 3. Build and save solar geometry lookup table from training data
print("Step 3: Building solar lookup table (doy x hour) in models/solar_lookup.csv...")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
WEATHER_ONLY_DIR.mkdir(parents=True, exist_ok=True)

train_ready_mask = train_df["mask_train_ready"] == 1
lookup_source = train_df.loc[
    train_ready_mask,
    ["target_timestamp", "target_clearsky_ghi", "target_solar_elev", "target_is_daylight", "target_sun_up_any"],
].copy()
target_dt = pd.to_datetime(lookup_source["target_timestamp"])
lookup_source["doy"] = target_dt.dt.dayofyear
lookup_source["hour"] = target_dt.dt.hour
solar_lookup = (
    lookup_source.loc[
        :,
        ["doy", "hour", "target_clearsky_ghi", "target_solar_elev", "target_is_daylight", "target_sun_up_any"],
    ]
    .groupby(["doy", "hour"], as_index=False)
    .mean()
)
solar_lookup["target_is_daylight"] = solar_lookup["target_is_daylight"].round()
solar_lookup["target_sun_up_any"] = solar_lookup["target_sun_up_any"].round()
solar_lookup.to_csv(MODELS_DIR / "solar_lookup.csv", index=False)
print(f"  Saved models/solar_lookup.csv ({len(solar_lookup):,} doy-hour rows)")


# 4. Train 48 weather models (point + 0.05/0.95 quantile regressors)
print("Step 4: Training 48 weather model triplets (point, q05 lower, q95 upper)...")
for horizon in range(1, 49):
    h_mask = train_ready_mask & (train_df["forecast_horizon_h"] == horizon)
    X_train = train_df.loc[h_mask, all_features]
    y_train = train_df.loc[h_mask, TARGET_COL]

    train_point_model(X_train, y_train, MODELS_DIR / f"xgb_weather_h{horizon:02d}.json")
    train_quantile_model(X_train, y_train, 0.05, MODELS_DIR / f"xgb_weather_lower_h{horizon:02d}.json")
    train_quantile_model(X_train, y_train, 0.95, MODELS_DIR / f"xgb_weather_upper_h{horizon:02d}.json")

    if horizon in (1, 12, 24, 36, 48):
        print(f"  weather horizon {horizon:02d}h trained (n={len(X_train):,})")


# 5. Train 48 weather_only models (point + 0.05/0.95 quantile regressors)
print("Step 5: Training 48 weather_only model triplets in models/weather_only/...")
for horizon in range(1, 49):
    h_mask = train_ready_mask & (train_df["forecast_horizon_h"] == horizon)
    X_train_wo = train_df.loc[h_mask, weather_only_features]
    y_train = train_df.loc[h_mask, TARGET_COL]

    train_point_model(X_train_wo, y_train, WEATHER_ONLY_DIR / f"xgb_weather_only_h{horizon:02d}.json")
    train_quantile_model(X_train_wo, y_train, 0.05, WEATHER_ONLY_DIR / f"xgb_weather_only_lower_h{horizon:02d}.json")
    train_quantile_model(X_train_wo, y_train, 0.95, WEATHER_ONLY_DIR / f"xgb_weather_only_upper_h{horizon:02d}.json")

    if horizon in (1, 24, 48):
        print(f"  weather_only horizon {horizon:02d}h trained (n={len(X_train_wo):,})")


# 6. Train 48 no_weather point models (no intervals)
print("Step 6: Training 48 no_weather point-forecast models...")
for horizon in range(1, 49):
    h_mask = train_ready_mask & (train_df["forecast_horizon_h"] == horizon)
    X_train_nw = train_df.loc[h_mask, no_weather_features]
    y_train = train_df.loc[h_mask, TARGET_COL]

    train_point_model(X_train_nw, y_train, MODELS_DIR / f"xgb_no_weather_h{horizon:02d}.json")

    if horizon in (1, 24, 48):
        print(f"  no_weather horizon {horizon:02d}h trained (n={len(X_train_nw):,})")


print("Done training all model sets.")
