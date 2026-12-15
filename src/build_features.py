"""Step 1: Build feature tables by joining Open-Meteo archived forecasts (+7h HKT) onto SQ4 splits."""

# 1. Imports
import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

WEATHER_RENAME = {
    "temperature_2m (°C)": "fcst_temp_c",
    "relative_humidity_2m (%)": "fcst_rh_pct",
    "cloud_cover (%)": "fcst_cloud_cover",
    "cloud_cover_low (%)": "fcst_cloud_cover_low",
    "cloud_cover_mid (%)": "fcst_cloud_cover_mid",
    "cloud_cover_high (%)": "fcst_cloud_cover_high",
    "shortwave_radiation (W/m²)": "fcst_shortwave_radiation",
    "direct_radiation (W/m²)": "fcst_direct_radiation",
    "diffuse_radiation (W/m²)": "fcst_diffuse_radiation",
    "direct_normal_irradiance (W/m²)": "fcst_dni",
    "precipitation (mm)": "fcst_precipitation",
    "wind_speed_10m (km/h)": "fcst_wind_speed",
    "surface_pressure (hPa)": "fcst_surface_pressure",
}

LAG_FEATURES = [
    "lag_energy_00h",
    "lag_energy_01h",
    "lag_energy_02h",
    "lag_energy_03h",
    "lag_energy_06h",
    "lag_energy_12h",
    "lag_energy_24h",
    "lag_energy_48h",
]

ORIGIN_FEATURES = [
    "origin_temp_c",
    "origin_rh_pct",
    "origin_slp_hpa",
    "origin_wind_ms",
    "origin_wind_u",
    "origin_wind_v",
    "origin_rain_mm",
    "origin_clearsky_ghi",
    "origin_solar_elev",
]

TARGET_TIME_FEATURES = [
    "target_clearsky_ghi",
    "target_solar_elev",
    "target_is_daylight",
    "target_sun_up_any",
    "target_hour",
    "target_doy_sin",
    "target_doy_cos",
    "target_hod_sin",
    "target_hod_cos",
]

FCST_FEATURES = list(WEATHER_RENAME.values())
NO_WEATHER_FEATURES = ["forecast_horizon_h"] + LAG_FEATURES + ORIGIN_FEATURES + TARGET_TIME_FEATURES
WEATHER_ONLY_FEATURES = ["forecast_horizon_h"] + TARGET_TIME_FEATURES + FCST_FEATURES
ALL_FEATURES = NO_WEATHER_FEATURES + FCST_FEATURES


# 2. Load data
print("Step 2: Loading raw parquet splits and Open-Meteo CSV...")
splits = {
    "train": pd.read_parquet(RAW_DIR / "train_model_ready.parquet"),
    "val": pd.read_parquet(RAW_DIR / "val_model_ready.parquet"),
    "test_normal": pd.read_parquet(RAW_DIR / "test_normal_model_ready.parquet"),
    "test_outage": pd.read_parquet(RAW_DIR / "test_outage_model_ready.parquet"),
}
weather_raw = pd.read_csv(RAW_DIR / "open-meteo-22.39N114.22E151m.csv", skiprows=3, encoding="utf-8")
for name, df in splits.items():
    print(f"  {name}: {len(df):,} rows, {len(df.columns)} columns")
print(f"  open-meteo: {len(weather_raw):,} hourly rows")


# 3. Rename Open-Meteo columns and shift UTC to Hong Kong time (+7h)
print("Step 3: Renaming Open-Meteo columns and shifting UTC time by +7h...")
weather = weather_raw.rename(columns=WEATHER_RENAME).copy()
weather_utc = pd.to_datetime(weather["time"])
weather["target_timestamp"] = (weather_utc + pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%d %H:%M:%S")
weather_plus8 = weather.copy()
weather_plus8["target_timestamp"] = (weather_utc + pd.Timedelta(hours=8)).dt.strftime("%Y-%m-%d %H:%M:%S")
weather = weather.loc[:, ["target_timestamp"] + FCST_FEATURES].copy()


# 4. Sanity check: +7h vs +8h correlation between fcst_shortwave_radiation and mean target_energy_kwh by hour
print("Step 4: Checking +7h vs +8h time-alignment correlation on train...")
train_df = splits["train"]
for label, w_df in [("+7h (used)", weather), ("+8h (comparison)", weather_plus8)]:
    merged_check = train_df.merge(
        w_df.loc[:, ["target_timestamp", "fcst_shortwave_radiation"]],
        on="target_timestamp",
        how="inner",
    )
    daylight_mask = merged_check["target_is_daylight"] == 1
    by_hour_daylight = (
        merged_check.loc[daylight_mask, ["target_timestamp", "fcst_shortwave_radiation", "target_energy_kwh"]]
        .groupby("target_timestamp", as_index=False)
        .mean()
    )
    by_hour_all = (
        merged_check.loc[:, ["target_timestamp", "fcst_shortwave_radiation", "target_energy_kwh"]]
        .groupby("target_timestamp", as_index=False)
        .mean()
    )
    corr_day = by_hour_daylight["fcst_shortwave_radiation"].corr(by_hour_daylight["target_energy_kwh"])
    corr_all = by_hour_all["fcst_shortwave_radiation"].corr(by_hour_all["target_energy_kwh"])
    print(f"  {label}: daylight hourly corr = {corr_day:.4f}, all-hours hourly corr = {corr_all:.4f}")


# 5. Join weather onto each split by target_timestamp and drop edge rows with no weather
print("Step 5: Joining weather onto splits and dropping rows without weather...")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
processed_splits = {}
total_dropped = 0
for name, df in splits.items():
    joined = df.merge(weather, on="target_timestamp", how="left")
    has_weather = joined["fcst_shortwave_radiation"].notna()
    dropped = int((~has_weather).sum())
    total_dropped += dropped
    clean_df = joined.loc[has_weather].copy()
    processed_splits[name] = clean_df
    print(f"  {name}: kept {len(clean_df):,} rows (dropped {dropped} edge rows without weather)")
print(f"  Total dropped rows without weather: {total_dropped}")


# 6. Verify 40 features and save processed parquet files
print("Step 6: Verifying 40 features and saving to data/processed/...")
assert len(ALL_FEATURES) == 40, f"Expected 40 features, got {len(ALL_FEATURES)}"
assert "origin_mean_power_w" not in ALL_FEATURES, "origin_mean_power_w must not be used"
assert "target_energy_kwh" not in ALL_FEATURES, "target_energy_kwh must not be a feature"

for name, df in processed_splits.items():
    missing_cols = [col for col in ALL_FEATURES if col not in df.columns]
    assert not missing_cols, f"Missing columns in {name}: {missing_cols}"
    out_path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"  Saved {out_path} ({len(df):,} rows)")

feature_meta = {
    "all_features": ALL_FEATURES,
    "no_weather_features": NO_WEATHER_FEATURES,
    "weather_only_features": WEATHER_ONLY_FEATURES,
    "fcst_features": FCST_FEATURES,
}
with open(PROCESSED_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
    json.dump(feature_meta, f, indent=2)
print("  Saved data/processed/feature_columns.json")
print("Done building features.")

