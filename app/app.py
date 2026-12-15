"""SQ4 Solar Forecasting Streamlit App (HKT local time)."""

# 1. Imports
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor


PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
WEATHER_ONLY_DIR = MODELS_DIR / "weather_only"
RESULTS_DIR = Path("results")

SQ4_LAT = 22.390158
SQ4_LON = 114.2236
TARGET_COL = "target_energy_kwh"
INTERVAL_NOTE = "90% interval from XGBoost quantile regression (5th to 95th percentile)"

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
LIVE_API_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
]
LIVE_RENAME = {
    "temperature_2m": "fcst_temp_c",
    "relative_humidity_2m": "fcst_rh_pct",
    "cloud_cover": "fcst_cloud_cover",
    "cloud_cover_low": "fcst_cloud_cover_low",
    "cloud_cover_mid": "fcst_cloud_cover_mid",
    "cloud_cover_high": "fcst_cloud_cover_high",
    "shortwave_radiation": "fcst_shortwave_radiation",
    "direct_radiation": "fcst_direct_radiation",
    "diffuse_radiation": "fcst_diffuse_radiation",
    "direct_normal_irradiance": "fcst_dni",
    "precipitation": "fcst_precipitation",
    "wind_speed_10m": "fcst_wind_speed",
    "surface_pressure": "fcst_surface_pressure",
}


# 2. Cached data and model loaders
@st.cache_data
def load_metrics():
    with open(RESULTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_feature_meta():
    with open(PROCESSED_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_solar_lookup():
    return pd.read_csv(MODELS_DIR / "solar_lookup.csv")


@st.cache_data
def load_split(split_name):
    return pd.read_parquet(PROCESSED_DIR / f"{split_name}.parquet")


@st.cache_resource
def load_xgb_triplet(model_dir_str, prefix):
    """Load point, 5th-percentile lower, and 95th-percentile upper models for horizons 1..48."""
    model_dir = Path(model_dir_str)
    point_models = {}
    lower_models = {}
    upper_models = {}
    for horizon in range(1, 49):
        m_p = XGBRegressor()
        m_p.load_model(model_dir / f"{prefix}_h{horizon:02d}.json")
        point_models[horizon] = m_p

        m_l = XGBRegressor()
        m_l.load_model(model_dir / f"{prefix}_lower_h{horizon:02d}.json")
        lower_models[horizon] = m_l

        m_u = XGBRegressor()
        m_u.load_model(model_dir / f"{prefix}_upper_h{horizon:02d}.json")
        upper_models[horizon] = m_u
    return point_models, lower_models, upper_models


def predict_horizon_window(df_window, feature_cols, model_triplet):
    """Predict 1..48h energy and 5-95% quantile bounds for a selected origin window."""
    point_models, lower_models, upper_models = model_triplet
    rows = []
    for horizon in sorted(df_window["forecast_horizon_h"].unique()):
        h_int = int(horizon)
        h_mask = df_window["forecast_horizon_h"] == horizon
        sub = df_window.loc[h_mask].copy()
        X_sub = sub.loc[:, feature_cols]

        pred = float(np.maximum(0.0, point_models[h_int].predict(X_sub)).mean())
        lower = float(np.maximum(0.0, lower_models[h_int].predict(X_sub)).mean())
        upper = float(np.maximum(0.0, upper_models[h_int].predict(X_sub)).mean())
        lower = min(lower, pred)
        upper = max(upper, pred)

        actual = float(sub[TARGET_COL].mean()) if TARGET_COL in sub.columns else np.nan
        rows.append(
            {
                "forecast_horizon_h": h_int,
                "target_timestamp": str(sub["target_timestamp"].min()),
                "predicted_kwh": pred,
                "lower_90_kwh": lower,
                "upper_90_kwh": upper,
                "actual_kwh": actual,
                "fcst_shortwave_radiation": float(sub["fcst_shortwave_radiation"].mean()),
                "target_is_daylight": float(sub["target_is_daylight"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("forecast_horizon_h")


@st.cache_data(ttl=1800)
def fetch_live_open_meteo():
    """Fetch next 48h hourly weather forecast from Open-Meteo (UTC -> +7h HKT alignment)."""
    params = {
        "latitude": SQ4_LAT,
        "longitude": SQ4_LON,
        "hourly": ",".join(LIVE_API_VARS),
        "forecast_days": 3,
        "timezone": "GMT",
    }
    resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    hourly = pd.DataFrame(payload["hourly"]).rename(columns=LIVE_RENAME)
    hourly["target_dt"] = pd.to_datetime(hourly["time"]) + pd.Timedelta(hours=7)
    hourly["target_timestamp"] = hourly["target_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return hourly


# 3. Page definitions
def page_overview():
    st.title("SQ4 Rooftop Solar Forecasting (Hong Kong)")
    st.write(
        "Hourly photovoltaic energy forecasting (kWh) for station **SQ4** in Hong Kong, "
        "predicting **1 to 48 hours ahead** with **90% quantile prediction intervals**. "
        "All timestamps are shown in **Hong Kong local time (HKT)**."
    )

    metrics = load_metrics()
    test_ov = metrics["test_weather"]["overall"]
    val_ov = metrics["val_weather"]["overall"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test R² (All Hours)", f"{test_ov['r2']:.3f}")
    col2.metric("Test R² (Daylight)", f"{test_ov['r2_daylight']:.3f}")
    col3.metric("Test MAE", f"{test_ov['mae']:.2f} kWh")
    col4.metric("90% Interval Coverage (Daylight)", f"{test_ov['interval_coverage_daylight'] * 100:.1f}%")
    col4.caption(f"{test_ov['interval_coverage'] * 100:.1f}% all hours, includes night")
    st.caption(INTERVAL_NOTE)

    st.subheader("Dataset & Model Sets")
    st.write(
        "- **Station**: Hong Kong rooftop PV, station SQ4 (22.39°N, 114.22°E, 151 m).\n"
        "- **Structure**: One row per forecast origin hour × horizon (`1..48` hours ahead).\n"
        "- **Three Model Sets**: `weather` (40 features: lags + origin + calendar + forecast weather), "
        "`weather_only` (23 features: horizon + calendar + forecast weather, used for Live Forecast), "
        "and `no_weather` (27 features: point forecast only, no future weather).\n"
        "- **Time alignment**: Open-Meteo UTC timestamps are shifted by **+7 hours** (not +8) because radiation is "
        "labelled at the end of the hour (`+7h` daylight hourly correlation `0.8632` vs `+8h` `0.7650`)."
    )

    st.subheader("Chronological Splits")
    split_rows = [
        {"Split": "Train", "Period (HKT)": "Jun 2021 – Dec 2022", "Mask Column": "mask_train_ready", "Eval Rows": "659,675", "Purpose": "Fit XGBoost point & quantile models"},
        {"Split": "Validation", "Period (HKT)": "Jan 2023 – Jun 2023", "Mask Column": "mask_val_eval", "Eval Rows": f"{val_ov['n']:,}", "Purpose": "Model validation"},
        {"Split": "Test (Normal)", "Period (HKT)": "Jul 2023 – Dec 2023", "Mask Column": "mask_test_eval_normal", "Eval Rows": f"{test_ov['n']:,}", "Purpose": "Fair out-of-sample evaluation"},
        {"Split": "Test (Outage)", "Period (HKT)": "Sep 2023 outage window", "Mask Column": "mask_test_eval_outage", "Eval Rows": f"{metrics['test_outage_weather']['overall']['n']:,}", "Purpose": "Separate stress test"},
    ]
    st.table(pd.DataFrame(split_rows))

    st.subheader("Pipeline Diagram")
    st.code(
        "data/raw/*.parquet + Open-Meteo CSV (UTC)\n"
        "   │\n"
        "   ▼  [src/build_features.py]  (+7h HKT alignment, join on target_timestamp, 40 features)\n"
        "data/processed/*.parquet\n"
        "   │\n"
        "   ▼  [src/train_models.py]    (weather + weather_only point/q05/q95 + no_weather point + solar_lookup)\n"
        "models/ + models/weather_only/\n"
        "   │\n"
        "   ▼  [src/evaluate.py]        (val, test, test_outage metrics & daylight R²)\n"
        "results/metrics.json  ──▶  [app/app.py]  (Streamlit dashboard + Live Forecast)",
        language="text",
    )


def page_live_forecast():
    st.title("Live 48h Solar Forecast (Open-Meteo)")
    st.info(
        "Live forecasts are real fixed-lead forecasts; the models were trained on archived forecasts, "
        "so live accuracy is likely lower than the test scores. No live generation feed exists, so live results cannot be scored yet."
    )

    try:
        weather_live = fetch_live_open_meteo()
    except Exception as exc:
        st.error(f"Could not fetch live forecast from Open-Meteo API: {exc}")
        return

    now_hkt = pd.Timestamp.now(tz="Asia/Hong_Kong").tz_localize(None)
    now_hour_hkt = now_hkt.floor("h")
    weather_live["forecast_horizon_h"] = (
        (weather_live["target_dt"] - now_hour_hkt).dt.total_seconds() / 3600.0
    ).round().astype(int)
    future_mask = (weather_live["forecast_horizon_h"] >= 1) & (weather_live["forecast_horizon_h"] <= 48)
    future_df = weather_live.loc[future_mask].sort_values("forecast_horizon_h").copy()

    if future_df.empty:
        st.warning("Open-Meteo returned no hourly rows in the next 1..48h HKT window.")
        return

    solar_lookup = load_solar_lookup()
    future_df["doy"] = future_df["target_dt"].dt.dayofyear.clip(upper=365)
    future_df["hour"] = future_df["target_dt"].dt.hour
    future_df = future_df.merge(solar_lookup, on=["doy", "hour"], how="left")

    future_df["target_hour"] = future_df["hour"].astype(float)
    future_df["target_doy_sin"] = np.sin(2.0 * math.pi * future_df["doy"] / 365.25)
    future_df["target_doy_cos"] = np.cos(2.0 * math.pi * future_df["doy"] / 365.25)
    future_df["target_hod_sin"] = np.sin(2.0 * math.pi * future_df["hour"] / 24.0)
    future_df["target_hod_cos"] = np.cos(2.0 * math.pi * future_df["hour"] / 24.0)

    feature_meta = load_feature_meta()
    weather_only_cols = feature_meta["weather_only_features"]
    model_triplet = load_xgb_triplet(str(WEATHER_ONLY_DIR), "xgb_weather_only")

    fcst_df = predict_horizon_window(future_df, weather_only_cols, model_triplet)
    fcst_df["target_dt"] = pd.to_datetime(fcst_df["target_timestamp"])
    fcst_df["date_hkt"] = fcst_df["target_dt"].dt.date

    daily_totals = (
        fcst_df.loc[:, ["date_hkt", "predicted_kwh"]]
        .groupby("date_hkt", as_index=False)
        .sum()
    )
    daily_totals = daily_totals.rename(
        columns={
            "date_hkt": "Date (HKT)",
            "predicted_kwh": "Expected Total (kWh)",
        }
    )

    st.subheader("Daily Total Forecast (Point Forecast Sum, kWh)")
    st.table(daily_totals.round(2))
    st.caption(INTERVAL_NOTE)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(
        fcst_df["target_dt"],
        fcst_df["lower_90_kwh"],
        fcst_df["upper_90_kwh"],
        alpha=0.25,
        label="5–95% quantile band",
    )
    ax.plot(fcst_df["target_dt"], fcst_df["predicted_kwh"], label="Forecast (weather_only, kWh)", linewidth=2)
    ax.set_xlabel("Target Time (HKT)")
    ax.set_ylabel("Energy (kWh)")
    ax.set_title("Next 48h Live Solar Forecast (Hong Kong Time)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        fcst_df.loc[
            :,
            [
                "forecast_horizon_h",
                "target_timestamp",
                "predicted_kwh",
                "lower_90_kwh",
                "upper_90_kwh",
                "fcst_shortwave_radiation",
            ],
        ],
        width="stretch",
    )


def page_forecast_explorer():
    st.title("Forecast Explorer (Test Normal)")
    st.write("Pick a forecast origin date, hour (HKT), and model set to inspect the 48-hour forecast.")

    test_df = load_split("test_normal")
    eval_df = test_df.loc[test_df["mask_test_eval_normal"] == 1].copy()
    eval_df["origin_dt"] = pd.to_datetime(eval_df["issue_hour_start"])
    eval_df["origin_date"] = eval_df["origin_dt"].dt.date
    eval_df["origin_hour"] = eval_df["origin_dt"].dt.hour

    available_dates = sorted(eval_df["origin_date"].unique())
    col_d, col_h, col_m = st.columns(3)
    selected_date = col_d.selectbox("Origin Date (HKT)", available_dates, index=min(14, len(available_dates) - 1))

    hours_for_date = sorted(eval_df.loc[eval_df["origin_date"] == selected_date, "origin_hour"].unique())
    selected_hour = col_h.selectbox("Origin Hour (HKT)", hours_for_date)
    model_choice = col_m.selectbox("Model Set", ["weather", "weather_only"])

    window_mask = (eval_df["origin_date"] == selected_date) & (eval_df["origin_hour"] == selected_hour)
    window_df = eval_df.loc[window_mask].copy()

    feature_meta = load_feature_meta()
    if model_choice == "weather":
        feat_cols = feature_meta["all_features"]
        triplet = load_xgb_triplet(str(MODELS_DIR), "xgb_weather")
    else:
        feat_cols = feature_meta["weather_only_features"]
        triplet = load_xgb_triplet(str(WEATHER_ONLY_DIR), "xgb_weather_only")

    fcst_df = predict_horizon_window(window_df, feat_cols, triplet)
    fcst_df["target_dt"] = pd.to_datetime(fcst_df["target_timestamp"])

    mae_win = float(mean_absolute_error(fcst_df["actual_kwh"], fcst_df["predicted_kwh"]))
    rmse_win = float(root_mean_squared_error(fcst_df["actual_kwh"], fcst_df["predicted_kwh"]))
    cov_win = float(
        np.mean((fcst_df["actual_kwh"] >= fcst_df["lower_90_kwh"]) & (fcst_df["actual_kwh"] <= fcst_df["upper_90_kwh"]))
    )
    r2_win = float(r2_score(fcst_df["actual_kwh"], fcst_df["predicted_kwh"])) if fcst_df["actual_kwh"].std() > 0 else np.nan

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Window R²", f"{r2_win:.3f}" if not np.isnan(r2_win) else "N/A")
    m2.metric("Window MAE", f"{mae_win:.2f} kWh")
    m3.metric("Window RMSE", f"{rmse_win:.2f} kWh")
    m4.metric("90% Band Coverage", f"{cov_win * 100:.1f}%")
    st.caption(INTERVAL_NOTE)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(
        fcst_df["target_dt"],
        fcst_df["lower_90_kwh"],
        fcst_df["upper_90_kwh"],
        alpha=0.25,
        label="5–95% quantile band",
    )
    ax.plot(fcst_df["target_dt"], fcst_df["predicted_kwh"], label=f"Predicted ({model_choice}, kWh)", linewidth=2)
    ax.plot(fcst_df["target_dt"], fcst_df["actual_kwh"], label="Actual (kWh)", linestyle="--", linewidth=1.8)
    ax.set_xlabel("Target Time (HKT)")
    ax.set_ylabel("Energy (kWh)")
    ax.set_title(f"48h Forecast ({model_choice}) from {selected_date} {selected_hour:02d}:00 HKT")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        fcst_df.loc[
            :,
            ["forecast_horizon_h", "target_timestamp", "predicted_kwh", "lower_90_kwh", "upper_90_kwh", "actual_kwh"],
        ],
        width="stretch",
    )


def page_model_performance():
    st.title("Model Performance by Horizon (Validation vs Test)")
    metrics = load_metrics()

    val_h = pd.DataFrame(metrics["val_weather"]["by_horizon"])
    test_h = pd.DataFrame(metrics["test_weather"]["by_horizon"])
    val_nw_h = pd.DataFrame(metrics["val_no_weather"]["by_horizon"])
    test_nw_h = pd.DataFrame(metrics["test_no_weather"]["by_horizon"])

    st.subheader("R² by Horizon: Validation vs Test (weather)")
    r2_df = pd.DataFrame(
        {
            "horizon": val_h["horizon"],
            "Val R² (All)": val_h["r2"],
            "Test R² (All)": test_h["r2"],
            "Val R² (Daylight)": val_h["r2_daylight"],
            "Test R² (Daylight)": test_h["r2_daylight"],
        }
    ).set_index("horizon")
    st.line_chart(r2_df)

    st.subheader("MAE (kWh) by Horizon: With vs Without Future Weather")
    mae_df = pd.DataFrame(
        {
            "horizon": val_h["horizon"],
            "Val weather": val_h["mae"],
            "Test weather": test_h["mae"],
            "Val no_weather": val_nw_h["mae"],
            "Test no_weather": test_nw_h["mae"],
        }
    ).set_index("horizon")
    st.line_chart(mae_df)

    st.subheader("90% Interval Coverage by Horizon (Validation vs Test, weather)")
    st.caption(INTERVAL_NOTE)
    cov_df = pd.DataFrame(
        {
            "horizon": val_h["horizon"],
            "Val Coverage (All)": val_h["interval_coverage"],
            "Test Coverage (All)": test_h["interval_coverage"],
            "Val Coverage (Daylight)": val_h["interval_coverage_daylight"],
            "Test Coverage (Daylight)": test_h["interval_coverage_daylight"],
            "Target (0.90)": 0.90,
        }
    ).set_index("horizon")
    st.line_chart(cov_df)

    st.subheader("Mean Interval Width by Horizon (Validation vs Test, weather)")
    width_df = pd.DataFrame(
        {
            "horizon": val_h["horizon"],
            "Val Width (All)": val_h["mean_interval_width"],
            "Test Width (All)": test_h["mean_interval_width"],
            "Val Width (Daylight)": val_h["mean_interval_width_daylight"],
            "Test Width (Daylight)": test_h["mean_interval_width_daylight"],
        }
    ).set_index("horizon")
    st.line_chart(width_df)


def page_outage_test():
    st.title("September 2023 Outage Test (Kept Separate)")
    st.info(
        "This September 2023 period was kept separate from the normal test set as a stress test; "
        "scores for both models are poor here."
    )

    metrics = load_metrics()
    out_w = metrics["test_outage_weather"]["overall"]
    out_wo = metrics["test_outage_weather_only"]["overall"]

    summary_rows = [
        {
            "Model": "weather",
            "R² (All)": round(out_w["r2"], 4),
            "R² (Daylight)": round(out_w["r2_daylight"], 4),
            "MAE (kWh)": round(out_w["mae"], 3),
            "RMSE (kWh)": round(out_w["rmse"], 3),
            "90% Coverage": round(out_w["interval_coverage"], 3),
            "Mean Width (kWh)": round(out_w["mean_interval_width"], 2),
        },
        {
            "Model": "weather_only",
            "R² (All)": round(out_wo["r2"], 4),
            "R² (Daylight)": round(out_wo["r2_daylight"], 4),
            "MAE (kWh)": round(out_wo["mae"], 3),
            "RMSE (kWh)": round(out_wo["rmse"], 3),
            "90% Coverage": round(out_wo["interval_coverage"], 3),
            "Mean Width (kWh)": round(out_wo["mean_interval_width"], 2),
        },
    ]
    st.table(pd.DataFrame(summary_rows))
    st.caption(INTERVAL_NOTE)

    out_df = load_split("test_outage")
    eval_out = out_df.loc[out_df["mask_test_eval_outage"] == 1].copy()
    origins = sorted(eval_out["issue_hour_start"].unique())
    c1, c2 = st.columns(2)
    selected_origin = c1.selectbox("Select Outage Origin Time (HKT)", origins)
    model_choice = c2.selectbox("Model Set", ["weather", "weather_only"], key="outage_model")

    win = eval_out.loc[eval_out["issue_hour_start"] == selected_origin].copy()
    feature_meta = load_feature_meta()
    if model_choice == "weather":
        feat_cols = feature_meta["all_features"]
        triplet = load_xgb_triplet(str(MODELS_DIR), "xgb_weather")
    else:
        feat_cols = feature_meta["weather_only_features"]
        triplet = load_xgb_triplet(str(WEATHER_ONLY_DIR), "xgb_weather_only")

    fcst_df = predict_horizon_window(win, feat_cols, triplet)
    fcst_df["target_dt"] = pd.to_datetime(fcst_df["target_timestamp"])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(
        fcst_df["target_dt"],
        fcst_df["lower_90_kwh"],
        fcst_df["upper_90_kwh"],
        alpha=0.25,
        label="5–95% quantile band",
    )
    ax.plot(fcst_df["target_dt"], fcst_df["predicted_kwh"], label=f"Predicted ({model_choice})", linewidth=2)
    ax.plot(fcst_df["target_dt"], fcst_df["actual_kwh"], label="Actual", linestyle="--", linewidth=1.8)
    ax.set_xlabel("Target Time (HKT)")
    ax.set_ylabel("Energy (kWh)")
    ax.set_title(f"Outage Window ({model_choice}) from {selected_origin} HKT")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    out_w_h = pd.DataFrame(metrics["test_outage_weather"]["by_horizon"])
    out_wo_h = pd.DataFrame(metrics["test_outage_weather_only"]["by_horizon"])
    mae_comp = pd.DataFrame(
        {
            "horizon": out_w_h["horizon"],
            "weather MAE": out_w_h["mae"],
            "weather_only MAE": out_wo_h["mae"],
        }
    ).set_index("horizon")
    st.subheader("Outage MAE by Horizon (kWh)")
    st.line_chart(mae_comp)


def page_model_comparison():
    st.title("Model Comparison: weather vs weather_only vs no_weather")
    metrics = load_metrics()
    split_choice = st.radio("Evaluation Split", ["test", "val"], horizontal=True)

    w_key = f"{split_choice}_weather"
    wo_key = f"{split_choice}_weather_only"
    nw_key = f"{split_choice}_no_weather"

    summary_rows = []
    for label, key in [
        ("weather (lags + forecast weather)", w_key),
        ("weather_only (forecast weather only)", wo_key),
        ("no_weather (lags only, point forecast)", nw_key),
    ]:
        ov = metrics[key]["overall"]
        summary_rows.append(
            {
                "Model": label,
                "R² (All)": round(ov["r2"], 4),
                "R² (Daylight)": round(ov["r2_daylight"], 4),
                "MAE (kWh)": round(ov["mae"], 3),
                "RMSE (kWh)": round(ov["rmse"], 3),
                "90% Coverage (All)": f"{ov['interval_coverage']:.3f}" if ov["interval_coverage"] is not None else "-",
                "90% Coverage (Daylight)": (
                    f"{ov['interval_coverage_daylight']:.3f}" if ov["interval_coverage_daylight"] is not None else "-"
                ),
                "Mean Width (All, kWh)": f"{ov['mean_interval_width']:.2f}" if ov["mean_interval_width"] is not None else "-",
                "Mean Width (Daylight, kWh)": (
                    f"{ov['mean_interval_width_daylight']:.2f}" if ov["mean_interval_width_daylight"] is not None else "-"
                ),
            }
        )
    st.table(pd.DataFrame(summary_rows))
    st.caption(INTERVAL_NOTE)

    w_h = pd.DataFrame(metrics[w_key]["by_horizon"])
    wo_h = pd.DataFrame(metrics[wo_key]["by_horizon"])
    nw_h = pd.DataFrame(metrics[nw_key]["by_horizon"])

    st.subheader("R² by Horizon (All Hours)")
    st.line_chart(
        pd.DataFrame(
            {
                "horizon": w_h["horizon"],
                "weather": w_h["r2"],
                "weather_only": wo_h["r2"],
                "no_weather": nw_h["r2"],
            }
        ).set_index("horizon")
    )

    st.subheader("Daylight R² by Horizon")
    st.line_chart(
        pd.DataFrame(
            {
                "horizon": w_h["horizon"],
                "weather": w_h["r2_daylight"],
                "weather_only": wo_h["r2_daylight"],
                "no_weather": nw_h["r2_daylight"],
            }
        ).set_index("horizon")
    )

    st.subheader("MAE (kWh) by Horizon")
    st.line_chart(
        pd.DataFrame(
            {
                "horizon": w_h["horizon"],
                "weather": w_h["mae"],
                "weather_only": wo_h["mae"],
                "no_weather": nw_h["mae"],
            }
        ).set_index("horizon")
    )

    st.subheader("90% Interval Coverage by Horizon (weather vs weather_only)")
    st.line_chart(
        pd.DataFrame(
            {
                "horizon": w_h["horizon"],
                "weather (All)": w_h["interval_coverage"],
                "weather_only (All)": wo_h["interval_coverage"],
                "weather (Daylight)": w_h["interval_coverage_daylight"],
                "weather_only (Daylight)": wo_h["interval_coverage_daylight"],
                "Target (0.90)": 0.90,
            }
        ).set_index("horizon")
    )

    st.subheader("Mean Interval Width (kWh) by Horizon (weather vs weather_only)")
    st.line_chart(
        pd.DataFrame(
            {
                "horizon": w_h["horizon"],
                "weather (All)": w_h["mean_interval_width"],
                "weather_only (All)": wo_h["mean_interval_width"],
                "weather (Daylight)": w_h["mean_interval_width_daylight"],
                "weather_only (Daylight)": wo_h["mean_interval_width_daylight"],
            }
        ).set_index("horizon")
    )


def page_about():
    st.title("About & Limitations")
    st.warning("Important Scientific Caveats")
    st.markdown(
        """
        - **Archived weather forecasts are stitched, not true 48h NWP runs**: Archived forecasts in the Open-Meteo historical dataset are stitched from the first hours of each weather-model run, so they look more accurate than a real 24–72h forecast. Live accuracy will be lower, and the flat R² across horizons (1h to 48h) is partly an artifact of using stitched short-lead weather.
        - **Report test numbers as the fair ones**: Validation (Jan–Jun 2023) was used during model development; normal test (Jul–Dec 2023) is the fair out-of-sample benchmark.
        - **Daylight-only R² is the more honest figure**: Nighttime hours always produce `0.0 kWh`, which inflates all-hours R². Look at Daylight-only R² (`target_is_daylight == 1`) when assessing solar forecasting skill.
        - **Quantile intervals**: 90% prediction intervals are produced by XGBoost quantile regression (`objective="reg:quantileerror"`, `quantile_alpha` 0.05 and 0.95).
        - **Attribution**: [Weather data by Open-Meteo.com (CC BY 4.0)](https://open-meteo.com).
        """
    )

    metrics = load_metrics()
    val_ov = metrics["val_weather"]["overall"]
    test_ov = metrics["test_weather"]["overall"]
    val_nw_ov = metrics["val_no_weather"]["overall"]
    test_h = {row["horizon"]: row for row in metrics["test_weather"]["by_horizon"]}
    val_h = {row["horizon"]: row for row in metrics["val_weather"]["by_horizon"]}

    st.subheader("Measured Numbers vs Team Reproduction Targets")
    comp_rows = [
        {"Metric": "Test R² (1h, weather)", "Measured": round(test_h[1]["r2"], 4), "Team Target": "~0.935"},
        {"Metric": "Test R² (24h, weather)", "Measured": round(test_h[24]["r2"], 4), "Team Target": "~0.869"},
        {"Metric": "Test R² (48h, weather)", "Measured": round(test_h[48]["r2"], 4), "Team Target": "~0.868"},
        {"Metric": "Test Daylight R² (All Horizons, weather)", "Measured": round(test_ov["r2_daylight"], 4), "Team Target": "More honest than all-hours R²"},
        {"Metric": "Val R² (1h, weather)", "Measured": round(val_h[1]["r2"], 4), "Team Target": "~0.923"},
        {"Metric": "Val R² (24h, weather)", "Measured": round(val_h[24]["r2"], 4), "Team Target": "~0.845"},
        {"Metric": "Val R² (48h, weather)", "Measured": round(val_h[48]["r2"], 4), "Team Target": "~0.843"},
        {"Metric": "Val All-Horizons R² (weather)", "Measured": round(val_ov["r2"], 4), "Team Target": "~0.84"},
        {"Metric": "Val All-Horizons R² (no_weather)", "Measured": round(val_nw_ov["r2"], 4), "Team Target": "~0.70"},
    ]
    st.table(pd.DataFrame(comp_rows))


# 4. Multipage navigation
if __name__ == "__main__":
    st.set_page_config(page_title="SQ4 Solar Forecasting", layout="wide")
    pages = [
        st.Page(page_overview, title="1. Overview", url_path="overview"),
        st.Page(page_live_forecast, title="2. Live Forecast", url_path="live-forecast"),
        st.Page(page_forecast_explorer, title="3. Forecast Explorer", url_path="explorer"),
        st.Page(page_model_performance, title="4. Model Performance", url_path="performance"),
        st.Page(page_outage_test, title="5. Outage Test", url_path="outage"),
        st.Page(page_model_comparison, title="6. Model Comparison", url_path="comparison"),
        st.Page(page_about, title="7. About & Limitations", url_path="about"),
    ]
    navigation = st.navigation(pages)
    navigation.run()
