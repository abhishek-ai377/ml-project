# SQ4 Solar Forecasting (Hong Kong Rooftop PV)

Hourly solar energy forecasting (**1 to 48 hours ahead**, in **kWh**) with **90% XGBoost quantile prediction intervals** (5th to 95th percentile) for Hong Kong rooftop PV station **SQ4** (`22.39°N, 114.22°E, 151 m`). All timestamps in the pipeline outputs and web app are in **Hong Kong local time (HKT)**.

## Project Layout

```text
sq4-solar-forecasting/
├── data/
│   ├── raw/                 # Input parquets & Open-Meteo archive CSV
│   └── processed/           # Joined feature tables & feature_columns.json
├── src/
│   ├── build_features.py    # Step 1: +7h HKT alignment, weather join, 40 features
│   ├── train_models.py      # Step 2: weather, weather_only, no_weather + solar_lookup.csv
│   └── evaluate.py          # Step 3: val, test, test_outage metrics
├── models/
│   ├── solar_lookup.csv     # Training-set doy x hour solar geometry lookup
│   ├── xgb_weather_*.json   # 48 point + lower (q05) + upper (q95) models
│   ├── xgb_no_weather_*.json# 48 point-only baseline models
│   └── weather_only/        # 48 point + lower (q05) + upper (q95) weather-only models
├── results/
│   └── metrics.json         # Evaluation metrics (xgboost_quantile_5_95)
├── app/
│   └── app.py               # Multipage Streamlit web app + Live Forecast
├── requirements.txt
└── .gitignore
```

## Setup & Local Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the reproducible pipeline in order:

```bash
python src/build_features.py
python src/train_models.py
python src/evaluate.py
```

3. Start the Streamlit app locally:

```bash
streamlit run app/app.py
```

## Evaluation Results

| Split / Model | R² (All) | R² (Daylight) | MAE (kWh) |
|---|---:|---:|---:|
| Validation (`weather`) | 0.8322 | 0.7414 | 1.388 |
| Test (`weather`) | 0.8563 | 0.7549 | 1.358 |
| Validation (`weather_only`) | 0.8268 | 0.7330 | 1.428 |
| Test (`weather_only`) | 0.8481 | 0.7407 | 1.395 |
| Validation (`no_weather`) | 0.6722 | 0.4979 | 2.078 |
| Test (`no_weather`) | 0.7540 | 0.5812 | 1.911 |
| Test Outage (`weather`) | -0.2760 | -0.9125 | 2.231 |
| Test Outage (`weather_only`) | -0.4264 | -1.1398 | 2.356 |

Weather data by [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0).
