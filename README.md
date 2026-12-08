# VoltGuard AI — Smart Grid Forecasting & Anomaly Detection

**VoltGuard AI** is a full-stack, real-time Smart Grid Electricity Consumption Forecasting & Anomaly Detection web application built with **Django 5**, **Django REST Framework**, **MySQL 8 (PyMySQL)**, **scikit-learn**, **XGBoost**, **PyTorch**, and **Chart.js**.

---

## Key Features

- **Role-Based Access Control (`accounts`)**:
  - **Energy Provider (`provider`)**: Fleet-wide command center (`/provider/dashboard/`) with aggregated & per-meter live charts, Autoencoder reconstruction error monitoring, fault injection (`Meter Spike`, `Sensor Drop`, `Heatwave Load`), and one-click anomaly triage (`Acknowledge` / `Resolve`).
  - **Energy Consumer (`consumer`)**: Private meter-scoped dashboard (`/consumer/dashboard/`) with live consumption gauge (`kWh`), expected baseline, estimated monthly bill projection (`₹`), peak-hour advisory banner (`18:00–22:00 IST`), and plain-English anomaly explanations.
- **Zero-Leakage Time-Series ML Pipeline (`core/ml_engine/`)**:
  - Chronological `70% / 15% / 15%` per-meter split (Train / Validation / Test) with strictly shifted target lags (`lag_1h`, `lag_24h`, `lag_168h`), shifted 24h rolling mean/std, cyclical encodings (`hour_sin/cos`, `dow_sin/cos`), and weather lags.
  - Compares **Random Forest** vs. **XGBoost** across `Overall Test`, `Peak Hours (18-22)`, `Off-Peak Hours`, `Weekdays`, and `Weekends` on `/analytics/`.
- **Calibrated Hybrid Anomaly Detection**:
  - Combines **IsolationForest** and a **PyTorch `TabularAutoencoder`** (`5 -> 16 -> 6 -> 16 -> 5`) trained exclusively on training data (`99.0th` percentile reconstruction threshold).
  - Requires consensus or strong residual confirmation (`ae_recon_error > ae_threshold` AND (`iso_pred == -1` or `|residual_kwh| > max(3.5, 2.5 * roll_std_24h)`)) to eliminate minor noise alerts.

---

## Project Structure

```text
Electricity_consumption_prediction/
├── manage.py
├── requirements.txt
├── data/
│   └── energy_weather.csv
├── voltguard/                     # Django settings (MySQL 8), URLs, WSGI
├── accounts/                      # Custom User model, RBAC decorators, split-screen auth UI
└── core/
    ├── models.py                  # SmartMeter, TelemetryReading, AnomalyAlert, ModelEvaluationRun
    ├── views.py                   # Dashboards, Analytics, CSV Export, DRF APIs
    ├── tests.py                   # Leakage, ingest anomaly, and RBAC test suite
    ├── ml_engine/
    │   ├── dataset_loader.py      # CSV loader/generator & 1h resampling/cleaning
    │   ├── features.py            # Leakage-free feature engineering
    │   ├── models_def.py          # PyTorch TabularAutoencoder & MAE/RMSE/safe MAPE
    │   ├── predictor.py           # Thread-safe singleton scorer & consensus rule
    │   └── artifacts/             # Saved models, scaler, and metadata.json
    ├── management/commands/
    │   ├── train_energy_models.py # Model training, evaluation & MySQL seeding
    │   └── stream_meters.py       # Optional CLI live telemetry emitter
    ├── templates/core/            # base.html, provider_dashboard.html, consumer_dashboard.html, model_analytics.html
    └── static/                    # style.css, live_dashboard.js
```

---

## Quick Start (Windows / MySQL 8)

1. **Activate virtual environment & install dependencies**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Database configuration** (`voltguard/settings.py`):
   - Connects to MySQL 8 database `voltguard_db` (`127.0.0.1:3306`) using `VOLTGUARD_DB_USER` / `VOLTGUARD_DB_PASSWORD` (or defaults in `settings.py`).
   - Automatically runs `CREATE DATABASE IF NOT EXISTS voltguard_db`.
   - For local SQLite fallback without MySQL, set `$env:VOLTGUARD_USE_SQLITE="1"`.

3. **Run migrations & train ML models**:
   ```powershell
   .\.venv\Scripts\python.exe manage.py migrate
   .\.venv\Scripts\python.exe manage.py train_energy_models
   ```

4. **Run the server**:
   ```powershell
   .\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8002
   ```
   Open `http://127.0.0.1:8002/accounts/login/`.

5. **Optional background CLI telemetry stream**:
   ```powershell
   .\.venv\Scripts\python.exe manage.py stream_meters --interval 2.5
   ```

---

## Demo Accounts

| Role | Username | Password | Scope |
| :--- | :--- | :--- | :--- |
| Energy Provider | `provider_admin` | `Provider@123` | Fleet-wide (`MTR-BLKA-101`, `MTR-BLKB-202`, `MTR-BLKC-303`) |
| Energy Consumer | `consumer_a1` | `Consumer@123` | `MTR-BLKA-101` (`Block A - Labs & Servers`) |
| Energy Consumer | `consumer_b1` | `Consumer@123` | `MTR-BLKB-202` (`Block B - Academic Wing`) |
| Energy Consumer | `consumer_c1` | `Consumer@123` | `MTR-BLKC-303` (`Block C - Residential`) |

---

## REST APIs & Testing

- `POST /api/telemetry/ingest/` — Ingest reading, forecast with XGBoost, score hybrid anomaly, and create `AnomalyAlert` if flagged.
- `POST /api/telemetry/simulate-step/` — Provider-only `+1h` simulation with optional `fault_type` (`none`, `spike`, `drop`, `heatwave`).
- `GET /api/dashboard/live/` — Role-aware live JSON payload polled every `2.5s` by the frontend.
- `POST /api/alerts/<id>/status/` — Provider-only alert status transition (`open` -> `acknowledged` -> `resolved`).
- `GET /api/export/telemetry.csv` — Role-scoped CSV export.

Run the automated test suite:
```powershell
.\.venv\Scripts\python.exe manage.py test
```
