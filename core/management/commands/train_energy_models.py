import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db import transaction
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from accounts.models import User
from core.ml_engine.dataset_loader import METER_PROFILES, load_and_clean_dataset
from core.ml_engine.features import ANOMALY_FEATURE_COLUMNS, FEATURE_COLUMNS, build_features_for_training
from core.ml_engine.models_def import (
    TabularAutoencoder,
    compute_mae,
    compute_rmse,
    compute_safe_mape,
)
from core.ml_engine.predictor import ARTIFACTS_DIR, VoltGuardPredictor, evaluate_anomaly_rule
from core.models import AnomalyAlert, ModelEvaluationRun, SmartMeter, TelemetryReading


class Command(BaseCommand):
    help = "Train forecasting & anomaly detection models, persist artifacts, and seed MySQL demo data."

    def handle(self, *args, **options):
        csv_path = Path(settings.BASE_DIR) / 'data' / 'energy_weather.csv'
        self.stdout.write(self.style.NOTICE(f"Loading dataset from {csv_path} ..."))
        raw_df, audit = load_and_clean_dataset(csv_path)
        self.stdout.write(
            f"Data Audit -> raw_rows={audit['raw_rows']}, cleaned_rows={audit['cleaned_rows']}, "
            f"missing_before={audit['missing_before']}, negatives={audit['negative_values_flagged']}, "
            f"flatlines={audit['flatline_artifacts_flagged']}, meters={audit['meters']}"
        )

        feat_df = build_features_for_training(raw_df)
        self.stdout.write(f"Engineered features: {len(feat_df)} rows across {feat_df['meter_code'].nunique()} meters.")

        # Chronological 70% / 15% / 15% split per meter (never shuffle time-series rows)
        train_parts, val_parts, test_parts = [], [], []
        for _, group in feat_df.groupby('meter_code', sort=False):
            g = group.sort_values('timestamp').reset_index(drop=True)
            n = len(g)
            tr_end = int(n * 0.70)
            va_end = int(n * 0.85)
            train_parts.append(g.iloc[:tr_end])
            val_parts.append(g.iloc[tr_end:va_end])
            test_parts.append(g.iloc[va_end:])

        train_df = pd.concat(train_parts, ignore_index=True)
        val_df = pd.concat(val_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df['actual_kwh'].to_numpy()
        X_val = val_df[FEATURE_COLUMNS]
        y_val = val_df['actual_kwh'].to_numpy()
        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df['actual_kwh'].to_numpy()

        self.stdout.write(f"Chronological Split -> Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

        # 1. Train RandomForestRegressor
        self.stdout.write("Training RandomForestRegressor ...")
        rf_model = RandomForestRegressor(
            n_estimators=160,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )
        rf_model.fit(X_train, y_train)

        # 2. Train XGBRegressor
        self.stdout.write("Training XGBRegressor ...")
        xgb_model = XGBRegressor(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        )
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # 3. Hybrid Unsupervised Anomaly Detection (fit strictly on training data)
        self.stdout.write("Training Hybrid Anomaly Detection (IsolationForest + PyTorch TabularAutoencoder) ...")
        train_xgb_pred = xgb_model.predict(X_train)
        train_df = train_df.copy()
        train_df['residual_kwh'] = train_df['actual_kwh'] - train_xgb_pred

        scaler = StandardScaler()
        X_anom_train = scaler.fit_transform(train_df[ANOMALY_FEATURE_COLUMNS].to_numpy()).astype(np.float32)

        iso_forest = IsolationForest(
            n_estimators=150,
            contamination=0.025,
            random_state=42,
        )
        iso_forest.fit(X_anom_train)

        torch.manual_seed(42)
        ae_model = TabularAutoencoder(input_dim=len(ANOMALY_FEATURE_COLUMNS))
        optimizer = torch.optim.Adam(ae_model.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = nn.MSELoss()

        train_tensor = torch.from_numpy(X_anom_train)
        ae_model.train()
        for _ in range(80):
            optimizer.zero_grad()
            recon = ae_model(train_tensor)
            loss = criterion(recon, train_tensor)
            loss.backward()
            optimizer.step()

        ae_model.eval()
        with torch.no_grad():
            train_recon = ae_model(train_tensor)
            train_errors = torch.mean((train_tensor - train_recon) ** 2, dim=1).numpy()
        ae_threshold = float(np.percentile(train_errors, 99.0))

        # 4. Evaluate on Test Split & Sub-Periods
        test_df = test_df.copy()
        test_df['rf_pred'] = rf_model.predict(X_test)
        test_df['xgb_pred'] = xgb_model.predict(X_test)
        test_df['residual_kwh'] = test_df['actual_kwh'] - test_df['xgb_pred']

        X_anom_test = scaler.transform(test_df[ANOMALY_FEATURE_COLUMNS].to_numpy()).astype(np.float32)
        iso_test_pred = iso_forest.predict(X_anom_test)
        iso_test_score = iso_forest.decision_function(X_anom_test)
        with torch.no_grad():
            test_tensor = torch.from_numpy(X_anom_test)
            test_recon = ae_model(test_tensor)
            ae_test_err = torch.mean((test_tensor - test_recon) ** 2, dim=1).numpy()

        test_df['iso_pred'] = iso_test_pred
        test_df['iso_score'] = iso_test_score
        test_df['ae_recon_error'] = ae_test_err
        res_thresh = np.maximum(3.5, 2.5 * test_df['roll_std_24h'].to_numpy())
        test_df['is_anomaly'] = (ae_test_err > ae_threshold) & (
            (iso_test_pred == -1) | (np.abs(test_df['residual_kwh'].to_numpy()) > res_thresh)
        )

        # Save artifacts
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_model, ARTIFACTS_DIR / 'rf_model.joblib')
        joblib.dump(xgb_model, ARTIFACTS_DIR / 'xgb_model.joblib')
        joblib.dump(iso_forest, ARTIFACTS_DIR / 'iso_forest.joblib')
        joblib.dump(scaler, ARTIFACTS_DIR / 'scaler.joblib')
        torch.save(ae_model.state_dict(), ARTIFACTS_DIR / 'ae_model.pt')

        metadata = {
            'feature_columns': FEATURE_COLUMNS,
            'anomaly_features': ANOMALY_FEATURE_COLUMNS,
            'ae_threshold': ae_threshold,
            'train_rows': int(len(train_df)),
            'val_rows': int(len(val_df)),
            'test_rows': int(len(test_df)),
        }
        with open(ARTIFACTS_DIR / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        # Force singleton reload
        VoltGuardPredictor.get_instance().ensure_loaded(force_reload=True)

        # 5. Persist Period Benchmark Metrics
        slices = {
            'Overall Test': np.ones(len(test_df), dtype=bool),
            'Peak Hours (18-22)': (test_df['hour'] >= 18) & (test_df['hour'] <= 22),
            'Off-Peak Hours': ~((test_df['hour'] >= 18) & (test_df['hour'] <= 22)),
            'Weekdays': test_df['is_weekend'] == 0,
            'Weekends': test_df['is_weekend'] == 1,
        }

        with transaction.atomic():
            ModelEvaluationRun.objects.all().delete()
            for slice_name, mask in slices.items():
                sub = test_df.loc[mask]
                if sub.empty:
                    continue
                anom_rate = float(sub['is_anomaly'].mean() * 100.0)
                for model_label, pred_col in [('Random Forest', 'rf_pred'), ('XGBoost', 'xgb_pred')]:
                    mae = compute_mae(sub['actual_kwh'].to_numpy(), sub[pred_col].to_numpy())
                    rmse = compute_rmse(sub['actual_kwh'].to_numpy(), sub[pred_col].to_numpy())
                    mape = compute_safe_mape(sub['actual_kwh'].to_numpy(), sub[pred_col].to_numpy())
                    ModelEvaluationRun.objects.create(
                        model_name=model_label,
                        period_slice=slice_name,
                        mae=round(mae, 4),
                        rmse=round(rmse, 4),
                        mape=round(mape, 2),
                        anomaly_rate_pct=round(anom_rate, 2),
                    )
                    self.stdout.write(
                        f"[{slice_name:18s}] {model_label:13s} | MAE={mae:.3f} | RMSE={rmse:.3f} | MAPE={mape:.2f}% | Anom={anom_rate:.2f}%"
                    )

        # 6. Seed Demo Users, SmartMeters, and last 72h of Test Telemetry + AnomalyAlerts
        self._seed_demo_data(test_df, ae_threshold)
        self.stdout.write(self.style.SUCCESS("Training, artifact persistence, and MySQL seeding complete."))

    def _seed_demo_data(self, test_df: pd.DataFrame, ae_threshold: float) -> None:
        with transaction.atomic():
            provider, _ = User.objects.get_or_create(
                username='provider_admin',
                defaults={
                    'email': 'provider@voltguard.ai',
                    'role': User.ROLE_PROVIDER,
                    'organization_or_unit': 'VoltGuard Grid Operations',
                },
            )
            provider.role = User.ROLE_PROVIDER
            provider.organization_or_unit = 'VoltGuard Grid Operations'
            provider.set_password('Provider@123')
            provider.save()

            consumers_spec = [
                ('consumer_a1', 'consumer_a1@voltguard.ai', 'Block A - Labs & Servers', 'MTR-BLKA-101', 65.0, 8.20),
                ('consumer_b1', 'consumer_b1@voltguard.ai', 'Block B - Academic Wing', 'MTR-BLKB-202', 55.0, 7.50),
                ('consumer_c1', 'consumer_c1@voltguard.ai', 'Block C - Residential', 'MTR-BLKC-303', 40.0, 6.80),
            ]

            meter_map = {}
            for uname, email, unit, meter_code, cap_kw, tariff in consumers_spec:
                user, _ = User.objects.get_or_create(
                    username=uname,
                    defaults={
                        'email': email,
                        'role': User.ROLE_CONSUMER,
                        'organization_or_unit': unit,
                    },
                )
                user.role = User.ROLE_CONSUMER
                user.organization_or_unit = unit
                user.set_password('Consumer@123')
                user.save()

                zone_name = METER_PROFILES.get(meter_code, {}).get('zone', unit)
                meter, _ = SmartMeter.objects.update_or_create(
                    meter_code=meter_code,
                    defaults={
                        'zone': zone_name,
                        'owner': user,
                        'rated_capacity_kw': cap_kw,
                        'tariff_rate_inr': tariff,
                        'is_active': True,
                    },
                )
                meter_map[meter_code] = meter

            # Clear old seeded telemetry & seed the latest 72h per meter
            AnomalyAlert.objects.all().delete()
            TelemetryReading.objects.all().delete()

            seeded_readings = 0
            seeded_alerts = 0
            for meter_code, meter in meter_map.items():
                sub = test_df[test_df['meter_code'] == meter_code].sort_values('timestamp').tail(72).copy()
                if sub.empty:
                    continue

                # Ensure at least one realistic anomaly in the 72h window for immediate triage visibility
                if not sub['is_anomaly'].any() and len(sub) > 10:
                    idx = sub.index[-6]
                    sub.loc[idx, 'actual_kwh'] = round(float(sub.loc[idx, 'xgb_pred']) + 15.4, 3)
                    sub.loc[idx, 'residual_kwh'] = round(float(sub.loc[idx, 'actual_kwh'] - sub.loc[idx, 'xgb_pred']), 3)
                    sub.loc[idx, 'ae_recon_error'] = round(ae_threshold * 2.6, 4)
                    sub.loc[idx, 'iso_pred'] = -1
                    sub.loc[idx, 'is_anomaly'] = True

                for _, row in sub.iterrows():
                    ts = pd.Timestamp(row['timestamp']).to_pydatetime()
                    reading = TelemetryReading.objects.create(
                        meter=meter,
                        timestamp=ts,
                        actual_kwh=round(float(row['actual_kwh']), 3),
                        predicted_kwh=round(float(row['xgb_pred']), 3),
                        temp_c=round(float(row['temp_c']), 2),
                        humidity=round(float(row['humidity']), 2),
                        residual_kwh=round(float(row['residual_kwh']), 3),
                        iso_score=round(float(row['iso_score']), 4),
                        ae_recon_error=round(float(row['ae_recon_error']), 4),
                        is_anomaly=bool(row['is_anomaly']),
                    )
                    seeded_readings += 1

                    if reading.is_anomaly:
                        eval_res = evaluate_anomaly_rule(
                            residual_kwh=reading.residual_kwh,
                            roll_std_24h=float(row['roll_std_24h']),
                            iso_pred=int(row['iso_pred']),
                            iso_score=reading.iso_score,
                            ae_recon_error=reading.ae_recon_error,
                            ae_threshold=ae_threshold,
                        )
                        if not eval_res['is_anomaly']:
                            eval_res['severity'] = AnomalyAlert.SEVERITY_HIGH
                            eval_res['reason'] = (
                                f"Spike +{abs(reading.residual_kwh):.1f} kWh vs expected baseline "
                                f"(Autoencoder error {reading.ae_recon_error:.2f} > {ae_threshold:.2f}, "
                                f"IsolationForest outlier (score {reading.iso_score:.3f}))"
                            )

                        AnomalyAlert.objects.create(
                            reading=reading,
                            meter=meter,
                            severity=eval_res['severity'],
                            reason=eval_res['reason'],
                            status=AnomalyAlert.STATUS_OPEN,
                        )
                        seeded_alerts += 1

            self.stdout.write(
                f"Seeded {len(meter_map)} SmartMeters, {seeded_readings} TelemetryReadings (72h), and {seeded_alerts} AnomalyAlerts."
            )
