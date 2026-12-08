import json
import threading
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import torch

from .features import ANOMALY_FEATURE_COLUMNS, FEATURE_COLUMNS, build_single_step_features
from .models_def import TabularAutoencoder

ARTIFACTS_DIR = Path(__file__).resolve().parent / 'artifacts'


class VoltGuardPredictor:
    """Thread-safe singleton loader and real-time inference engine."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self._loaded = False
        self._load_lock = threading.Lock()
        self.xgb_model = None
        self.rf_model = None
        self.iso_forest = None
        self.scaler = None
        self.ae_model = None
        self.metadata = {}

    @classmethod
    def get_instance(cls) -> 'VoltGuardPredictor':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def ensure_loaded(self, force_reload: bool = False) -> None:
        if self._loaded and not force_reload:
            return
        with self._load_lock:
            if self._loaded and not force_reload:
                return
            metadata_path = ARTIFACTS_DIR / 'metadata.json'
            if not metadata_path.exists():
                raise FileNotFoundError(
                    f"ML artifacts not found at {ARTIFACTS_DIR}. Run `python manage.py train_energy_models` first."
                )

            with open(metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)

            self.xgb_model = joblib.load(ARTIFACTS_DIR / 'xgb_model.joblib')
            self.rf_model = joblib.load(ARTIFACTS_DIR / 'rf_model.joblib')
            self.iso_forest = joblib.load(ARTIFACTS_DIR / 'iso_forest.joblib')
            self.scaler = joblib.load(ARTIFACTS_DIR / 'scaler.joblib')

            input_dim = len(self.metadata.get('anomaly_features', ANOMALY_FEATURE_COLUMNS))
            self.ae_model = TabularAutoencoder(input_dim=input_dim)
            state_dict = torch.load(ARTIFACTS_DIR / 'ae_model.pt', map_location='cpu', weights_only=True)
            self.ae_model.load_state_dict(state_dict)
            self.ae_model.eval()
            self._loaded = True

    def score_reading(
        self,
        trailing_readings: List[Dict],
        timestamp: pd.Timestamp,
        actual_kwh: float,
        temp_c: float,
        humidity: float,
    ) -> Dict:
        """Predict expected consumption and evaluate hybrid IsolationForest + Autoencoder anomaly scores."""
        self.ensure_loaded()

        feat_dict = build_single_step_features(
            trailing_readings=trailing_readings,
            target_timestamp=timestamp,
            temp_c=temp_c,
            humidity=humidity,
        )
        feature_order = self.metadata.get('feature_columns', FEATURE_COLUMNS)
        X_df = pd.DataFrame([[feat_dict[col] for col in feature_order]], columns=feature_order)

        predicted_kwh = float(self.xgb_model.predict(X_df)[0])
        predicted_kwh = max(predicted_kwh, 0.1)
        residual_kwh = float(actual_kwh - predicted_kwh)

        anom_cols = self.metadata.get('anomaly_features', ANOMALY_FEATURE_COLUMNS)
        anom_row = {
            'actual_kwh': float(actual_kwh),
            'temp_c': float(temp_c),
            'humidity': float(humidity),
            'roll_mean_24h': float(feat_dict['roll_mean_24h']),
            'residual_kwh': residual_kwh,
        }
        X_anom = np.array([[anom_row[c] for c in anom_cols]], dtype=np.float32)
        X_scaled = self.scaler.transform(X_anom).astype(np.float32)

        iso_pred = int(self.iso_forest.predict(X_scaled)[0])
        iso_score = float(self.iso_forest.decision_function(X_scaled)[0])

        with torch.no_grad():
            tensor_in = torch.from_numpy(X_scaled)
            reconstructed = self.ae_model(tensor_in)
            ae_recon_error = float(torch.mean((tensor_in - reconstructed) ** 2).item())

        ae_threshold = float(self.metadata.get('ae_threshold', 0.5))
        eval_res = evaluate_anomaly_rule(
            residual_kwh=residual_kwh,
            roll_std_24h=float(feat_dict['roll_std_24h']),
            iso_pred=iso_pred,
            iso_score=iso_score,
            ae_recon_error=ae_recon_error,
            ae_threshold=ae_threshold,
        )

        return {
            'predicted_kwh': round(predicted_kwh, 3),
            'residual_kwh': round(residual_kwh, 3),
            'iso_score': round(iso_score, 4),
            'ae_recon_error': round(ae_recon_error, 4),
            'ae_threshold': round(ae_threshold, 4),
            'is_anomaly': eval_res['is_anomaly'],
            'severity': eval_res['severity'],
            'reason': eval_res['reason'],
        }


def evaluate_anomaly_rule(
    residual_kwh: float,
    roll_std_24h: float,
    iso_pred: int,
    iso_score: float,
    ae_recon_error: float,
    ae_threshold: float,
) -> Dict:
    """Apply calibrated consensus rule, severity classification, and 3-decimal explanation."""
    abs_res = abs(residual_kwh)
    ae_flagged = ae_recon_error > ae_threshold
    iso_flagged = iso_pred == -1
    strong_residual = abs_res > max(3.5, 2.5 * float(roll_std_24h))

    is_anomaly = bool(ae_flagged and (iso_flagged or strong_residual))
    if not is_anomaly:
        return {'is_anomaly': False, 'severity': 'medium', 'reason': ''}

    if ae_recon_error > ae_threshold * 2.5 or abs_res > 10.0:
        severity = 'critical'
    elif ae_recon_error > ae_threshold * 1.5 or abs_res > 6.0:
        severity = 'high'
    else:
        severity = 'medium'

    direction = 'Spike' if residual_kwh >= 0 else 'Drop'
    sign = '+' if residual_kwh >= 0 else '-'
    detectors = [f"Autoencoder error {ae_recon_error:.2f} > {ae_threshold:.2f}"]
    if iso_flagged:
        detectors.append(f"IsolationForest outlier (score {iso_score:.3f})")
    else:
        detectors.append(f"Strong residual confirmation (score {iso_score:.3f})")

    reason = (
        f"{direction} {sign}{abs_res:.1f} kWh vs expected baseline "
        f"({', '.join(detectors)})"
    )
    return {'is_anomaly': True, 'severity': severity, 'reason': reason}
