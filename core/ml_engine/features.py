from typing import Dict, List

import numpy as np
import pandas as pd

FEATURE_COLUMNS: List[str] = [
    'hour',
    'dayofweek',
    'month',
    'is_weekend',
    'hour_sin',
    'hour_cos',
    'dow_sin',
    'dow_cos',
    'temp_c',
    'humidity',
    'temp_lag_1h',
    'temp_roll_6h',
    'lag_1h',
    'lag_24h',
    'lag_168h',
    'roll_mean_24h',
    'roll_std_24h',
]

ANOMALY_FEATURE_COLUMNS: List[str] = [
    'actual_kwh',
    'temp_c',
    'humidity',
    'roll_mean_24h',
    'residual_kwh',
]


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df['timestamp'])
    df['hour'] = ts.dt.hour.astype(float)
    df['dayofweek'] = ts.dt.dayofweek.astype(float)
    df['month'] = ts.dt.month.astype(float)
    df['is_weekend'] = (ts.dt.dayofweek >= 5).astype(float)

    df['hour_sin'] = np.sin(2.0 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2.0 * np.pi * df['hour'] / 24.0)
    df['dow_sin'] = np.sin(2.0 * np.pi * df['dayofweek'] / 7.0)
    df['dow_cos'] = np.cos(2.0 * np.pi * df['dayofweek'] / 7.0)
    return df


def build_features_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build strictly leakage-free calendar, cyclical, weather, and shifted lag features per meter.
    All target lags and rolling statistics use shift(1) or larger shifts so row t never sees y_t.
    """
    frames = []
    for meter_code, group in df.groupby('meter_code', sort=False):
        g = group.sort_values('timestamp').copy()
        g = _add_calendar_features(g)

        shifted_kwh = g['actual_kwh'].shift(1)
        g['lag_1h'] = g['actual_kwh'].shift(1)
        g['lag_24h'] = g['actual_kwh'].shift(24)
        g['lag_168h'] = g['actual_kwh'].shift(168)
        g['roll_mean_24h'] = shifted_kwh.rolling(window=24, min_periods=24).mean()
        g['roll_std_24h'] = shifted_kwh.rolling(window=24, min_periods=24).std().fillna(0.0)

        g['temp_lag_1h'] = g['temp_c'].shift(1)
        g['temp_roll_6h'] = g['temp_c'].shift(1).rolling(window=6, min_periods=1).mean()

        g = g.dropna(subset=FEATURE_COLUMNS + ['actual_kwh']).copy()
        frames.append(g)

    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(['meter_code', 'timestamp']).reset_index(drop=True)


def build_single_step_features(
    trailing_readings: List[Dict],
    target_timestamp: pd.Timestamp,
    temp_c: float,
    humidity: float,
) -> Dict[str, float]:
    """
    Construct the exact live feature vector from a meter's trailing TelemetryReading rows
    ordered chronologically (oldest -> newest, up to 168 rows).
    """
    ts = pd.Timestamp(target_timestamp)
    hour = float(ts.hour)
    dayofweek = float(ts.dayofweek)
    month = float(ts.month)
    is_weekend = float(ts.dayofweek >= 5)

    if trailing_readings:
        kwh_series = [float(r['actual_kwh']) for r in trailing_readings]
        temp_series = [float(r['temp_c']) for r in trailing_readings]
    else:
        kwh_series = [20.0]
        temp_series = [float(temp_c)]

    lag_1h = kwh_series[-1]
    lag_24h = kwh_series[-24] if len(kwh_series) >= 24 else float(np.mean(kwh_series))
    lag_168h = kwh_series[-168] if len(kwh_series) >= 168 else float(np.mean(kwh_series))

    last_24 = kwh_series[-24:]
    roll_mean_24h = float(np.mean(last_24))
    roll_std_24h = float(np.std(last_24, ddof=1)) if len(last_24) > 1 else 0.0

    temp_lag_1h = temp_series[-1]
    last_6_temp = temp_series[-6:]
    temp_roll_6h = float(np.mean(last_6_temp))

    return {
        'hour': hour,
        'dayofweek': dayofweek,
        'month': month,
        'is_weekend': is_weekend,
        'hour_sin': float(np.sin(2.0 * np.pi * hour / 24.0)),
        'hour_cos': float(np.cos(2.0 * np.pi * hour / 24.0)),
        'dow_sin': float(np.sin(2.0 * np.pi * dayofweek / 7.0)),
        'dow_cos': float(np.cos(2.0 * np.pi * dayofweek / 7.0)),
        'temp_c': float(temp_c),
        'humidity': float(humidity),
        'temp_lag_1h': float(temp_lag_1h),
        'temp_roll_6h': float(temp_roll_6h),
        'lag_1h': float(lag_1h),
        'lag_24h': float(lag_24h),
        'lag_168h': float(lag_168h),
        'roll_mean_24h': float(roll_mean_24h),
        'roll_std_24h': float(roll_std_24h),
    }
