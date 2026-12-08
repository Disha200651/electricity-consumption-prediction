import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

METER_PROFILES = {
    'MTR-BLKA-101': {
        'zone': 'Block A - Labs & Servers',
        'base_kw': 28.0,
        'amp_daily': 10.5,
        'temp_coeff': 0.85,
        'weekend_factor': 0.78,
        'noise_std': 1.1,
    },
    'MTR-BLKB-202': {
        'zone': 'Block B - Academic Wing',
        'base_kw': 18.0,
        'amp_daily': 14.0,
        'temp_coeff': 0.65,
        'weekend_factor': 0.42,
        'noise_std': 0.9,
    },
    'MTR-BLKC-303': {
        'zone': 'Block C - Residential',
        'base_kw': 12.0,
        'amp_daily': 9.0,
        'temp_coeff': 0.55,
        'weekend_factor': 1.15,
        'noise_std': 0.8,
    },
}

COLUMN_ALIASES = {
    'timestamp': ['timestamp', 'datetime', 'date_time', 'time', 'date', 'ds'],
    'meter_code': ['meter_code', 'meter_id', 'building_id', 'meter', 'zone_id'],
    'actual_kwh': ['actual_kwh', 'kwh', 'consumption', 'energy_kwh', 'meter_reading', 'global_active_power', 'usage'],
    'temp_c': ['temp_c', 'temperature', 'air_temperature', 'temp'],
    'humidity': ['humidity', 'rel_humidity', 'rh'],
}


def generate_realistic_dataset(output_path: Path, hours: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 3-meter, 1,500-hour smart-grid dataset with weather and faults."""
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp.now(tz='Asia/Kolkata').floor('h') - pd.Timedelta(hours=1)
    start_ts = end_ts - pd.Timedelta(hours=hours - 1)
    timestamps = pd.date_range(start=start_ts, periods=hours, freq='1h', tz='Asia/Kolkata')

    hour_idx = np.arange(hours)
    hour_of_day = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()
    is_weekend = (day_of_week >= 5).astype(float)

    # Realistic Indian campus temperature & humidity curve
    seasonal_temp = 27.5 + 3.0 * np.sin(2 * np.pi * hour_idx / (24 * 30))
    diurnal_temp = 5.5 * np.sin(2 * np.pi * (hour_of_day - 9) / 24.0)
    temp_c = np.clip(seasonal_temp + diurnal_temp + rng.normal(0, 0.7, size=hours), 16.0, 43.0)
    humidity = np.clip(68.0 - 1.6 * (temp_c - 26.0) + rng.normal(0, 3.0, size=hours), 25.0, 95.0)

    frames = []
    for meter_code, profile in METER_PROFILES.items():
        # Morning + Evening peak profile
        daily_curve = (
            0.55 * np.sin(2 * np.pi * (hour_of_day - 7) / 24.0)
            + 0.45 * np.sin(2 * np.pi * (hour_of_day - 16) / 12.0)
        )
        weekend_mult = np.where(is_weekend > 0.5, profile['weekend_factor'], 1.0)
        cooling_demand = profile['temp_coeff'] * np.maximum(temp_c - 24.0, 0.0)

        kwh = (
            profile['base_kw'] * weekend_mult
            + profile['amp_daily'] * np.maximum(daily_curve + 0.6, 0.1) * weekend_mult
            + cooling_demand
            + rng.normal(0, profile['noise_std'], size=hours)
        )
        kwh = np.maximum(kwh, 1.5)

        # Inject ~2% realistic faults (spikes and sensor drops)
        n_faults = max(6, int(hours * 0.018))
        fault_indices = rng.choice(np.arange(200, hours - 10), size=n_faults, replace=False)
        for idx in fault_indices:
            if rng.random() < 0.7:
                kwh[idx] += rng.uniform(14.0, 26.0)  # Sudden load spike
            else:
                kwh[idx] = rng.uniform(0.2, 1.2)     # Sensor drop

        df_m = pd.DataFrame({
            'timestamp': timestamps.tz_convert('Asia/Kolkata').strftime('%Y-%m-%d %H:%M:%S%z'),
            'meter_code': meter_code,
            'actual_kwh': np.round(kwh, 3),
            'temp_c': np.round(temp_c + rng.normal(0, 0.2, size=hours), 2),
            'humidity': np.round(humidity + rng.normal(0, 0.8, size=hours), 2),
        })
        frames.append(df_m)

    full_df = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_path, index=False)
    logger.info("Generated realistic dataset at %s (%d rows)", output_path, len(full_df))
    return full_df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map external Kaggle/UCI/ASHRAE column names to canonical schema."""
    lower_map = {col.strip().lower(): col for col in df.columns}
    rename_dict = {}
    for canonical, candidates in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for cand in candidates:
            if cand in lower_map:
                rename_dict[lower_map[cand]] = canonical
                break
    df = df.rename(columns=rename_dict)

    if 'meter_code' not in df.columns:
        df['meter_code'] = 'MTR-BLKA-101'
    if 'temp_c' not in df.columns:
        df['temp_c'] = 28.0
    if 'humidity' not in df.columns:
        df['humidity'] = 58.0

    required = {'timestamp', 'meter_code', 'actual_kwh', 'temp_c', 'humidity'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    return df[['timestamp', 'meter_code', 'actual_kwh', 'temp_c', 'humidity']].copy()


def load_and_clean_dataset(csv_path: Path) -> Tuple[pd.DataFrame, Dict]:
    """Load CSV (auto-generating if absent), resample to 1h, interpolate short gaps, and audit quality."""
    if not csv_path.exists():
        generate_realistic_dataset(csv_path)

    raw_df = pd.read_csv(csv_path)
    df = _normalize_columns(raw_df)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp']).copy()

    if df['timestamp'].dt.tz is None:
        df['timestamp'] = df['timestamp'].dt.tz_localize('Asia/Kolkata')
    else:
        df['timestamp'] = df['timestamp'].dt.tz_convert('Asia/Kolkata')

    audit = {
        'raw_rows': int(len(raw_df)),
        'missing_before': int(df[['actual_kwh', 'temp_c', 'humidity']].isna().sum().sum()),
        'negative_values_flagged': int((df['actual_kwh'] < 0).sum()),
        'flatline_artifacts_flagged': 0,
        'meters': [],
    }

    # Replace invalid negative readings with NaN before interpolation
    df.loc[df['actual_kwh'] < 0, 'actual_kwh'] = np.nan

    cleaned_frames = []
    for meter_code, group in df.groupby('meter_code'):
        g = group.sort_values('timestamp').drop_duplicates(subset=['timestamp']).set_index('timestamp')
        # Resample irregular intervals to 1h
        g = g[['actual_kwh', 'temp_c', 'humidity']].resample('1h').mean()

        # Detect flatline artifacts (>= 4 consecutive identical non-null kWh values)
        diff_zero = g['actual_kwh'].diff().eq(0)
        flatline_runs = (diff_zero & diff_zero.shift(1, fill_value=False) & diff_zero.shift(2, fill_value=False)).sum()
        audit['flatline_artifacts_flagged'] += int(flatline_runs)

        # Fill short gaps (<= 2h) via time interpolation, then drop any remaining gaps
        g[['actual_kwh', 'temp_c', 'humidity']] = g[['actual_kwh', 'temp_c', 'humidity']].interpolate(
            method='time', limit=2
        )
        g = g.dropna(subset=['actual_kwh', 'temp_c', 'humidity']).reset_index()
        g['meter_code'] = str(meter_code)
        cleaned_frames.append(g)
        audit['meters'].append(str(meter_code))

    cleaned = pd.concat(cleaned_frames, ignore_index=True)
    cleaned = cleaned.sort_values(['meter_code', 'timestamp']).reset_index(drop=True)
    audit['cleaned_rows'] = int(len(cleaned))
    return cleaned, audit
