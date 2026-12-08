import time
from datetime import timedelta

import numpy as np
from django.core.management.base import BaseCommand

from core.ml_engine.dataset_loader import METER_PROFILES
from core.ml_engine.predictor import VoltGuardPredictor
from core.models import AnomalyAlert, SmartMeter, TelemetryReading


def simulate_next_step_for_all_meters(fault_type: str = 'none', target_meter_code: str = None):
    """Advance telemetry by 1 hour for active meters, optionally injecting a fault."""
    predictor = VoltGuardPredictor.get_instance()
    predictor.ensure_loaded()

    meters = SmartMeter.objects.filter(is_active=True).order_by('meter_code')
    if target_meter_code:
        meters = meters.filter(meter_code=target_meter_code)

    rng = np.random.default_rng()
    created_items = []

    for idx, meter in enumerate(meters):
        trailing_qs = meter.readings.order_by('-timestamp')[:168]
        trailing = list(reversed([
            {'actual_kwh': r.actual_kwh, 'temp_c': r.temp_c, 'humidity': r.humidity}
            for r in trailing_qs
        ]))

        if trailing_qs:
            latest = trailing_qs[0]
            next_ts = latest.timestamp + timedelta(hours=1)
            prev_temp = latest.temp_c
            prev_hum = latest.humidity
        else:
            from django.utils import timezone
            next_ts = timezone.now().replace(minute=0, second=0, microsecond=0)
            prev_temp = 28.0
            prev_hum = 58.0

        hour = next_ts.hour
        diurnal_temp = 27.5 + 5.2 * np.sin(2 * np.pi * (hour - 9) / 24.0)
        temp_c = float(np.clip(0.6 * prev_temp + 0.4 * diurnal_temp + rng.normal(0, 0.4), 16.0, 44.0))
        humidity = float(np.clip(0.6 * prev_hum + 0.4 * (68.0 - 1.5 * (temp_c - 26.0)) + rng.normal(0, 1.2), 25.0, 95.0))

        # Baseline expected load from profile + weather
        profile = METER_PROFILES.get(meter.meter_code, {'base_kw': 20.0, 'amp_daily': 10.0, 'temp_coeff': 0.7, 'weekend_factor': 0.8})
        is_wknd = next_ts.weekday() >= 5
        wknd_mult = profile['weekend_factor'] if is_wknd else 1.0
        daily_curve = 0.55 * np.sin(2 * np.pi * (hour - 7) / 24.0) + 0.45 * np.sin(2 * np.pi * (hour - 16) / 12.0)
        base_kwh = (
            profile['base_kw'] * wknd_mult
            + profile['amp_daily'] * max(daily_curve + 0.6, 0.1) * wknd_mult
            + profile['temp_coeff'] * max(temp_c - 24.0, 0.0)
            + float(rng.normal(0, 0.7))
        )
        actual_kwh = max(base_kwh, 1.5)

        # Apply fault injection (if requested) on the first targeted meter or all for heatwave
        if fault_type == 'spike' and idx == 0:
            actual_kwh += float(rng.uniform(16.0, 24.0))
        elif fault_type == 'drop' and idx == 0:
            actual_kwh = float(rng.uniform(0.2, 0.9))
        elif fault_type == 'heatwave':
            temp_c = float(np.clip(temp_c + 9.5, 36.0, 46.0))
            humidity = float(np.clip(humidity - 14.0, 20.0, 90.0))
            actual_kwh += 11.5

        scored = predictor.score_reading(
            trailing_readings=trailing,
            timestamp=next_ts,
            actual_kwh=actual_kwh,
            temp_c=temp_c,
            humidity=humidity,
        )

        reading, _ = TelemetryReading.objects.update_or_create(
            meter=meter,
            timestamp=next_ts,
            defaults={
                'actual_kwh': round(actual_kwh, 3),
                'predicted_kwh': scored['predicted_kwh'],
                'temp_c': round(temp_c, 2),
                'humidity': round(humidity, 2),
                'residual_kwh': scored['residual_kwh'],
                'iso_score': scored['iso_score'],
                'ae_recon_error': scored['ae_recon_error'],
                'is_anomaly': scored['is_anomaly'],
            },
        )

        alert = None
        if scored['is_anomaly']:
            alert, _ = AnomalyAlert.objects.update_or_create(
                reading=reading,
                defaults={
                    'meter': meter,
                    'severity': scored['severity'],
                    'reason': scored['reason'],
                    'status': AnomalyAlert.STATUS_OPEN,
                },
            )

        created_items.append({
            'meter_code': meter.meter_code,
            'timestamp': next_ts.isoformat(),
            'actual_kwh': reading.actual_kwh,
            'predicted_kwh': reading.predicted_kwh,
            'is_anomaly': reading.is_anomaly,
            'alert_id': alert.id if alert else None,
        })

    return created_items


class Command(BaseCommand):
    help = "Continuously stream simulated smart-meter telemetry into MySQL with real-time ML scoring."

    def add_arguments(self, parser):
        parser.add_argument('--interval', type=float, default=2.5, help='Polling/emission interval in seconds.')
        parser.add_argument('--steps', type=int, default=0, help='Optional number of steps to emit (0 = infinite).')
        parser.add_argument(
            '--fault',
            type=str,
            default='none',
            choices=['none', 'spike', 'drop', 'heatwave'],
            help='Optional fault mode to inject.',
        )

    def handle(self, *args, **options):
        interval = options['interval']
        steps = options['steps']
        fault = options['fault']

        self.stdout.write(
            self.style.NOTICE(f"Starting VoltGuard live meter stream (interval={interval}s, fault={fault})...")
        )
        count = 0
        try:
            while True:
                items = simulate_next_step_for_all_meters(fault_type=fault)
                count += 1
                summary = ", ".join(
                    f"{x['meter_code']}={x['actual_kwh']:.1f}kWh(pred={x['predicted_kwh']:.1f},anom={x['is_anomaly']})"
                    for x in items
                )
                self.stdout.write(f"[Step {count}] {summary}")
                if steps and count >= steps:
                    break
                time.sleep(interval)
        except KeyboardInterrupt:
            self.stdout.write(self.style.WARNING("Stream stopped by user."))
