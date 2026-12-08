import json
from datetime import timedelta

import pandas as pd
from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from accounts.models import User
from core.ml_engine.features import build_features_for_training
from core.ml_engine.predictor import ARTIFACTS_DIR
from core.models import AnomalyAlert, SmartMeter, TelemetryReading


class ChronologicalFeatureLeakageTest(TestCase):
    def test_lags_and_rolling_stats_have_zero_target_leakage(self):
        base_ts = pd.Timestamp('2026-01-01 00:00:00', tz='Asia/Kolkata')
        rows = []
        for i in range(200):
            rows.append({
                'timestamp': base_ts + pd.Timedelta(hours=i),
                'meter_code': 'MTR-TEST-1',
                'actual_kwh': float(100 + i),
                'temp_c': 25.0 + (i % 5),
                'humidity': 55.0,
            })
        df = pd.DataFrame(rows)
        feat_df = build_features_for_training(df)

        # First valid row after 168h lag has actual_kwh == 100 + 168 = 268
        first_row = feat_df.iloc[0]
        self.assertEqual(first_row['actual_kwh'], 268.0)
        self.assertEqual(first_row['lag_1h'], 267.0)
        self.assertEqual(first_row['lag_24h'], 244.0)
        self.assertEqual(first_row['lag_168h'], 100.0)

        # Shifted 24h mean of [244..267] is 255.5 (strictly excludes 268.0)
        self.assertAlmostEqual(first_row['roll_mean_24h'], 255.5, places=4)


class VoltGuardEndToEndApiAndRbacTest(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not (ARTIFACTS_DIR / 'metadata.json').exists():
            call_command('train_energy_models')

    def setUp(self):
        self.provider = User.objects.create_user(
            username='prov_test',
            password='Password@123',
            role=User.ROLE_PROVIDER,
            organization_or_unit='Grid Ops',
        )
        self.consumer_a = User.objects.create_user(
            username='cons_a',
            password='Password@123',
            role=User.ROLE_CONSUMER,
            organization_or_unit='Block A',
        )
        self.consumer_b = User.objects.create_user(
            username='cons_b',
            password='Password@123',
            role=User.ROLE_CONSUMER,
            organization_or_unit='Block B',
        )

        self.meter_a = SmartMeter.objects.create(
            meter_code='MTR-BLKA-101',
            zone='Block A - Labs & Servers',
            owner=self.consumer_a,
            rated_capacity_kw=65.0,
            tariff_rate_inr=8.20,
        )
        self.meter_b = SmartMeter.objects.create(
            meter_code='MTR-BLKB-202',
            zone='Block B - Academic Wing',
            owner=self.consumer_b,
            rated_capacity_kw=55.0,
            tariff_rate_inr=7.50,
        )

        now = timezone.now().replace(minute=0, second=0, microsecond=0)
        for h in range(30, 0, -1):
            ts = now - timedelta(hours=h)
            TelemetryReading.objects.create(
                meter=self.meter_a,
                timestamp=ts,
                actual_kwh=32.0,
                predicted_kwh=31.5,
                temp_c=29.0,
                humidity=58.0,
                residual_kwh=0.5,
                iso_score=0.12,
                ae_recon_error=0.05,
                is_anomaly=False,
            )
            TelemetryReading.objects.create(
                meter=self.meter_b,
                timestamp=ts,
                actual_kwh=20.0,
                predicted_kwh=19.8,
                temp_c=29.0,
                humidity=58.0,
                residual_kwh=0.2,
                iso_score=0.14,
                ae_recon_error=0.04,
                is_anomaly=False,
            )

    def test_telemetry_ingest_creates_anomaly_alert_on_spike(self):
        self.client.force_login(self.provider)
        ts = timezone.now().replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        payload = {
            'meter_code': 'MTR-BLKA-101',
            'timestamp': ts.isoformat(),
            'actual_kwh': 78.5,
            'temp_c': 30.0,
            'humidity': 55.0,
        }
        resp = self.client.post(
            reverse('api_telemetry_ingest'),
            data=json.dumps(payload),
            content_type='application/json',
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.json()
        self.assertTrue(body['is_anomaly'])
        self.assertIsNotNone(body['alert_id'])
        self.assertIn('Spike', body['reason'])
        self.assertTrue(AnomalyAlert.objects.filter(id=body['alert_id'], status='open').exists())

    def test_role_based_access_separation(self):
        # Consumer A cannot access provider dashboard or simulate-step
        self.client.force_login(self.consumer_a)
        self.assertEqual(self.client.get(reverse('consumer_dashboard')).status_code, 200)
        self.assertEqual(self.client.get(reverse('provider_dashboard')).status_code, 403)
        self.assertEqual(
            self.client.post(
                reverse('api_simulate_step'),
                data=json.dumps({'fault_type': 'spike'}),
                content_type='application/json',
            ).status_code,
            403,
        )

        # Consumer A's live API is strictly scoped to meter_a, never meter_b
        live_resp = self.client.get(reverse('api_dashboard_live') + '?meter_code=MTR-BLKB-202')
        self.assertEqual(live_resp.status_code, 200)
        self.assertEqual(live_resp.json()['selected_meter'], 'MTR-BLKA-101')

        # Provider can access provider dashboard & analytics, blocked from consumer dashboard
        self.client.force_login(self.provider)
        self.assertEqual(self.client.get(reverse('provider_dashboard')).status_code, 200)
        self.assertEqual(self.client.get(reverse('model_analytics')).status_code, 200)
        self.assertEqual(self.client.get(reverse('consumer_dashboard')).status_code, 403)

    def test_calibrated_anomaly_rule_ignores_minor_noise_and_formats_consumer_alerts(self):
        from core.ml_engine.predictor import evaluate_anomaly_rule

        # Minor +2.8 kWh variance must NOT trigger even if AE slightly exceeds threshold
        res_minor = evaluate_anomaly_rule(
            residual_kwh=2.8,
            roll_std_24h=1.5,
            iso_pred=1,
            iso_score=0.0421,
            ae_recon_error=0.65,
            ae_threshold=0.50,
        )
        self.assertFalse(res_minor['is_anomaly'])

        # Confirmed spike triggers with 3-decimal iso_score
        res_spike = evaluate_anomaly_rule(
            residual_kwh=15.9,
            roll_std_24h=1.5,
            iso_pred=-1,
            iso_score=-0.0042,
            ae_recon_error=2.5,
            ae_threshold=0.50,
        )
        self.assertTrue(res_spike['is_anomaly'])
        self.assertEqual(res_spike['severity'], 'critical')
        self.assertIn('-0.004', res_spike['reason'])

        # Consumer live API shows plain-English explanation and reflected status updates
        self.client.force_login(self.provider)
        ts = timezone.now().replace(minute=0, second=0, microsecond=0) + timedelta(hours=2)
        ingest_resp = self.client.post(
            reverse('api_telemetry_ingest'),
            data=json.dumps({
                'meter_code': 'MTR-BLKA-101',
                'timestamp': ts.isoformat(),
                'actual_kwh': 78.5,
                'temp_c': 30.0,
                'humidity': 55.0,
            }),
            content_type='application/json',
        )
        alert_id = ingest_resp.json()['alert_id']
        self.client.post(
            reverse('api_alert_status', args=[alert_id]),
            data=json.dumps({'status': 'acknowledged'}),
            content_type='application/json',
        )

        self.client.force_login(self.consumer_a)
        cons_live = self.client.get(reverse('api_dashboard_live')).json()
        self.assertTrue(len(cons_live['alerts']) >= 1)
        latest_alert = cons_live['alerts'][0]
        self.assertEqual(latest_alert['status'], 'acknowledged')
        self.assertIn('Check high-draw HVAC/equipment in Block A - Labs & Servers', latest_alert['reason'])

    def test_login_ignores_mismatched_role_next_url(self):
        resp = self.client.post(
            reverse('login'),
            data={
                'username': 'cons_a',
                'password': 'Password@123',
                'next': '/provider/dashboard/',
            },
        )
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(resp.url, reverse('consumer_dashboard'))
