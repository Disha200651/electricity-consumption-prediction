import csv
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from rest_framework import status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from accounts.decorators import consumer_required, provider_required
from core.management.commands.stream_meters import simulate_next_step_for_all_meters
from core.ml_engine.models_def import compute_safe_mape
from core.ml_engine.predictor import VoltGuardPredictor
from core.models import AnomalyAlert, ModelEvaluationRun, SmartMeter, TelemetryReading


@login_required
def home_redirect_view(request):
    """Redirect authenticated users to their role-specific dashboard."""
    if getattr(request.user, 'is_provider', False):
        return redirect('provider_dashboard')
    return redirect('consumer_dashboard')


@provider_required
def provider_dashboard_view(request):
    """Render the Energy Provider fleet-wide command dashboard."""
    meters = SmartMeter.objects.filter(is_active=True).order_by('meter_code')
    return render(
        request,
        'core/provider_dashboard.html',
        {
            'meters': meters,
            'page_title': 'Grid Operations Command Center',
        },
    )


@consumer_required
def consumer_dashboard_view(request):
    """Render the Energy Consumer dashboard scoped strictly to the user's assigned meters."""
    meters = SmartMeter.objects.filter(owner=request.user, is_active=True).order_by('meter_code')
    selected_code = request.GET.get('meter_code')
    selected_meter = meters.filter(meter_code=selected_code).first() if selected_code else meters.first()
    return render(
        request,
        'core/consumer_dashboard.html',
        {
            'meters': meters,
            'selected_meter': selected_meter,
            'page_title': 'My Energy & Anomaly Insights',
        },
    )


@login_required
def model_analytics_view(request):
    """Render side-by-side Random Forest vs XGBoost period benchmark evaluation."""
    runs = ModelEvaluationRun.objects.all().order_by('id')

    period_order = [
        'Overall Test',
        'Peak Hours (18-22)',
        'Off-Peak Hours',
        'Weekdays',
        'Weekends',
    ]
    grouped = defaultdict(dict)
    for run in runs:
        grouped[run.period_slice][run.model_name] = run

    ordered_rows = []
    for period in period_order:
        if period in grouped:
            ordered_rows.append({
                'period': period,
                'rf': grouped[period].get('Random Forest'),
                'xgb': grouped[period].get('XGBoost'),
            })
    for period, models_dict in grouped.items():
        if period not in period_order:
            ordered_rows.append({
                'period': period,
                'rf': models_dict.get('Random Forest'),
                'xgb': models_dict.get('XGBoost'),
            })

    chart_payload = {
        'labels': [r['period'] for r in ordered_rows],
        'rf_mae': [r['rf'].mae if r['rf'] else 0 for r in ordered_rows],
        'xgb_mae': [r['xgb'].mae if r['xgb'] else 0 for r in ordered_rows],
        'rf_rmse': [r['rf'].rmse if r['rf'] else 0 for r in ordered_rows],
        'xgb_rmse': [r['xgb'].rmse if r['xgb'] else 0 for r in ordered_rows],
        'rf_mape': [r['rf'].mape if r['rf'] else 0 for r in ordered_rows],
        'xgb_mape': [r['xgb'].mape if r['xgb'] else 0 for r in ordered_rows],
    }

    return render(
        request,
        'core/model_analytics.html',
        {
            'ordered_rows': ordered_rows,
            'chart_payload_json': json.dumps(chart_payload),
            'page_title': 'Model & Period Evaluation',
        },
    )


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def telemetry_ingest_api(request):
    """
    Ingest a smart-meter reading, predict baseline with XGBoost,
    score IsolationForest + PyTorch Autoencoder, and create AnomalyAlert if flagged.
    """
    data = request.data
    meter_code = data.get('meter_code')
    ts_raw = data.get('timestamp')
    actual_kwh = data.get('actual_kwh')
    temp_c = data.get('temp_c')
    humidity = data.get('humidity')

    if not meter_code or actual_kwh is None or temp_c is None or humidity is None:
        return Response(
            {'detail': 'meter_code, actual_kwh, temp_c, and humidity are required.'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    meter = SmartMeter.objects.filter(meter_code=meter_code).first()
    if meter is None:
        return Response({'detail': f'Unknown meter_code: {meter_code}'}, status=status.HTTP_404_NOT_FOUND)

    if not request.user.is_provider and meter.owner_id != request.user.id:
        return Response({'detail': 'Not authorized for this meter.'}, status=status.HTTP_403_FORBIDDEN)

    if ts_raw:
        parsed_ts = parse_datetime(str(ts_raw))
        if parsed_ts is None:
            parsed_ts = pd.Timestamp(ts_raw).to_pydatetime()
        if timezone.is_naive(parsed_ts):
            parsed_ts = timezone.make_aware(parsed_ts, timezone.get_current_timezone())
    else:
        parsed_ts = timezone.now().replace(minute=0, second=0, microsecond=0)

    trailing_qs = meter.readings.filter(timestamp__lt=parsed_ts).order_by('-timestamp')[:168]
    trailing = list(reversed([
        {'actual_kwh': r.actual_kwh, 'temp_c': r.temp_c, 'humidity': r.humidity}
        for r in trailing_qs
    ]))

    predictor = VoltGuardPredictor.get_instance()
    scored = predictor.score_reading(
        trailing_readings=trailing,
        timestamp=pd.Timestamp(parsed_ts),
        actual_kwh=float(actual_kwh),
        temp_c=float(temp_c),
        humidity=float(humidity),
    )

    reading, _ = TelemetryReading.objects.update_or_create(
        meter=meter,
        timestamp=parsed_ts,
        defaults={
            'actual_kwh': round(float(actual_kwh), 3),
            'predicted_kwh': scored['predicted_kwh'],
            'temp_c': round(float(temp_c), 2),
            'humidity': round(float(humidity), 2),
            'residual_kwh': scored['residual_kwh'],
            'iso_score': scored['iso_score'],
            'ae_recon_error': scored['ae_recon_error'],
            'is_anomaly': scored['is_anomaly'],
        },
    )

    alert_id = None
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
        alert_id = alert.id

    return Response(
        {
            'reading_id': reading.id,
            'meter_code': meter.meter_code,
            'timestamp': reading.timestamp.isoformat(),
            'actual_kwh': reading.actual_kwh,
            'predicted_kwh': reading.predicted_kwh,
            'residual_kwh': reading.residual_kwh,
            'iso_score': reading.iso_score,
            'ae_recon_error': reading.ae_recon_error,
            'ae_threshold': scored['ae_threshold'],
            'is_anomaly': reading.is_anomaly,
            'severity': scored['severity'] if reading.is_anomaly else None,
            'reason': scored['reason'] if reading.is_anomaly else None,
            'alert_id': alert_id,
        },
        status=status.HTTP_201_CREATED,
    )


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def simulate_step_api(request):
    """Provider-only endpoint to advance telemetry by +1h with optional fault injection."""
    if not getattr(request.user, 'is_provider', False):
        return Response({'detail': 'Provider role required.'}, status=status.HTTP_403_FORBIDDEN)

    fault_type = request.data.get('fault_type', 'none')
    if fault_type not in ('none', 'spike', 'drop', 'heatwave'):
        return Response({'detail': 'Invalid fault_type.'}, status=status.HTTP_400_BAD_REQUEST)

    meter_code = request.data.get('meter_code') or None
    created = simulate_next_step_for_all_meters(fault_type=fault_type, target_meter_code=meter_code)
    return Response({'status': 'ok', 'fault_type': fault_type, 'readings': created})


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def dashboard_live_api(request):
    """Role-aware live JSON payload for Provider and Consumer dashboards."""
    predictor = VoltGuardPredictor.get_instance()
    try:
        predictor.ensure_loaded()
        ae_threshold = float(predictor.metadata.get('ae_threshold', 0.5))
    except FileNotFoundError:
        ae_threshold = 0.5

    local_tz = timezone.get_current_timezone()

    if getattr(request.user, 'is_provider', False):
        meters = list(SmartMeter.objects.filter(is_active=True).order_by('meter_code'))
        selected_code = request.GET.get('meter_code', 'ALL')

        if selected_code and selected_code != 'ALL':
            target_meters = [m for m in meters if m.meter_code == selected_code]
        else:
            target_meters = meters

        # Aggregate latest 48 timestamps across target meters
        ts_buckets = defaultdict(lambda: {'actual': 0.0, 'predicted': 0.0, 'ae_err': [], 'is_anom': False})
        recent_qs = (
            TelemetryReading.objects.filter(meter__in=target_meters)
            .select_related('meter')
            .order_by('-timestamp')[: 48 * max(len(target_meters), 1)]
        )
        for r in recent_qs:
            ts_key = r.timestamp.astimezone(local_tz).strftime('%m-%d %H:%M')
            ts_buckets[ts_key]['actual'] += r.actual_kwh
            ts_buckets[ts_key]['predicted'] += r.predicted_kwh
            ts_buckets[ts_key]['ae_err'].append(r.ae_recon_error)
            if r.is_anomaly:
                ts_buckets[ts_key]['is_anom'] = True

        sorted_labels = sorted(ts_buckets.keys())[-48:]
        actual_series = [round(ts_buckets[k]['actual'], 2) for k in sorted_labels]
        predicted_series = [round(ts_buckets[k]['predicted'], 2) for k in sorted_labels]
        ae_series = [
            round(float(np.mean(ts_buckets[k]['ae_err'])), 4) if ts_buckets[k]['ae_err'] else 0.0
            for k in sorted_labels
        ]
        anom_flags = [ts_buckets[k]['is_anom'] for k in sorted_labels]

        total_live_kw = actual_series[-1] if actual_series else 0.0
        predicted_load_kw = predicted_series[-1] if predicted_series else 0.0
        fleet_mape = (
            round(compute_safe_mape(np.array(actual_series), np.array(predicted_series)), 2)
            if actual_series else 0.0
        )

        zone_breakdown = []
        for m in meters:
            latest = m.readings.order_by('-timestamp').first()
            zone_breakdown.append({
                'meter_code': m.meter_code,
                'zone': m.zone,
                'actual_kwh': round(latest.actual_kwh, 2) if latest else 0.0,
                'predicted_kwh': round(latest.predicted_kwh, 2) if latest else 0.0,
                'rated_capacity_kw': m.rated_capacity_kw,
            })

        open_alerts_count = AnomalyAlert.objects.filter(status=AnomalyAlert.STATUS_OPEN).count()
        alerts_qs = AnomalyAlert.objects.select_related('meter', 'reading').order_by('-created_at')[:20]
        alerts_list = [
            {
                'id': a.id,
                'meter_code': a.meter.meter_code,
                'zone': a.meter.zone,
                'timestamp': a.reading.timestamp.astimezone(local_tz).strftime('%Y-%m-%d %H:%M'),
                'actual_kwh': round(a.reading.actual_kwh, 2),
                'predicted_kwh': round(a.reading.predicted_kwh, 2),
                'severity': a.severity,
                'status': a.status,
                'reason': a.reason,
            }
            for a in alerts_qs
        ]

        latest_ts_display = sorted_labels[-1] if sorted_labels else '--'

        return Response({
            'role': 'provider',
            'latest_timestamp': latest_ts_display,
            'kpis': {
                'total_live_load_kw': round(total_live_kw, 2),
                'predicted_load_kw': round(predicted_load_kw, 2),
                'fleet_mape_pct': fleet_mape,
                'open_anomalies': open_alerts_count,
            },
            'series': {
                'labels': sorted_labels,
                'actual': actual_series,
                'predicted': predicted_series,
                'ae_error': ae_series,
                'ae_threshold': round(ae_threshold, 4),
                'is_anomaly': anom_flags,
            },
            'zone_breakdown': zone_breakdown,
            'alerts': alerts_list,
        })

    # Consumer-scoped response: NEVER expose other consumers' meters
    user_meters = list(SmartMeter.objects.filter(owner=request.user, is_active=True).order_by('meter_code'))
    requested_code = request.GET.get('meter_code')
    selected_meter = next((m for m in user_meters if m.meter_code == requested_code), None)
    if selected_meter is None and user_meters:
        selected_meter = user_meters[0]

    if selected_meter is None:
        return Response({
            'role': 'consumer',
            'meters': [],
            'kpis': {
                'live_load_kw': 0.0,
                'expected_baseline_kw': 0.0,
                'estimated_monthly_bill_inr': 0.0,
                'rated_capacity_kw': 50.0,
                'is_peak_hour': False,
                'tariff_rate_inr': 7.50,
            },
            'series': {'labels': [], 'actual': [], 'predicted': [], 'is_anomaly': []},
            'alerts': [],
        })

    readings = list(reversed(list(selected_meter.readings.order_by('-timestamp')[:48])))
    labels = [r.timestamp.astimezone(local_tz).strftime('%m-%d %H:%M') for r in readings]
    actual_series = [round(r.actual_kwh, 2) for r in readings]
    predicted_series = [round(r.predicted_kwh, 2) for r in readings]
    anom_flags = [r.is_anomaly for r in readings]

    latest = readings[-1] if readings else None
    avg_hourly_kwh = float(np.mean(actual_series)) if actual_series else 0.0
    monthly_bill_inr = round(avg_hourly_kwh * 24.0 * 30.0 * selected_meter.tariff_rate_inr, 2)
    current_hour = latest.timestamp.astimezone(local_tz).hour if latest else timezone.localtime().hour
    is_peak_hour = 18 <= current_hour <= 22

    alerts_qs = (
        AnomalyAlert.objects.filter(meter=selected_meter)
        .select_related('reading', 'meter')
        .order_by('-created_at')[:12]
    )
    alerts_list = []
    for a in alerts_qs:
        res = a.reading.residual_kwh
        abs_res = abs(res)
        pred_kwh = a.reading.predicted_kwh
        if res >= 0:
            friendly = (
                f"Unusual +{abs_res:.1f} kWh surge above your expected {pred_kwh:.1f} kWh baseline. "
                f"Check high-draw HVAC/equipment in {a.meter.zone}."
            )
        else:
            friendly = (
                f"Unexpected -{abs_res:.1f} kWh drop below your expected {pred_kwh:.1f} kWh baseline. "
                f"Inspect meter connectivity or tripped circuits in {a.meter.zone}."
            )
        alerts_list.append({
            'id': a.id,
            'meter_code': a.meter.meter_code,
            'timestamp': a.reading.timestamp.astimezone(local_tz).strftime('%Y-%m-%d %H:%M'),
            'actual_kwh': round(a.reading.actual_kwh, 2),
            'predicted_kwh': round(a.reading.predicted_kwh, 2),
            'severity': a.severity,
            'status': a.status,
            'reason': friendly,
            'technical_reason': a.reason,
        })

    return Response({
        'role': 'consumer',
        'selected_meter': selected_meter.meter_code,
        'zone': selected_meter.zone,
        'latest_timestamp': latest.timestamp.astimezone(local_tz).strftime('%m-%d %H:%M') if latest else '--',
        'kpis': {
            'live_load_kw': round(latest.actual_kwh, 2) if latest else 0.0,
            'expected_baseline_kw': round(latest.predicted_kwh, 2) if latest else 0.0,
            'estimated_monthly_bill_inr': monthly_bill_inr,
            'rated_capacity_kw': selected_meter.rated_capacity_kw,
            'is_peak_hour': is_peak_hour,
            'tariff_rate_inr': selected_meter.tariff_rate_inr,
        },
        'series': {
            'labels': labels,
            'actual': actual_series,
            'predicted': predicted_series,
            'is_anomaly': anom_flags,
        },
        'alerts': alerts_list,
    })


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def alert_status_update_api(request, alert_id: int):
    """Allow Providers to transition alert status (open -> acknowledged -> resolved)."""
    if not getattr(request.user, 'is_provider', False):
        return Response({'detail': 'Provider role required.'}, status=status.HTTP_403_FORBIDDEN)

    alert = get_object_or_404(AnomalyAlert, id=alert_id)
    new_status = request.data.get('status')
    valid_statuses = {
        AnomalyAlert.STATUS_OPEN,
        AnomalyAlert.STATUS_ACKNOWLEDGED,
        AnomalyAlert.STATUS_RESOLVED,
    }
    if new_status not in valid_statuses:
        return Response({'detail': 'Invalid alert status.'}, status=status.HTTP_400_BAD_REQUEST)

    alert.status = new_status
    alert.save(update_fields=['status'])
    return Response({'id': alert.id, 'status': alert.status})


@login_required
def export_telemetry_csv(request):
    """Export filtered telemetry & anomaly predictions to CSV (role-scoped)."""
    qs = TelemetryReading.objects.select_related('meter').order_by('-timestamp')
    if not getattr(request.user, 'is_provider', False):
        qs = qs.filter(meter__owner=request.user)

    meter_code = request.GET.get('meter_code')
    if meter_code and meter_code != 'ALL':
        qs = qs.filter(meter__meter_code=meter_code)

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="voltguard_telemetry.csv"'

    writer = csv.writer(response)
    writer.writerow([
        'meter_code', 'zone', 'timestamp', 'actual_kwh', 'predicted_kwh',
        'residual_kwh', 'temp_c', 'humidity', 'iso_score', 'ae_recon_error', 'is_anomaly',
    ])
    for r in qs[:2000]:
        writer.writerow([
            r.meter.meter_code,
            r.meter.zone,
            r.timestamp.isoformat(),
            r.actual_kwh,
            r.predicted_kwh,
            r.residual_kwh,
            r.temp_c,
            r.humidity,
            r.iso_score,
            r.ae_recon_error,
            r.is_anomaly,
        ])
    return response
