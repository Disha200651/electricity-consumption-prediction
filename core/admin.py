from django.contrib import admin
from .models import AnomalyAlert, ModelEvaluationRun, SmartMeter, TelemetryReading


@admin.register(SmartMeter)
class SmartMeterAdmin(admin.ModelAdmin):
    list_display = ('meter_code', 'zone', 'owner', 'rated_capacity_kw', 'tariff_rate_inr', 'is_active')
    list_filter = ('zone', 'is_active')
    search_fields = ('meter_code', 'zone', 'owner__username')


@admin.register(TelemetryReading)
class TelemetryReadingAdmin(admin.ModelAdmin):
    list_display = (
        'meter', 'timestamp', 'actual_kwh', 'predicted_kwh',
        'residual_kwh', 'ae_recon_error', 'is_anomaly',
    )
    list_filter = ('is_anomaly', 'meter')
    date_hierarchy = 'timestamp'


@admin.register(AnomalyAlert)
class AnomalyAlertAdmin(admin.ModelAdmin):
    list_display = ('meter', 'severity', 'status', 'reason', 'created_at')
    list_filter = ('severity', 'status', 'meter')
    search_fields = ('reason', 'meter__meter_code')


@admin.register(ModelEvaluationRun)
class ModelEvaluationRunAdmin(admin.ModelAdmin):
    list_display = ('model_name', 'period_slice', 'mae', 'rmse', 'mape', 'anomaly_rate_pct', 'created_at')
    list_filter = ('model_name', 'period_slice')
