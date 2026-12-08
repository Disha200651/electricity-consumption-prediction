from django.conf import settings
from django.db import models


class SmartMeter(models.Model):
    """Represents a physical or simulated smart electricity meter in a grid zone."""

    meter_code = models.CharField(max_length=50, unique=True, db_index=True)
    zone = models.CharField(max_length=120)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='smart_meters',
    )
    rated_capacity_kw = models.FloatField(default=50.0)
    tariff_rate_inr = models.FloatField(default=7.50)
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ['meter_code']

    def __str__(self) -> str:
        return f"{self.meter_code} ({self.zone})"


class TelemetryReading(models.Model):
    """Hourly smart-meter reading with forecast and hybrid anomaly scores."""

    meter = models.ForeignKey(
        SmartMeter,
        on_delete=models.CASCADE,
        related_name='readings',
    )
    timestamp = models.DateTimeField(db_index=True)
    actual_kwh = models.FloatField()
    predicted_kwh = models.FloatField()
    temp_c = models.FloatField()
    humidity = models.FloatField()
    residual_kwh = models.FloatField()
    iso_score = models.FloatField()
    ae_recon_error = models.FloatField()
    is_anomaly = models.BooleanField(default=False, db_index=True)

    class Meta:
        ordering = ['-timestamp']
        unique_together = ('meter', 'timestamp')
        indexes = [
            models.Index(fields=['meter', 'timestamp']),
        ]

    def __str__(self) -> str:
        return f"{self.meter.meter_code} @ {self.timestamp:%Y-%m-%d %H:%M} -> {self.actual_kwh:.2f} kWh"


class AnomalyAlert(models.Model):
    """Actionable anomaly alert linked to a flagged TelemetryReading."""

    SEVERITY_MEDIUM = 'medium'
    SEVERITY_HIGH = 'high'
    SEVERITY_CRITICAL = 'critical'
    SEVERITY_CHOICES = [
        (SEVERITY_MEDIUM, 'Medium'),
        (SEVERITY_HIGH, 'High'),
        (SEVERITY_CRITICAL, 'Critical'),
    ]

    STATUS_OPEN = 'open'
    STATUS_ACKNOWLEDGED = 'acknowledged'
    STATUS_RESOLVED = 'resolved'
    STATUS_CHOICES = [
        (STATUS_OPEN, 'Open'),
        (STATUS_ACKNOWLEDGED, 'Acknowledged'),
        (STATUS_RESOLVED, 'Resolved'),
    ]

    reading = models.OneToOneField(
        TelemetryReading,
        on_delete=models.CASCADE,
        related_name='alert',
    )
    meter = models.ForeignKey(
        SmartMeter,
        on_delete=models.CASCADE,
        related_name='alerts',
    )
    severity = models.CharField(
        max_length=20,
        choices=SEVERITY_CHOICES,
        default=SEVERITY_MEDIUM,
    )
    reason = models.CharField(max_length=500)
    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default=STATUS_OPEN,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.meter.meter_code} - {self.status}"


class ModelEvaluationRun(models.Model):
    """Persisted forecast and anomaly benchmark metrics across time slices."""

    model_name = models.CharField(max_length=60)
    period_slice = models.CharField(max_length=80)
    mae = models.FloatField()
    rmse = models.FloatField()
    mape = models.FloatField()
    anomaly_rate_pct = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at', 'period_slice', 'model_name']

    def __str__(self) -> str:
        return f"{self.model_name} | {self.period_slice} | MAE={self.mae:.3f}"
