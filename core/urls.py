from django.urls import path
from . import views

urlpatterns = [
    path('', views.home_redirect_view, name='home'),
    path('provider/dashboard/', views.provider_dashboard_view, name='provider_dashboard'),
    path('consumer/dashboard/', views.consumer_dashboard_view, name='consumer_dashboard'),
    path('analytics/', views.model_analytics_view, name='model_analytics'),
    path('api/telemetry/ingest/', views.telemetry_ingest_api, name='api_telemetry_ingest'),
    path('api/telemetry/simulate-step/', views.simulate_step_api, name='api_simulate_step'),
    path('api/dashboard/live/', views.dashboard_live_api, name='api_dashboard_live'),
    path('api/alerts/<int:alert_id>/status/', views.alert_status_update_api, name='api_alert_status'),
    path('api/export/telemetry.csv', views.export_telemetry_csv, name='export_telemetry_csv'),
]
