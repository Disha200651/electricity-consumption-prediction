(function () {
  function getCookie(name) {
    const value = `; ${document.cookie}`;
    const parts = value.split(`; ${name}=`);
    if (parts.length === 2) return parts.pop().split(';').shift();
    return '';
  }

  const csrfToken = getCookie('csrftoken');
  let autoStreamEnabled = true;
  let pollTimer = null;

  let loadChart = null;
  let aeChart = null;
  let zoneChart = null;
  let gaugeChart = null;

  const dashboardMode = document.body.dataset.dashboardMode || '';

  function initProviderCharts() {
    const loadCtx = document.getElementById('providerLoadChart');
    const aeCtx = document.getElementById('providerAeChart');
    const zoneCtx = document.getElementById('providerZoneChart');

    if (loadCtx) {
      loadChart = new Chart(loadCtx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: 'Actual Load (kWh)',
              data: [],
              borderColor: '#2563eb',
              backgroundColor: 'rgba(37, 99, 235, 0.1)',
              borderWidth: 2.5,
              tension: 0.3,
              fill: true,
              pointRadius: [],
              pointBackgroundColor: [],
            },
            {
              label: 'XGBoost Predicted (kWh)',
              data: [],
              borderColor: '#10b981',
              borderDash: [5, 4],
              borderWidth: 2,
              tension: 0.3,
              fill: false,
              pointRadius: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          scales: {
            x: { grid: { display: false }, ticks: { maxTicksLimit: 10 } },
            y: { beginAtZero: false, title: { display: true, text: 'kWh' } },
          },
        },
      });
    }

    if (aeCtx) {
      aeChart = new Chart(aeCtx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: 'Autoencoder Recon Error',
              data: [],
              borderColor: '#f59e0b',
              backgroundColor: 'rgba(245, 158, 11, 0.14)',
              borderWidth: 2,
              tension: 0.25,
              fill: true,
              pointRadius: 2,
            },
            {
              label: '99.0% Threshold',
              data: [],
              borderColor: '#ef4444',
              borderDash: [6, 4],
              borderWidth: 1.8,
              pointRadius: 0,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          layout: { padding: { top: 12 } },
          scales: {
            x: { grid: { display: false }, ticks: { maxTicksLimit: 8 } },
            y: { beginAtZero: true, grace: '20%' },
          },
        },
      });
    }

    if (zoneCtx) {
      zoneChart = new Chart(zoneCtx, {
        type: 'bar',
        data: {
          labels: [],
          datasets: [
            {
              label: 'Live Consumption (kWh)',
              data: [],
              backgroundColor: ['#2563eb', '#0ea5e9', '#10b981'],
              borderRadius: 8,
            },
            {
              label: 'Predicted (kWh)',
              data: [],
              backgroundColor: 'rgba(148, 163, 184, 0.45)',
              borderRadius: 8,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: { y: { beginAtZero: true } },
        },
      });
    }
  }

  function initConsumerCharts() {
    const loadCtx = document.getElementById('consumerLoadChart');
    const gaugeCtx = document.getElementById('consumerGaugeChart');

    if (loadCtx) {
      loadChart = new Chart(loadCtx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: 'Actual Usage (kWh)',
              data: [],
              borderColor: '#2563eb',
              backgroundColor: 'rgba(37, 99, 235, 0.1)',
              borderWidth: 2.5,
              tension: 0.3,
              fill: true,
              pointRadius: [],
              pointBackgroundColor: [],
            },
            {
              label: 'Expected Baseline (kWh)',
              data: [],
              borderColor: '#10b981',
              borderDash: [5, 4],
              borderWidth: 2,
              tension: 0.3,
              fill: false,
              pointRadius: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          scales: {
            x: { grid: { display: false }, ticks: { maxTicksLimit: 10 } },
            y: { beginAtZero: false, title: { display: true, text: 'kWh' } },
          },
        },
      });
    }

    if (gaugeCtx) {
      gaugeChart = new Chart(gaugeCtx, {
        type: 'doughnut',
        data: {
          labels: ['Live Consumption (kWh)', 'Remaining Capacity (kWh)'],
          datasets: [
            {
              data: [0, 50],
              backgroundColor: ['#2563eb', '#e2e8f0'],
              borderWidth: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          rotation: -90,
          circumference: 180,
          cutout: '72%',
          plugins: { legend: { display: false } },
        },
      });
    }
  }

  function renderProviderData(data) {
    const k = data.kpis;
    document.getElementById('kpiTotalLoad').textContent = `${k.total_live_load_kw.toFixed(2)} kWh`;
    document.getElementById('kpiPredictedLoad').textContent = `${k.predicted_load_kw.toFixed(2)} kWh`;
    document.getElementById('kpiFleetMape').textContent = `${k.fleet_mape_pct.toFixed(2)}%`;
    document.getElementById('kpiOpenAnomalies').textContent = k.open_anomalies;

    const simTsEl = document.getElementById('simLatestTs');
    if (simTsEl && data.latest_timestamp) {
      simTsEl.textContent = data.latest_timestamp;
    }

    if (loadChart) {
      loadChart.data.labels = data.series.labels;
      loadChart.data.datasets[0].data = data.series.actual;
      loadChart.data.datasets[1].data = data.series.predicted;
      loadChart.data.datasets[0].pointRadius = data.series.is_anomaly.map((f) => (f ? 5 : 1.5));
      loadChart.data.datasets[0].pointBackgroundColor = data.series.is_anomaly.map((f) =>
        f ? '#ef4444' : '#2563eb'
      );
      loadChart.update('none');
    }

    if (aeChart) {
      const aeValues = data.series.ae_error || [];
      const maxSpike = aeValues.length ? Math.max(...aeValues) : 0;
      const threshold = data.series.ae_threshold || 0.5;
      aeChart.options.scales.y.suggestedMax = Math.ceil(Math.max(threshold * 2, maxSpike * 1.2));
      aeChart.data.labels = data.series.labels;
      aeChart.data.datasets[0].data = aeValues;
      aeChart.data.datasets[1].data = data.series.labels.map(() => threshold);
      aeChart.update('none');
    }

    if (zoneChart && data.zone_breakdown) {
      zoneChart.data.labels = data.zone_breakdown.map((z) => z.meter_code);
      zoneChart.data.datasets[0].data = data.zone_breakdown.map((z) => z.actual_kwh);
      zoneChart.data.datasets[1].data = data.zone_breakdown.map((z) => z.predicted_kwh);
      zoneChart.update('none');
    }

    const tbody = document.getElementById('providerAlertsBody');
    if (tbody) {
      if (!data.alerts || data.alerts.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#64748b;">No anomaly alerts recorded yet.</td></tr>';
      } else {
        tbody.innerHTML = data.alerts
          .map((a) => {
            const ackBtn =
              a.status === 'open'
                ? `<button class="btn btn-outline btn-sm" onclick="window.updateAlertStatus(${a.id}, 'acknowledged')">Acknowledge</button>`
                : '';
            const resBtn =
              a.status !== 'resolved'
                ? `<button class="btn btn-success btn-sm" onclick="window.updateAlertStatus(${a.id}, 'resolved')">Resolve</button>`
                : '<span style="color:#10b981;font-weight:600;font-size:0.78rem;">Done</span>';
            return `
              <tr>
                <td><strong>${a.meter_code}</strong><br><span style="color:#64748b;font-size:0.76rem;">${a.zone}</span></td>
                <td>${a.timestamp}</td>
                <td>${a.actual_kwh} / ${a.predicted_kwh} kWh</td>
                <td><span class="badge badge-${a.severity}">${a.severity}</span></td>
                <td><span class="badge badge-${a.status}">${a.status}</span></td>
                <td style="max-width:340px;">${a.reason}</td>
                <td style="white-space:nowrap;">${ackBtn} ${resBtn}</td>
              </tr>
            `;
          })
          .join('');
      }
    }
  }

  function renderConsumerData(data) {
    const k = data.kpis;
    document.getElementById('kpiConsumerLive').textContent = `${k.live_load_kw.toFixed(2)} kWh`;
    document.getElementById('kpiConsumerExpected').textContent = `${k.expected_baseline_kw.toFixed(2)} kWh`;
    document.getElementById('kpiConsumerBill').textContent = `₹${k.estimated_monthly_bill_inr.toLocaleString('en-IN')}`;
    document.getElementById('consumerGaugeText').textContent = `${k.live_load_kw.toFixed(1)} / ${k.rated_capacity_kw} kWh (1h interval)`;

    const simTsEl = document.getElementById('simLatestTs');
    if (simTsEl && data.latest_timestamp) {
      simTsEl.textContent = data.latest_timestamp;
    }

    const peakBanner = document.getElementById('peakAdvisoryBanner');
    if (peakBanner) {
      peakBanner.style.display = k.is_peak_hour ? 'flex' : 'none';
    }

    if (gaugeChart) {
      const rem = Math.max(k.rated_capacity_kw - k.live_load_kw, 0);
      gaugeChart.data.datasets[0].data = [k.live_load_kw, rem];
      gaugeChart.data.datasets[0].backgroundColor = [
        k.live_load_kw > k.rated_capacity_kw * 0.85 ? '#ef4444' : '#2563eb',
        '#e2e8f0',
      ];
      gaugeChart.update('none');
    }

    if (loadChart) {
      loadChart.data.labels = data.series.labels;
      loadChart.data.datasets[0].data = data.series.actual;
      loadChart.data.datasets[1].data = data.series.predicted;
      loadChart.data.datasets[0].pointRadius = data.series.is_anomaly.map((f) => (f ? 5 : 1.5));
      loadChart.data.datasets[0].pointBackgroundColor = data.series.is_anomaly.map((f) =>
        f ? '#ef4444' : '#2563eb'
      );
      loadChart.update('none');
    }

    const tbody = document.getElementById('consumerAlertsBody');
    if (tbody) {
      if (!data.alerts || data.alerts.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:#64748b;">No anomalies detected on your meter.</td></tr>';
      } else {
        tbody.innerHTML = data.alerts
          .map((a) => {
            const techDetail = a.technical_reason
              ? `<details style="margin-top:0.25rem;font-size:0.75rem;color:#64748b;"><summary style="cursor:pointer;">Technical score details</summary><span>${a.technical_reason}</span></details>`
              : '';
            return `
            <tr>
              <td>${a.timestamp}</td>
              <td>${a.actual_kwh} kWh (Expected ${a.predicted_kwh} kWh)</td>
              <td><span class="badge badge-${a.severity}">${a.severity}</span></td>
              <td><span class="badge badge-${a.status}">${a.status}</span></td>
              <td>${a.reason}${techDetail}</td>
            </tr>
          `;
          })
          .join('');
      }
    }
  }

  async function fetchLiveDashboard() {
    const meterSelect = document.getElementById('meterFilterSelect');
    const meterParam = meterSelect ? `?meter_code=${encodeURIComponent(meterSelect.value)}` : '';
    try {
      const resp = await fetch(`/api/dashboard/live/${meterParam}`, { credentials: 'same-origin' });
      if (resp.status === 401 || resp.status === 403) {
        autoStreamEnabled = false;
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
        window.location.href = '/accounts/login/';
        return;
      }
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.role === 'provider') {
        renderProviderData(data);
      } else if (data.role === 'consumer') {
        renderConsumerData(data);
      }
    } catch (err) {
      console.error('Live dashboard poll error:', err);
    }
  }

  window.triggerSimulateStep = async function (faultType) {
    const meterSelect = document.getElementById('meterFilterSelect');
    const meterCode = meterSelect && meterSelect.value !== 'ALL' ? meterSelect.value : null;
    try {
      const resp = await fetch('/api/telemetry/simulate-step/', {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': csrfToken,
        },
        body: JSON.stringify({ fault_type: faultType, meter_code: meterCode }),
      });
      if (resp.ok) {
        await fetchLiveDashboard();
      }
    } catch (err) {
      console.error('Simulate step failed:', err);
    }
  };

  window.updateAlertStatus = async function (alertId, newStatus) {
    try {
      const resp = await fetch(`/api/alerts/${alertId}/status/`, {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': csrfToken,
        },
        body: JSON.stringify({ status: newStatus }),
      });
      if (resp.ok) {
        await fetchLiveDashboard();
      }
    } catch (err) {
      console.error('Alert update failed:', err);
    }
  };

  function setupControls() {
    const toggleBtn = document.getElementById('toggleAutoStreamBtn');
    const liveDot = document.getElementById('liveStatusDot');
    const liveText = document.getElementById('liveStatusText');

    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => {
        autoStreamEnabled = !autoStreamEnabled;
        if (autoStreamEnabled) {
          toggleBtn.textContent = 'Auto-Stream: ON';
          toggleBtn.classList.remove('btn-outline');
          toggleBtn.classList.add('btn-primary');
          if (liveDot) liveDot.classList.remove('paused');
          if (liveText) liveText.textContent = 'Live Polling (2.5s)';
          fetchLiveDashboard();
        } else {
          toggleBtn.textContent = 'Auto-Stream: OFF';
          toggleBtn.classList.remove('btn-primary');
          toggleBtn.classList.add('btn-outline');
          if (liveDot) liveDot.classList.add('paused');
          if (liveText) liveText.textContent = 'Polling Paused';
        }
      });
    }

    const meterSelect = document.getElementById('meterFilterSelect');
    if (meterSelect) {
      meterSelect.addEventListener('change', () => {
        fetchLiveDashboard();
      });
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    if (dashboardMode === 'provider') {
      initProviderCharts();
      setupControls();
      fetchLiveDashboard();
      pollTimer = setInterval(() => {
        if (autoStreamEnabled) fetchLiveDashboard();
      }, 2500);
    } else if (dashboardMode === 'consumer') {
      initConsumerCharts();
      setupControls();
      fetchLiveDashboard();
      pollTimer = setInterval(() => {
        if (autoStreamEnabled) fetchLiveDashboard();
      }, 2500);
    }
  });
})();
