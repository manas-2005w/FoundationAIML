const PALETTE = ["#1d4ed8", "#0f766e", "#b45309", "#7c3aed", "#b91c1c", "#0369a1", "#15803d"];

function destroyChart(id) {
  const existing = Chart.getChart(id);
  if (existing) existing.destroy();
}

async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `Request failed (${res.status})`);
  }
  return res.json();
}

function residualHistogram(residuals, bins = 18) {
  if (!residuals || !residuals.length) return { labels: [], counts: [] };
  const min = Math.min(...residuals);
  const max = Math.max(...residuals);
  const width = (max - min) / bins || 1;
  const counts = Array(bins).fill(0);
  const labels = [];
  for (let i = 0; i < bins; i += 1) {
    labels.push((min + width * i).toFixed(1));
  }
  residuals.forEach((v) => {
    let idx = Math.floor((v - min) / width);
    if (idx >= bins) idx = bins - 1;
    if (idx < 0) idx = 0;
    counts[idx] += 1;
  });
  return { labels, counts };
}

function renderHeatmap(correlation) {
  const keys = Object.keys(correlation || {});
  const host = document.getElementById("heatmap");
  if (!host || !keys.length) return;
  const size = keys.length + 1;
  host.className = "heatmap-grid";
  host.style.gridTemplateColumns = `repeat(${size}, minmax(52px, 1fr))`;
  host.innerHTML = "";
  const header = document.createElement("div");
  header.textContent = "";
  host.appendChild(header);
  keys.forEach((k) => {
    const cell = document.createElement("div");
    cell.className = "heat-cell";
    cell.textContent = k.replaceAll("_", " ");
    host.appendChild(cell);
  });
  keys.forEach((row) => {
    const label = document.createElement("div");
    label.className = "heat-cell";
    label.textContent = row.replaceAll("_", " ");
    host.appendChild(label);
    keys.forEach((col) => {
      const v = correlation[row][col];
      const cell = document.createElement("div");
      cell.className = "heat-cell";
      const t = (v + 1) / 2;
      cell.style.background = `rgba(29, 78, 216, ${0.15 + 0.7 * Math.abs(v)})`;
      cell.textContent = Number(v).toFixed(2);
      cell.style.opacity = 0.45 + t * 0.55;
      host.appendChild(cell);
    });
  });
}

async function loadDashboard() {
  const data = await fetchJSON("/api/dashboard");
  const kpi = [
    ["Total dataset records", data.n_records],
    ["Input features", data.n_features],
    ["Best performing model", data.best_model],
    ["Best model RMSE (MPa)", formatNumber(data.best_rmse, 3)],
    ["Best model R²", formatNumber(data.best_r2, 3)],
  ];
  const row = document.getElementById("kpi-row");
  row.innerHTML = kpi
    .map(
      ([label, value]) =>
        `<div class="col-6 col-lg"><div class="kpi"><div class="label">${label}</div><div class="value">${value}</div></div></div>`
    )
    .join("");
  document.getElementById("split-note").textContent = data.evaluation_split || "";

  const hist = data.strength_histogram || { counts: [], edges: [] };
  const labels = (hist.edges || []).slice(0, -1).map((e, i) => `${Number(e).toFixed(0)}–${Number(hist.edges[i + 1]).toFixed(0)}`);
  destroyChart("chart-strength");
  new Chart(document.getElementById("chart-strength"), {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "Records", data: hist.counts, backgroundColor: "#1d4ed8" }],
    },
    options: { plugins: { legend: { display: false } } },
  });

  const models = Object.entries(data.models || {});
  destroyChart("chart-models");
  new Chart(document.getElementById("chart-models"), {
    type: "bar",
    data: {
      labels: models.map(([, m]) => m.display_name),
      datasets: [{ label: "RMSE", data: models.map(([, m]) => m.rmse), backgroundColor: PALETTE }],
    },
    options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { maxRotation: 40 } } } },
  });

  const imp = data.rf_feature_importance || {};
  destroyChart("chart-importance");
  new Chart(document.getElementById("chart-importance"), {
    type: "bar",
    data: {
      labels: Object.keys(imp),
      datasets: [{ label: "Importance", data: Object.values(imp), backgroundColor: "#0f766e" }],
    },
    options: { indexAxis: "y", plugins: { legend: { display: false } } },
  });

  const preview = data.test_preview || {};
  destroyChart("chart-avp");
  new Chart(document.getElementById("chart-avp"), {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Test points",
          data: (preview.y_true || []).map((y, i) => ({ x: y, y: preview.y_pred_best[i] })),
          backgroundColor: "rgba(29,78,216,0.45)",
        },
      ],
    },
    options: {
      scales: {
        x: { title: { display: true, text: "Actual (MPa)" } },
        y: { title: { display: true, text: "Predicted (MPa)" } },
      },
    },
  });

  const rh = residualHistogram(preview.residuals_best || []);
  destroyChart("chart-resid");
  new Chart(document.getElementById("chart-resid"), {
    type: "bar",
    data: { labels: rh.labels, datasets: [{ label: "Count", data: rh.counts, backgroundColor: "#0f766e" }] },
    options: { plugins: { legend: { display: false } } },
  });

  renderHeatmap(data.correlation);

  const stats = data.descriptive_stats || {};
  const strength = stats.strength || {};
  document.getElementById("dataset-overview").innerHTML = `
    <h2 class="h5">Dataset overview</h2>
    <p>Official UCI records after load: <strong>${data.n_records}</strong>. Strength mean ${formatNumber(strength.mean)} MPa,
    std ${formatNumber(strength.std)} MPa, min ${formatNumber(strength.min)} MPa, max ${formatNumber(strength.max)} MPa.</p>
    <p class="mb-0">Outliers in water and superplasticizer were identified with the IQR rule and retained: they can represent high-performance or special mix designs rather than data-entry errors.</p>
  `;
}

async function loadModelComparison() {
  const payload = await fetchJSON("/api/models");
  document.getElementById("eval-split").textContent = payload.evaluation_split || "";
  const models = Object.entries(payload.models || {}).map(([key, m]) => ({ key, ...m }));
  models.sort((a, b) => (a.rmse ?? 99) - (b.rmse ?? 99));
  const tbody = document.querySelector("#metrics-table tbody");
  tbody.innerHTML = models
    .map(
      (m) => `<tr>
        <td>${m.display_name || m.key}${m.key === payload.best_model_key ? ' <span class="badge text-bg-success">Best test RMSE</span>' : ""}</td>
        <td>${formatNumber(m.rmse, 3)}</td>
        <td>${formatNumber(m.mae, 3)}</td>
        <td>${formatNumber(m.r2, 3)}</td>
        <td>${m.loaded ? "Yes" : "No"}</td>
      </tr>`
    )
    .join("");
  const best = models.find((m) => m.key === payload.best_model_key);
  document.getElementById("best-banner").innerHTML = best
    ? `<strong>Best model on the held-out test set:</strong> ${best.display_name} (RMSE ${formatNumber(best.rmse, 3)} MPa). Rankings are not assumed in advance.`
    : "Train models to populate comparison metrics.";

  const labels = models.map((m) => m.display_name || m.key);
  const makeBar = (canvasId, values, label) => {
    destroyChart(canvasId);
    new Chart(document.getElementById(canvasId), {
      type: "bar",
      data: { labels, datasets: [{ label, data: values, backgroundColor: PALETTE }] },
      options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { maxRotation: 50 } } } },
    });
  };
  makeBar("cmp-rmse", models.map((m) => m.rmse), "RMSE");
  makeBar("cmp-mae", models.map((m) => m.mae), "MAE");
  makeBar("cmp-r2", models.map((m) => m.r2), "R²");
}

function drawPredictionHistogram(hist, prediction) {
  const labels = (hist.edges || []).slice(0, -1).map((e, i) => `${Number(e).toFixed(0)}`);
  destroyChart("hist-chart");
  new Chart(document.getElementById("hist-chart"), {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "Historical strength", data: hist.counts, backgroundColor: "#93c5fd" }],
    },
    options: {
      plugins: {
        legend: { display: false },
        annotation: undefined,
      },
    },
    plugins: [
      {
        id: "predLine",
        afterDraw(chart) {
          if (prediction == null || !hist.edges) return;
          const xScale = chart.scales.x;
          const yScale = chart.scales.y;
          const min = hist.edges[0];
          const max = hist.edges[hist.edges.length - 1];
          const t = (prediction - min) / (max - min);
          const x = xScale.left + t * (xScale.right - xScale.left);
          const ctx = chart.ctx;
          ctx.save();
          ctx.strokeStyle = "#b91c1c";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(x, yScale.top);
          ctx.lineTo(x, yScale.bottom);
          ctx.stroke();
          ctx.fillStyle = "#b91c1c";
          ctx.fillText("Prediction", x + 4, yScale.top + 12);
          ctx.restore();
        },
      },
    ],
  });
}
