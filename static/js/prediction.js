const SAMPLE_MIX = {
  cement: 540,
  slag: 0,
  fly_ash: 0,
  water: 162,
  superplasticizer: 2.5,
  coarse_aggregate: 1040,
  fine_aggregate: 676,
  age: 28,
};

async function populateModels() {
  const select = document.getElementById("model");
  if (!select) return;
  const payload = await fetch("/api/models").then((r) => r.json());
  const models = payload.models || {};
  select.innerHTML = "";
  const entries = Object.entries(models);
  const loadedEntries = entries.filter(([, info]) => info.loaded !== false);
  const preferredKey =
    payload.best_model_key && models[payload.best_model_key]?.loaded !== false
      ? payload.best_model_key
      : loadedEntries.find(([key]) => key === "random_forest")?.[0] || loadedEntries[0]?.[0];
  entries.forEach(([key, info]) => {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = info.loaded === false
      ? `${info.display_name || key} (unavailable on this deployment)`
      : info.display_name || key;
    opt.disabled = info.loaded === false;
    if (key === preferredKey) opt.selected = true;
    select.appendChild(opt);
  });
}

function readForm() {
  const keys = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
  ];
  const body = {};
  keys.forEach((k) => {
    body[k] = document.getElementById(k).value;
  });
  body.model = document.getElementById("model").value;
  return body;
}

function showFormError(message) {
  const box = document.getElementById("form-error");
  box.textContent = message;
  box.classList.remove("d-none");
}

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  if (!form) return;
  populateModels().catch((err) => showFormError(err.message));
  document.getElementById("btn-sample").addEventListener("click", () => {
    Object.entries(SAMPLE_MIX).forEach(([k, v]) => {
      document.getElementById(k).value = v;
    });
  });
  document.getElementById("btn-reset").addEventListener("click", () => {
    form.reset();
    document.getElementById("form-error").classList.add("d-none");
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    document.getElementById("form-error").classList.add("d-none");
    const body = readForm();
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      showFormError(data.error || "Prediction failed.");
      return;
    }
    sessionStorage.setItem("predictionResult", JSON.stringify(data));
    window.location.href = "/results";
  });
});

async function renderStoredResult() {
  const raw = sessionStorage.getItem("predictionResult");
  const err = document.getElementById("result-error");
  if (!raw) {
    err.textContent = "No prediction is stored. Submit a mix on the Predict page.";
    err.classList.remove("d-none");
    return;
  }
  const data = JSON.parse(raw);
  document.getElementById("pred-value").textContent = formatNumber(data.predicted_strength_mpa, 2);
  document.getElementById("model-name").textContent = data.model_display_name || data.model;
  const metrics = data.test_metrics || {};
  document.getElementById("metric-cards").innerHTML = [
    ["RMSE", formatNumber(metrics.rmse, 3)],
    ["MAE", formatNumber(metrics.mae, 3)],
    ["R²", formatNumber(metrics.r2, 3)],
  ]
    .map(
      ([k, v]) =>
        `<div class="col-4"><div class="kpi"><div class="label">${k}</div><div class="value">${v}</div></div></div>`
    )
    .join("");
  document.getElementById("split-label").textContent = metrics.evaluation_split || "";
  const inputs = data.inputs || {};
  document.getElementById("input-table").innerHTML = Object.entries(inputs)
    .map(([k, v]) => `<tr><th>${k.replaceAll("_", " ")}</th><td>${v}</td></tr>`)
    .join("");
  document.getElementById("wc-ratio").textContent =
    data.water_cement_ratio == null ? "undefined (zero cement)" : formatNumber(data.water_cement_ratio, 3);
  document.getElementById("age-days").textContent = data.age_days;
  document.getElementById("interpretation").textContent =
    `The selected model estimates ${formatNumber(data.predicted_strength_mpa, 2)} MPa for this mix at ${data.age_days} days. ` +
    `On the held-out test set the same model had RMSE ${formatNumber(metrics.rmse, 2)} MPa and MAE ${formatNumber(metrics.mae, 2)} MPa. ` +
    `Treat this as a planning estimate. Individual errors can exceed the average.`;
  const warnHost = document.getElementById("warnings");
  if (data.warnings && data.warnings.length) {
    warnHost.innerHTML = `<div class="alert alert-warning"><strong>Out-of-distribution warnings</strong><ul>${data.warnings
      .map((w) => `<li>${w}</li>`)
      .join("")}</ul></div>`;
  }
  try {
    const dash = await fetch("/api/dashboard").then((r) => r.json());
    drawPredictionHistogram(dash.strength_histogram, data.predicted_strength_mpa);
  } catch (e) {
    /* histogram is optional if metadata missing */
  }
}
