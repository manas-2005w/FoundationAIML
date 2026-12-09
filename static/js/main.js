function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toFixed(digits);
}

function chartDefaults() {
  if (!window.Chart) return;
  Chart.defaults.font.family = "'IBM Plex Sans', system-ui, sans-serif";
  Chart.defaults.color = "#334155";
}

document.addEventListener("DOMContentLoaded", chartDefaults);
