const state = {
  diseases: [],
  activeKey: null,
  schema: null,
  modelCard: null,
  lastResult: null,
  history: [],
};

const els = {
  nav: document.getElementById("disease-nav"),
  apiDot: document.getElementById("api-dot"),
  apiStatusText: document.getElementById("api-status-text"),
  headerMeta: document.getElementById("header-meta"),
  title: document.getElementById("disease-title"),
  desc: document.getElementById("disease-desc"),
  errorBanner: document.getElementById("error-banner"),
  errorText: document.getElementById("error-text"),
  errorClose: document.getElementById("error-close"),
  form: document.getElementById("prediction-form"),
  formFields: document.getElementById("form-fields"),
  btnSample: document.getElementById("btn-sample"),
  btnReset: document.getElementById("btn-reset"),
  btnSubmit: document.getElementById("btn-submit"),
  resultEmpty: document.getElementById("result-empty"),
  resultLoading: document.getElementById("result-loading"),
  resultContent: document.getElementById("result-content"),
  step1: document.getElementById("step-1"),
  step2: document.getElementById("step-2"),
  step3: document.getElementById("step-3"),
  resultModelTag: document.getElementById("result-model-tag"),
  resultBanner: document.getElementById("result-banner"),
  resultLabel: document.getElementById("result-label"),
  resultRisk: document.getElementById("result-risk"),
  resultProb: document.getElementById("result-prob"),
  gaugeArc: document.getElementById("gauge-arc"),
  gaugeThresholdLine: document.getElementById("gauge-threshold-line"),
  resultThreshold: document.getElementById("result-threshold"),
  driftBox: document.getElementById("drift-box"),
  driftList: document.getElementById("drift-list"),
  topFeaturesBody: document.getElementById("top-features-body"),
  btnCopyResult: document.getElementById("btn-copy-result"),
  btnDownloadJson: document.getElementById("btn-download-json"),
  historyCard: document.getElementById("history-card"),
  historyList: document.getElementById("history-list"),
  btnClearHistory: document.getElementById("btn-clear-history"),
  modelKpis: document.getElementById("model-kpis"),
  gapBadge: document.getElementById("gap-badge"),
  trainTestBody: document.getElementById("train-test-body"),
  confusionGrid: document.getElementById("confusion-grid"),
  importanceBars: document.getElementById("importance-bars"),
  apiExampleCode: document.getElementById("api-example-code"),
  btnCopyCurl: document.getElementById("btn-copy-curl"),
};

function showError(msg) {
  els.errorText.textContent = msg;
  els.errorBanner.classList.remove("hidden");
}

function hideError() {
  els.errorBanner.classList.add("hidden");
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function renderSidebar() {
  els.nav.innerHTML = "";
  state.diseases.forEach((d) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `nav-item ${d.key === state.activeKey ? "active" : ""}`;
    btn.innerHTML = `<span>${d.display_name.replace(" Prediction", "").replace(" Classification", "")}</span>
      <span class="nav-count">${d.num_features}f</span>`;
    btn.addEventListener("click", () => selectDisease(d.key));
    els.nav.appendChild(btn);
  });
}

function renderFormFields(schema, useDefaults = true) {
  els.formFields.innerHTML = "";
  schema.features.forEach((f) => {
    const group = document.createElement("div");
    group.className = "field-group";

    const label = document.createElement("label");
    label.setAttribute("for", `field-${f.name}`);
    label.textContent = f.label;
    group.appendChild(label);

    if (f.dtype === "category" && Array.isArray(f.choices)) {
      const sel = document.createElement("select");
      sel.id = `field-${f.name}`;
      sel.name = f.name;
      f.choices.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        if (useDefaults && String(f.default) === c) opt.selected = true;
        sel.appendChild(opt);
      });
      group.appendChild(sel);
    } else {
      const input = document.createElement("input");
      input.id = `field-${f.name}`;
      input.name = f.name;
      input.type = "number";
      input.step = f.dtype === "int" ? "1" : "any";
      input.required = true;
      if (useDefaults && f.default !== null && f.default !== undefined) {
        input.value = f.default;
      }
      group.appendChild(input);
    }

    const help = document.createElement("span");
    help.className = "field-help";
    const rangeTxt =
      f.min_val !== null && f.max_val !== null ? ` (${f.min_val}–${f.max_val})` : "";
    help.textContent = `${f.description}${rangeTxt}`;
    group.appendChild(help);

    els.formFields.appendChild(group);
  });
}

function updateGauge(probability, threshold, riskLevel) {
  const arcLength = Math.PI * 80; // ~251.33
  const clamped = Math.min(Math.max(probability, 0), 1);
  els.gaugeArc.style.strokeDashoffset = String(arcLength * (1 - clamped));

  const colorMap = {
    Low: "#146c3e",
    Moderate: "#c77700",
    High: "#a61d24",
  };
  els.gaugeArc.style.stroke = colorMap[riskLevel] || "#0d6e60";

  // Position threshold tick mark along the semicircle (angle PI -> 0)
  const angle = Math.PI * (1 - Math.min(Math.max(threshold, 0), 1));
  const cx = 100;
  const cy = 100;
  const rInner = 69;
  const rOuter = 91;
  els.gaugeThresholdLine.setAttribute("x1", String(cx + rInner * Math.cos(angle)));
  els.gaugeThresholdLine.setAttribute("y1", String(cy - rInner * Math.sin(angle)));
  els.gaugeThresholdLine.setAttribute("x2", String(cx + rOuter * Math.cos(angle)));
  els.gaugeThresholdLine.setAttribute("y2", String(cy - rOuter * Math.sin(angle)));
}

function renderHistory() {
  if (state.history.length === 0) {
    els.historyCard.classList.add("hidden");
    return;
  }
  els.historyCard.classList.remove("hidden");
  els.historyList.innerHTML = state.history
    .map(
      (item) => `<div class="history-row">
        <div><strong>${item.disease}</strong> &middot; ${item.label}</div>
        <div class="mono">${(item.probability * 100).toFixed(1)}% (${item.risk_level})</div>
      </div>`
    )
    .join("");
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runProcessingAnimation() {
  const steps = [els.step1, els.step2, els.step3];
  steps.forEach((s) => s.classList.remove("active", "done"));

  els.resultEmpty.classList.add("hidden");
  els.resultContent.classList.add("hidden");
  els.resultLoading.classList.remove("hidden");

  steps[0].classList.add("active");
  await delay(180);
  steps[0].classList.remove("active");
  steps[0].classList.add("done");

  steps[1].classList.add("active");
  await delay(180);
  steps[1].classList.remove("active");
  steps[1].classList.add("done");

  steps[2].classList.add("active");
  await delay(180);
}

function renderResult(res) {
  state.lastResult = {
    ...res,
    exported_at_utc: new Date().toISOString(),
  };
  els.resultLoading.classList.add("hidden");
  els.resultEmpty.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  els.resultModelTag.textContent = res.model_name;
  els.resultLabel.textContent = res.label;
  els.resultRisk.textContent = `${res.risk_level} Risk`;
  els.resultBanner.className = `result-banner ${res.risk_level.toLowerCase()}`;

  const pct = Math.min(Math.max(res.probability * 100, 0), 100);
  els.resultProb.textContent = `${pct.toFixed(1)}%`;
  els.resultThreshold.textContent = res.threshold.toFixed(2);
  updateGauge(res.probability, res.threshold, res.risk_level);

  if (res.drift_warnings && res.drift_warnings.length > 0) {
    els.driftBox.classList.remove("hidden");
    els.driftList.innerHTML = res.drift_warnings.map((w) => `<li>${w}</li>`).join("");
  } else {
    els.driftBox.classList.add("hidden");
    els.driftList.innerHTML = "";
  }

  els.topFeaturesBody.innerHTML = res.top_features
    .map((f) => {
      const impPct = (Number(f.local_impact || 0) * 100).toFixed(1);
      const sign = Number(f.local_impact || 0) > 0 ? "+" : "";
      return `<tr>
        <td>${f.feature}</td>
        <td class="mono">${f.value ?? "—"}</td>
        <td class="mono">${sign}${impPct}%</td>
      </tr>`;
    })
    .join("");

  state.history.unshift({
    disease: res.display_name.replace(" Prediction", "").replace(" Classification", ""),
    label: res.label,
    probability: res.probability,
    risk_level: res.risk_level,
  });
  state.history = state.history.slice(0, 5);
  renderHistory();
}

function renderModelCard(card) {
  const m = card.test_metrics || {};
  els.modelKpis.innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Winning Model</div><div class="kpi-value">${card.best_model_name}</div></div>
    <div class="kpi-card"><div class="kpi-label">Test ROC-AUC</div><div class="kpi-value">${Number(m.roc_auc || 0).toFixed(4)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Test F1 Score</div><div class="kpi-value">${Number(m.f1 || 0).toFixed(4)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Calibration</div><div class="kpi-value">${card.calibration_method}</div></div>
  `;

  const gap = card.generalization_gap || {};
  if (gap.roc_auc_gap !== undefined) {
    els.gapBadge.textContent = `ROC-AUC Gap: ${gap.roc_auc_gap >= 0 ? "+" : ""}${gap.roc_auc_gap.toFixed(4)}`;
  } else {
    els.gapBadge.textContent = `Threshold: ${card.optimal_threshold}`;
  }

  const trainM = card.train_metrics || {};
  const metricKeys = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "brier_score", "log_loss", "mcc"];
  els.trainTestBody.innerHTML = metricKeys
    .filter((k) => k in m)
    .map(
      (k) => `<tr>
        <td>${k}</td>
        <td class="mono">${trainM[k] !== undefined ? Number(trainM[k]).toFixed(4) : "—"}</td>
        <td class="mono">${Number(m[k]).toFixed(4)}</td>
      </tr>`
    )
    .join("");

  const cm = m.confusion_matrix;
  if (Array.isArray(cm) && cm.length === 2) {
    const [[tn, fp], [fn, tp]] = cm;
    els.confusionGrid.innerHTML = `
      <div class="cm-cell cm-diag"><div class="cm-num">${tn}</div><div class="cm-label">True Negative</div></div>
      <div class="cm-cell"><div class="cm-num">${fp}</div><div class="cm-label">False Positive</div></div>
      <div class="cm-cell"><div class="cm-num">${fn}</div><div class="cm-label">False Negative</div></div>
      <div class="cm-cell cm-diag"><div class="cm-num">${tp}</div><div class="cm-label">True Positive</div></div>
    `;
  } else {
    els.confusionGrid.innerHTML = `<div class="empty-state">No confusion matrix available.</div>`;
  }

  const top = card.top_features || [];
  const maxImp = Math.max(...top.map((t) => Math.abs(t.importance_mean)), 0.001);
  els.importanceBars.innerHTML = top
    .map((t) => {
      const width = Math.max(2, (Math.max(t.importance_mean, 0) / maxImp) * 100);
      return `<div class="imp-row">
        <span>${t.feature}</span>
        <div class="imp-bar-bg"><div class="imp-bar-fill" style="width:${width}%"></div></div>
        <span class="mono">${Number(t.importance_mean).toFixed(4)}</span>
      </div>`;
    })
    .join("");
}

function renderApiExample(schema) {
  const samplePayload = {};
  schema.features.forEach((f) => {
    samplePayload[f.name] = f.default;
  });
  els.apiExampleCode.textContent =
    `curl -X POST http://localhost:8000/predict/${schema.key} \\\n` +
    `  -H "Content-Type: application/json" \\\n` +
    `  -d '${JSON.stringify({ features: samplePayload }, null, 2)}'`;
}

async function selectDisease(key) {
  hideError();
  state.activeKey = key;
  renderSidebar();
  els.resultEmpty.classList.remove("hidden");
  els.resultContent.classList.add("hidden");

  try {
    const [schema, card] = await Promise.all([
      fetchJson(`/diseases/${key}/schema`),
      fetchJson(`/diseases/${key}/model-card`).catch(() => null),
    ]);

    state.schema = schema;
    state.modelCard = card;

    els.title.textContent = schema.display_name;
    els.desc.textContent = schema.description;
    const pills = [
      `${schema.features.length} Clinical Features`,
      card ? `Model: ${card.best_model_name}` : "Model Pending",
      card ? `Calibration: ${card.calibration_method}` : null,
    ].filter(Boolean);
    els.headerMeta.innerHTML = pills.map((p) => `<span class="meta-pill">${p}</span>`).join("");

    renderFormFields(schema, true);
    renderApiExample(schema);
    if (card) renderModelCard(card);
  } catch (err) {
    showError(`Failed to load module '${key}': ${err.message}`);
  }
}

async function init() {
  setupTabs();
  els.errorClose.addEventListener("click", hideError);

  try {
    const [health, diseases] = await Promise.all([
      fetchJson("/health"),
      fetchJson("/diseases"),
    ]);
    els.apiDot.classList.add("ok");
    els.apiStatusText.textContent = `API v${health.version} online`;
    state.diseases = diseases;
    if (diseases.length > 0) {
      await selectDisease(diseases[0].key);
    }
  } catch (err) {
    els.apiDot.classList.add("err");
    els.apiStatusText.textContent = `API offline: ${err.message}`;
    showError(`Cannot reach backend API: ${err.message}`);
  }

  els.btnSample.addEventListener("click", () => {
    if (state.schema) renderFormFields(state.schema, true);
  });

  els.btnReset.addEventListener("click", () => {
    if (state.schema) renderFormFields(state.schema, false);
    els.resultEmpty.classList.remove("hidden");
    els.resultContent.classList.add("hidden");
  });

  els.btnClearHistory.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  els.btnCopyCurl.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.apiExampleCode.textContent);
      els.btnCopyCurl.textContent = "Copied!";
      setTimeout(() => {
        els.btnCopyCurl.textContent = "Copy cURL";
      }, 1500);
    } catch {
      showError("Clipboard access denied by browser.");
    }
  });

  els.btnCopyResult.addEventListener("click", async () => {
    if (!state.lastResult) return;
    const r = state.lastResult;
    const summary = [
      `MedDetectives Assessment — ${r.display_name}`,
      `Prediction: ${r.label} (${r.risk_level} Risk)`,
      `Calibrated Risk: ${(r.probability * 100).toFixed(1)}% (Threshold: ${r.threshold.toFixed(2)})`,
      `Model: ${r.model_name}`,
      r.drift_warnings?.length
        ? `Drift Warnings: ${r.drift_warnings.join(" | ")}`
        : "Drift Warnings: None",
    ].join("\n");
    try {
      await navigator.clipboard.writeText(summary);
      els.btnCopyResult.textContent = "Copied!";
      setTimeout(() => {
        els.btnCopyResult.textContent = "Copy Result";
      }, 1500);
    } catch {
      showError("Clipboard access denied by browser.");
    }
  });

  els.btnDownloadJson.addEventListener("click", () => {
    if (!state.lastResult) return;
    const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `meddetectives-${state.lastResult.disease_key}-assessment.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  els.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.schema) return;
    hideError();

    const formData = new FormData(els.form);
    const features = {};
    state.schema.features.forEach((f) => {
      const raw = formData.get(f.name);
      features[f.name] = f.dtype === "category" ? raw : Number(raw);
    });

    els.btnSubmit.disabled = true;
    els.btnSubmit.textContent = "Assessing...";
    try {
      const [result] = await Promise.all([
        fetchJson(`/predict/${state.activeKey}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ features }),
        }),
        runProcessingAnimation(),
      ]);
      renderResult(result);
    } catch (err) {
      els.resultLoading.classList.add("hidden");
      els.resultEmpty.classList.remove("hidden");
      showError(`Prediction failed: ${err.message}`);
    } finally {
      els.btnSubmit.disabled = false;
      els.btnSubmit.textContent = "Run Assessment";
    }
  });
}

init();
