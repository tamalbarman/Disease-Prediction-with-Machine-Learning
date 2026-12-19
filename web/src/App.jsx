import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Check,
  Copy,
  Download,
  ExternalLink,
  FileDown,
  FileSpreadsheet,
  HeartPulse,
  Info,
  Loader2,
  Moon,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  Users,
} from "lucide-react";
import RiskGauge from "./components/RiskGauge";
import LandingPage from "./components/LandingPage";
import { DEVELOPERS } from "./data/developers";
import { downloadScreeningPdf } from "./utils/pdfReport";

const DISEASE_ICONS = {
  diabetes: Activity,
  heart_disease: HeartPulse,
  parkinsons: Sparkles,
  breast_cancer: ShieldCheck,
  lung_cancer: Activity,
};

const TABS = [
  { id: "assess", label: "Assessment", icon: Activity },
  { id: "whatif", label: "What-If Sim", icon: Sliders },
  { id: "batch", label: "Batch CSV", icon: FileSpreadsheet },
  { id: "metrics", label: "Model Card", icon: BarChart3 },
  { id: "about", label: "Team & Guide", icon: Users },
];

const RISK_STYLES = {
  Low: "bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-300 dark:border-emerald-800",
  Moderate:
    "bg-amber-50 text-amber-700 border-amber-200 dark:bg-amber-950/50 dark:text-amber-300 dark:border-amber-800",
  High: "bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/50 dark:text-rose-300 dark:border-rose-800",
};

function LinkedInIcon({ className = "h-4 w-4" }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="currentColor" aria-hidden="true">
      <path d="M19 3A2 2 0 0 1 21 5V19A2 2 0 0 1 19 21H5A2 2 0 0 1 3 19V5A2 2 0 0 1 5 3H19M18.5 18.5V13.2A3.26 3.26 0 0 0 15.24 9.94C14.39 9.94 13.4 10.46 12.92 11.24V10.13H10.13V18.5H12.92V13.57C12.92 12.8 13.54 12.17 14.31 12.17A1.4 1.4 0 0 1 15.71 13.57V18.5H18.5M6.88 8.56A1.68 1.68 0 0 0 8.56 6.88C8.56 5.95 7.81 5.19 6.88 5.19A1.69 1.69 0 0 0 5.19 6.88C5.19 7.81 5.95 8.56 6.88 8.56M8.27 18.5V10.13H5.5V18.5H8.27Z" />
    </svg>
  );
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

function parseCsvLine(line) {
  const out = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === "," && !inQuotes) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

export default function App() {
  const [dark, setDark] = useState(() => {
    try {
      const saved = localStorage.getItem("md_theme");
      if (saved === "dark") return true;
      if (saved === "light") return false;
    } catch {
      // ignore storage errors
    }
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  });
  const [showLanding, setShowLanding] = useState(true);
  const [health, setHealth] = useState(null);
  const [diseases, setDiseases] = useState([]);
  const [activeKey, setActiveKey] = useState(null);
  const [activeTab, setActiveTab] = useState("assess");
  const [schema, setSchema] = useState(null);
  const [modelCard, setModelCard] = useState(null);
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState("");
  const [history, setHistory] = useState([]);
  const [fieldQuery, setFieldQuery] = useState("");
  const [toast, setToast] = useState("");

  // What-If Simulator state
  const [simValues, setSimValues] = useState({});
  const [simResult, setSimResult] = useState(null);
  const [simLoading, setSimLoading] = useState(false);
  const simTimerRef = useRef(null);

  // Batch CSV state
  const [batchResults, setBatchResults] = useState([]);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchFilter, setBatchFilter] = useState("All");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!mq) return undefined;
    const onChange = (e) => {
      try {
        if (!localStorage.getItem("md_theme")) setDark(e.matches);
      } catch {
        setDark(e.matches);
      }
    };
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  function toggleDark() {
    setDark((prev) => {
      const next = !prev;
      try {
        localStorage.setItem("md_theme", next ? "dark" : "light");
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }

  useEffect(() => {
    (async () => {
      try {
        const [h, list] = await Promise.all([fetchJson("/health"), fetchJson("/diseases")]);
        setHealth(h);
        setDiseases(list);
        if (list.length > 0) setActiveKey(list[0].key);
      } catch (err) {
        setError(`Cannot reach backend API: ${err.message}`);
      }
    })();
  }, []);

  useEffect(() => {
    if (!activeKey) return;
    let cancelled = false;
    setError("");
    setResult(null);
    setSimResult(null);
    setBatchResults([]);
    setFieldQuery("");
    (async () => {
      try {
        const [sch, card] = await Promise.all([
          fetchJson(`/diseases/${activeKey}/schema`),
          fetchJson(`/diseases/${activeKey}/model-card`).catch(() => null),
        ]);
        if (cancelled) return;
        setSchema(sch);
        setModelCard(card);
        const defaults = {};
        sch.features.forEach((f) => {
          defaults[f.name] = f.default ?? (f.dtype === "category" ? f.choices?.[0] ?? "" : 0);
        });
        setValues(defaults);
        setSimValues(defaults);
      } catch (err) {
        if (!cancelled) setError(`Failed to load disease module: ${err.message}`);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeKey]);

  const numericTopFeatures = useMemo(() => {
    if (!schema) return [];
    const numericMap = new Map(
      schema.features
        .filter((f) => f.dtype !== "category" && f.min_val !== null && f.max_val !== null)
        .map((f) => [f.name, f])
    );
    const ranked = (modelCard?.top_features || [])
      .map((item) => numericMap.get(item.feature))
      .filter(Boolean);
    const fallback = Array.from(numericMap.values());
    const merged = [...ranked];
    for (const f of fallback) {
      if (!merged.some((m) => m.name === f.name)) merged.push(f);
      if (merged.length >= 4) break;
    }
    return merged.slice(0, 4);
  }, [schema, modelCard]);

  const apiCurl = useMemo(() => {
    if (!schema || !activeKey) return "";
    const payload = { features: values };
    return `curl -X POST ${window.location.origin}/predict/${activeKey} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(payload)}'`;
  }, [schema, activeKey, values]);

  function loadDefaults() {
    if (!schema) return;
    const defaults = {};
    schema.features.forEach((f) => {
      defaults[f.name] = f.default ?? "";
    });
    setValues(defaults);
    setSimValues(defaults);
  }

  function clearForm() {
    if (!schema) return;
    const empty = {};
    schema.features.forEach((f) => {
      empty[f.name] = f.dtype === "category" ? f.choices?.[0] ?? "" : "";
    });
    setValues(empty);
    setResult(null);
  }

  async function handlePredict(e) {
    e.preventDefault();
    if (!schema || !activeKey) return;
    setError("");
    setLoading(true);
    try {
      const features = {};
      schema.features.forEach((f) => {
        const raw = values[f.name];
        features[f.name] = f.dtype === "category" ? String(raw) : Number(raw);
      });
      const res = await fetchJson(`/predict/${activeKey}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
      });
      setResult(res);
      setSimValues(features);
      setSimResult(res);
      setHistory((prev) => [
        {
          id: Date.now(),
          time: new Date().toLocaleTimeString(),
          disease: res.display_name,
          label: res.label,
          riskLevel: res.risk_level,
          probability: res.probability,
          threshold: res.threshold,
        },
        ...prev.slice(0, 5),
      ]);
    } catch (err) {
      setError(`Prediction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  function handleSimChange(name, newVal) {
    const next = { ...simValues, [name]: newVal };
    setSimValues(next);
    if (simTimerRef.current) clearTimeout(simTimerRef.current);
    simTimerRef.current = setTimeout(async () => {
      if (!activeKey || !schema) return;
      setSimLoading(true);
      try {
        const features = {};
        schema.features.forEach((f) => {
          const raw = next[f.name];
          features[f.name] = f.dtype === "category" ? String(raw) : Number(raw);
        });
        const res = await fetchJson(`/predict/${activeKey}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ features }),
        });
        setSimResult(res);
      } catch {
        // silent for live slider previews
      } finally {
        setSimLoading(false);
      }
    }, 220);
  }

  function showToast(msg) {
    setToast(msg);
    setTimeout(() => setToast(""), 2400);
  }

  async function copyText(text, key) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(key);
      showToast("Copied to clipboard");
      setTimeout(() => setCopied(""), 1600);
    } catch {
      setError("Clipboard access denied by browser.");
    }
  }

  function applySimPreset(mode) {
    if (!numericTopFeatures.length || !schema) return;
    const next = { ...simValues };
    numericTopFeatures.forEach((f) => {
      const span = f.max_val - f.min_val;
      const base = Number(values[f.name] ?? f.default ?? (f.min_val + f.max_val) / 2);
      if (mode === "baseline") {
        next[f.name] = base;
      } else if (mode === "low") {
        const val = Math.max(f.min_val, base - span * 0.15);
        next[f.name] = f.dtype === "int" ? Math.round(val) : Number(val.toFixed(2));
      } else if (mode === "high") {
        const val = Math.min(f.max_val, base + span * 0.2);
        next[f.name] = f.dtype === "int" ? Math.round(val) : Number(val.toFixed(2));
      }
    });
    setSimValues(next);
    if (simTimerRef.current) clearTimeout(simTimerRef.current);
    setSimLoading(true);
    (async () => {
      try {
        const features = {};
        schema.features.forEach((f) => {
          const raw = next[f.name];
          features[f.name] = f.dtype === "category" ? String(raw) : Number(raw);
        });
        const res = await fetchJson(`/predict/${activeKey}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ features }),
        });
        setSimResult(res);
      } catch {
        // silent for preview presets
      } finally {
        setSimLoading(false);
      }
    })();
  }

  function downloadJson() {
    if (!result) return;
    const payload = {
      ...result,
      inputs: values,
      exported_at_utc: new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `meddetectives-${result.disease_key}-assessment.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function downloadTemplateCsv() {
    if (!schema) return;
    const headers = schema.features.map((f) => f.name);
    const sample = schema.features.map((f) => f.default ?? "");
    const csv = `${headers.join(",")}\n${sample.join(",")}\n`;
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeKey}_template.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleBatchUpload(e) {
    const file = e.target.files?.[0];
    if (!file || !schema || !activeKey) return;
    setError("");
    setBatchLoading(true);
    try {
      const text = await file.text();
      const lines = text.split(/\r?\n/).filter((l) => l.trim());
      if (lines.length < 2) throw new Error("CSV must include a header row and at least 1 record.");
      const headers = parseCsvLine(lines[0]);
      const records = lines.slice(1, 501).map((line) => {
        const cols = parseCsvLine(line);
        const rec = {};
        schema.features.forEach((f) => {
          const idx = headers.indexOf(f.name);
          const raw = idx >= 0 ? cols[idx] : f.default;
          rec[f.name] = f.dtype === "category" ? String(raw) : Number(raw);
        });
        return rec;
      });
      const res = await fetchJson(`/predict/${activeKey}/batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ records }),
      });
      setBatchResults(res);
    } catch (err) {
      setError(`Batch upload failed: ${err.message}`);
    } finally {
      setBatchLoading(false);
      e.target.value = "";
    }
  }

  function exportBatchCsv() {
    if (!batchResults.length) return;
    const header = "row,label,risk_level,probability,threshold,drift_warnings";
    const rows = batchResults.map(
      (r, i) =>
        `${i + 1},"${r.label}",${r.risk_level},${(r.probability * 100).toFixed(2)}%,${r.threshold.toFixed(
          2
        )},"${(r.drift_warnings || []).join(" | ")}"`
    );
    const blob = new Blob([`${header}\n${rows.join("\n")}\n`], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `meddetectives-${activeKey}-batch-results.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredBatch = useMemo(
    () =>
      batchFilter === "All"
        ? batchResults
        : batchResults.filter((r) => r.risk_level === batchFilter),
    [batchResults, batchFilter]
  );

  const baselineProb = result?.probability ?? null;
  const simDelta =
    simResult && baselineProb !== null ? (simResult.probability - baselineProb) * 100 : null;

  if (showLanding) {
    return (
      <LandingPage
        diseases={diseases}
        dark={dark}
        onToggleDark={toggleDark}
        onStart={(diseaseKey, tab = "assess") => {
          if (diseaseKey) setActiveKey(diseaseKey);
          setActiveTab(tab);
          setShowLanding(false);
          window.scrollTo({ top: 0, behavior: "smooth" });
        }}
      />
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 lg:grid lg:grid-cols-[272px_1fr]">
      {/* Sidebar */}
      <aside className="flex flex-col gap-5 border-b border-slate-200 bg-white px-4 py-5 dark:border-slate-800 dark:bg-slate-900 lg:sticky lg:top-0 lg:h-screen lg:border-b-0 lg:border-r">
        <div className="flex items-center justify-between border-b border-slate-200 pb-4 dark:border-slate-800">
          <button
            type="button"
            onClick={() => setShowLanding(true)}
            className="flex items-center gap-3 text-left transition hover:opacity-85"
            title="Back to Home"
          >
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-teal-600 text-white shadow-sm shadow-teal-600/30">
              <HeartPulse className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight">MedDetectives</div>
              <div className="text-xs text-slate-500 dark:text-slate-400">← Back to Home</div>
            </div>
          </button>
          <button
            type="button"
            onClick={toggleDark}
            className="rounded-lg border border-slate-200 p-2 text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            title={dark ? "Switch to light mode" : "Switch to dark mode"}
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>

        <div>
          <div className="mb-2 px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Screening Modules
          </div>
          <nav className="flex flex-col gap-1">
            {diseases.map((d) => {
              const Icon = DISEASE_ICONS[d.key] || Activity;
              const active = d.key === activeKey;
              return (
                <button
                  key={d.key}
                  type="button"
                  onClick={() => setActiveKey(d.key)}
                  className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left text-sm font-medium transition ${
                    active
                      ? "bg-teal-50 text-teal-700 ring-1 ring-teal-200 dark:bg-teal-950/60 dark:text-teal-300 dark:ring-teal-800"
                      : "text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70"
                  }`}
                >
                  <span className="flex items-center gap-2.5 truncate">
                    <Icon className="h-4 w-4 shrink-0" />
                    <span className="truncate">
                      {d.display_name.replace(" Prediction", "").replace(" Classification", "")}
                    </span>
                  </span>
                  <span className="font-mono text-[11px] text-slate-400">{d.num_features}f</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-950/60">
          <div className="mb-2 flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
            <ShieldCheck className="h-3.5 w-3.5 text-teal-600" /> Pipeline Safeguards
          </div>
          <ul className="space-y-1 text-slate-500 dark:text-slate-400">
            <li>• Leak-free CV preprocessing</li>
            <li>• Calibrated probabilities (OOF)</li>
            <li>• SHA-256 artifact verification</li>
            <li>• PSI / KS &amp; live drift checks</li>
          </ul>
        </div>

        <div className="mt-auto space-y-2 border-t border-slate-200 pt-4 text-xs dark:border-slate-800">
          <div className="flex items-center gap-2 text-slate-600 dark:text-slate-300">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                health
                  ? "bg-emerald-500 shadow-[0_0_0_3px_rgba(16,185,129,0.2)]"
                  : "bg-slate-400"
              }`}
            />
            <span>{health ? `API v${health.version} online` : "Connecting to API..."}</span>
          </div>
          <div className="flex items-center justify-between font-medium text-teal-700 dark:text-teal-400">
            <a href="/docs" target="_blank" rel="noreferrer" className="hover:underline">
              OpenAPI Docs ↗
            </a>
            <a href="/registry" target="_blank" rel="noreferrer" className="hover:underline">
              Registry
            </a>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="mx-auto flex w-full max-w-7xl flex-col px-4 py-6 sm:px-8">
        {/* Header */}
        <header className="mb-5 flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
          <div>
            <div className="mb-2 flex flex-wrap gap-1.5">
              {modelCard?.best_model_name && (
                <span className="rounded-full bg-teal-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-teal-700 dark:bg-teal-950/60 dark:text-teal-300">
                  {modelCard.best_model_name}
                </span>
              )}
              {modelCard?.test_metrics?.roc_auc !== undefined && (
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                  AUC {modelCard.test_metrics.roc_auc.toFixed(3)}
                </span>
              )}
            </div>
            <h1 className="text-2xl font-extrabold tracking-tight">
              {schema?.display_name || "Loading..."}
            </h1>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">{schema?.description}</p>
          </div>

          <div className="flex flex-wrap gap-1 rounded-xl bg-slate-200/70 p-1 dark:bg-slate-800/80">
            {TABS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition sm:text-sm ${
                  activeTab === id
                    ? "bg-white text-slate-900 shadow-sm dark:bg-slate-950 dark:text-white"
                    : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </div>
        </header>

        {/* Research Disclaimer */}
        <div className="mb-5 flex items-start gap-2.5 rounded-xl border border-teal-200 bg-teal-50/70 px-4 py-3 text-xs text-slate-700 dark:border-teal-900 dark:bg-teal-950/30 dark:text-slate-300">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" />
          <p>
            <strong>Research &amp; Screening Notice:</strong> MedDetectives provides ML-based risk
            estimates for educational and screening support only. It is <strong>not</strong> a
            medical diagnosis and does not replace evaluation by a qualified clinician.
          </p>
        </div>

        {error && (
          <div className="mb-5 flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-300">
            <span className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              {error}
            </span>
            <button type="button" onClick={() => setError("")} className="font-bold">
              ×
            </button>
          </div>
        )}

        {/* TAB 1: Assessment */}
        {activeTab === "assess" && schema && (
          <div className="grid gap-6 xl:grid-cols-[1.25fr_0.9fr]">
            <form
              onSubmit={handlePredict}
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-bold">Patient Clinical Inputs</h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Validated against clinical schema &amp; training distribution
                  </p>
                </div>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={loadDefaults}
                    className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    Load Typical
                  </button>
                  <button
                    type="button"
                    onClick={clearForm}
                    className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                  >
                    Clear
                  </button>
                </div>
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                {schema.features.length >= 10 && (
                  <div className="sm:col-span-2">
                    <input
                      type="search"
                      value={fieldQuery}
                      onChange={(e) => setFieldQuery(e.target.value)}
                      placeholder={`Filter ${schema.features.length} clinical inputs...`}
                      className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none transition focus:border-teal-600 focus:bg-white focus:ring-2 focus:ring-teal-500/20 dark:border-slate-700 dark:bg-slate-950"
                    />
                  </div>
                )}
                {schema.features
                  .filter(
                    (f) =>
                      !fieldQuery.trim() ||
                      f.label.toLowerCase().includes(fieldQuery.toLowerCase()) ||
                      f.name.toLowerCase().includes(fieldQuery.toLowerCase())
                  )
                  .map((f) => (
                  <label key={f.name} className="flex flex-col gap-1">
                    <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                      {f.label}
                    </span>
                    {f.dtype === "category" && Array.isArray(f.choices) ? (
                      <select
                        value={values[f.name] ?? ""}
                        onChange={(e) => setValues((v) => ({ ...v, [f.name]: e.target.value }))}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm outline-none transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 dark:border-slate-700 dark:bg-slate-950"
                      >
                        {f.choices.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type="number"
                        step={f.dtype === "int" ? "1" : "any"}
                        required
                        value={values[f.name] ?? ""}
                        onChange={(e) => setValues((v) => ({ ...v, [f.name]: e.target.value }))}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm tabular-nums outline-none transition focus:border-teal-600 focus:ring-2 focus:ring-teal-500/20 dark:border-slate-700 dark:bg-slate-950"
                      />
                    )}
                    <span className="text-[11px] text-slate-400">
                      {f.description}
                      {f.min_val !== null && f.max_val !== null
                        ? ` (${f.min_val}–${f.max_val})`
                        : ""}
                    </span>
                  </label>
                ))}
              </div>

              <div className="mt-6 flex items-center justify-between border-t border-slate-200 pt-4 dark:border-slate-800">
                <span className="text-xs text-slate-400">
                  {schema.features.length} clinical features
                </span>
                <button
                  type="submit"
                  disabled={loading}
                  className="inline-flex items-center gap-2 rounded-xl bg-teal-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm shadow-teal-600/25 transition hover:bg-teal-700 disabled:opacity-60"
                >
                  {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                  {loading ? "Assessing..." : "Run Assessment"}
                </button>
              </div>
            </form>

            {/* Result panel */}
            <div className="flex flex-col gap-5">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="text-base font-bold">Assessment Output</h2>
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    {result?.model_name || "—"}
                  </span>
                </div>

                {!result ? (
                  <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 py-14 text-center dark:border-slate-800">
                    <Activity className="mb-3 h-8 w-8 text-teal-600/60" />
                    <div className="text-sm font-semibold">Ready for Assessment</div>
                    <p className="mt-1 max-w-xs text-xs text-slate-500">
                      Enter measurements and click <strong>Run Assessment</strong> to generate a
                      calibrated risk score and downloadable PDF report.
                    </p>
                  </div>
                ) : (
                  <div className="space-y-5">
                    <div
                      className={`flex items-center justify-between rounded-xl border p-4 ${
                        RISK_STYLES[result.risk_level] || RISK_STYLES.Moderate
                      }`}
                    >
                      <div>
                        <div className="text-[11px] font-semibold uppercase tracking-wider opacity-80">
                          Prediction
                        </div>
                        <div className="text-lg font-extrabold">{result.label}</div>
                      </div>
                      <span className="rounded-full border border-current/25 px-3 py-1 text-xs font-bold">
                        {result.risk_level} Risk
                      </span>
                    </div>

                    <RiskGauge
                      probability={result.probability}
                      threshold={result.threshold}
                      riskLevel={result.risk_level}
                    />

                    {result.drift_warnings?.length > 0 && (
                      <div className="rounded-xl border border-orange-200 bg-orange-50 p-3.5 text-xs text-orange-800 dark:border-orange-900 dark:bg-orange-950/40 dark:text-orange-300">
                        <div className="mb-1 flex items-center gap-1.5 font-bold">
                          <AlertTriangle className="h-3.5 w-3.5" /> Out-of-Distribution Warnings
                        </div>
                        <ul className="space-y-0.5 pl-4 list-disc">
                          {result.drift_warnings.map((w, i) => (
                            <li key={i}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {result.top_features?.length > 0 && (
                      <div>
                        <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-400">
                          Key Contributing Features
                        </h3>
                        <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-800">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-slate-50 text-slate-500 dark:bg-slate-950">
                              <tr>
                                <th className="px-3 py-2 font-semibold">Feature</th>
                                <th className="px-3 py-2 font-semibold">Input</th>
                                <th className="px-3 py-2 font-semibold text-right">Impact</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                              {result.top_features.map((f, i) => (
                                <tr key={i}>
                                  <td className="px-3 py-2 font-medium">{f.feature}</td>
                                  <td className="px-3 py-2 font-mono">{String(f.value ?? "")}</td>
                                  <td className="px-3 py-2 text-right font-mono text-teal-700 dark:text-teal-400">
                                    {f.impact ?? f.direction ?? "—"}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    <div className="flex flex-wrap gap-2 border-t border-slate-200 pt-4 dark:border-slate-800">
                      <button
                        type="button"
                        onClick={() => {
                          downloadScreeningPdf({ result, inputs: values, schema, modelCard });
                          showToast("PDF screening report downloaded");
                        }}
                        className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 dark:bg-teal-600 dark:hover:bg-teal-700"
                      >
                        <FileDown className="h-4 w-4" /> Download PDF Report
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          copyText(
                            `MedDetectives — ${result.display_name}\nPrediction: ${result.label} (${result.risk_level} Risk)\nCalibrated Risk: ${(result.probability * 100).toFixed(1)}% (Threshold: ${result.threshold.toFixed(2)})\nModel: ${result.model_name}`,
                            "result"
                          )
                        }
                        className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold transition hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                      >
                        {copied === "result" ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                        {copied === "result" ? "Copied" : "Copy"}
                      </button>
                      <button
                        type="button"
                        onClick={downloadJson}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold transition hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                      >
                        <Download className="h-3.5 w-3.5" /> JSON
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {history.length > 0 && (
                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                  <div className="mb-3 flex items-center justify-between">
                    <h3 className="text-sm font-bold">Recent Session Runs</h3>
                    <button
                      type="button"
                      onClick={() => setHistory([])}
                      className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-rose-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" /> Clear
                    </button>
                  </div>
                  <div className="space-y-2">
                    {history.map((h) => (
                      <div
                        key={h.id}
                        className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-950"
                      >
                        <div>
                          <div className="font-semibold">{h.disease}</div>
                          <div className="text-slate-400">{h.time}</div>
                        </div>
                        <span
                          className={`rounded-full border px-2 py-0.5 font-mono font-semibold ${
                            RISK_STYLES[h.riskLevel] || ""
                          }`}
                        >
                          {(h.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 2: What-If Simulator */}
        {activeTab === "whatif" && schema && (
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold">Interactive What-If Simulator</h2>
                  <p className="text-xs text-slate-500">
                    Drag sliders or try quick presets to see calibrated risk respond live
                  </p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => applySimPreset("low")}
                    className="rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 hover:bg-emerald-100 dark:border-emerald-900 dark:bg-emerald-950/50 dark:text-emerald-300"
                  >
                    Lower (-15%)
                  </button>
                  <button
                    type="button"
                    onClick={() => applySimPreset("high")}
                    className="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 hover:bg-rose-100 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-300"
                  >
                    Elevated (+20%)
                  </button>
                  <button
                    type="button"
                    onClick={() => applySimPreset("baseline")}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-semibold hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <RotateCcw className="h-3 w-3" /> Reset
                  </button>
                </div>
              </div>
              <div className="space-y-5">
                {numericTopFeatures.map((f) => {
                  const val = Number(simValues[f.name] ?? f.default ?? f.min_val);
                  return (
                    <div key={f.name} className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold">{f.label}</span>
                        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono font-semibold dark:bg-slate-800">
                          {val}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={f.min_val}
                        max={f.max_val}
                        step={f.dtype === "int" ? 1 : (f.max_val - f.min_val) / 100}
                        value={val}
                        onChange={(e) => handleSimChange(f.name, Number(e.target.value))}
                        className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-teal-600 dark:bg-slate-800"
                      />
                      <div className="flex justify-between font-mono text-[10px] text-slate-400">
                        <span>{f.min_val}</span>
                        <span>{f.max_val}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-200 bg-white p-6 text-center shadow-sm dark:border-slate-800 dark:bg-slate-900">
              {simResult ? (
                <>
                  <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-500">
                    {simLoading && <Loader2 className="h-3.5 w-3.5 animate-spin text-teal-600" />}
                    Simulated Calibrated Risk
                  </div>
                  <RiskGauge
                    probability={simResult.probability}
                    threshold={simResult.threshold}
                    riskLevel={simResult.risk_level}
                  />
                  {simDelta !== null && (
                    <div
                      className={`mt-4 rounded-full px-3 py-1 font-mono text-xs font-bold ${
                        simDelta > 0.05
                          ? "bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
                          : simDelta < -0.05
                          ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                          : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                      }`}
                    >
                      {simDelta > 0 ? "+" : ""}
                      {simDelta.toFixed(1)}% vs. baseline assessment
                    </div>
                  )}
                </>
              ) : (
                <div className="max-w-xs text-xs text-slate-500">
                  Move any slider on the left to simulate a patient scenario in real time.
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: Batch CSV */}
        {activeTab === "batch" && schema && (
          <div className="space-y-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold">Batch CSV Screening</h2>
                <p className="text-xs text-slate-500">
                  Score up to 500 patient records at once via <code>/predict/{activeKey}/batch</code>
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={downloadTemplateCsv}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-semibold hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> Template CSV
                </button>
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-teal-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-700">
                  {batchLoading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Upload className="h-3.5 w-3.5" />
                  )}
                  Upload CSV
                  <input type="file" accept=".csv" className="hidden" onChange={handleBatchUpload} />
                </label>
              </div>
            </div>

            {batchResults.length > 0 ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex gap-1.5">
                    {["All", "Low", "Moderate", "High"].map((lvl) => (
                      <button
                        key={lvl}
                        type="button"
                        onClick={() => setBatchFilter(lvl)}
                        className={`rounded-full px-3 py-1 text-xs font-semibold ${
                          batchFilter === lvl
                            ? "bg-slate-900 text-white dark:bg-teal-600"
                            : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                        }`}
                      >
                        {lvl}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={exportBatchCsv}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400"
                  >
                    <Download className="h-3.5 w-3.5" /> Export Results CSV
                  </button>
                </div>

                <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-500 dark:bg-slate-950">
                      <tr>
                        <th className="px-3 py-2">#</th>
                        <th className="px-3 py-2">Prediction</th>
                        <th className="px-3 py-2">Risk Tier</th>
                        <th className="px-3 py-2 text-right">Probability</th>
                        <th className="px-3 py-2">Drift Alerts</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                      {filteredBatch.map((r, idx) => (
                        <tr key={idx}>
                          <td className="px-3 py-2 font-mono">{idx + 1}</td>
                          <td className="px-3 py-2 font-medium">{r.label}</td>
                          <td className="px-3 py-2">
                            <span
                              className={`rounded-full border px-2 py-0.5 font-semibold ${
                                RISK_STYLES[r.risk_level] || ""
                              }`}
                            >
                              {r.risk_level}
                            </span>
                          </td>
                          <td className="px-3 py-2 text-right font-mono">
                            {(r.probability * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-slate-500">
                            {r.drift_warnings?.length || "None"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <div className="rounded-xl border border-dashed border-slate-200 py-14 text-center text-xs text-slate-500 dark:border-slate-800">
                Download the template CSV, add patient rows, and upload it here to run batch screening.
              </div>
            )}
          </div>
        )}

        {/* TAB 4: Model Card */}
        {activeTab === "metrics" && modelCard && (
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                ["ROC-AUC (Test)", modelCard.test_metrics?.roc_auc?.toFixed(4)],
                ["PR-AUC (Test)", modelCard.test_metrics?.pr_auc?.toFixed(4)],
                ["F1 Score (Test)", modelCard.test_metrics?.f1?.toFixed(4)],
                ["Brier Score", modelCard.test_metrics?.brier_score?.toFixed(4)],
              ].map(([k, v]) => (
                <div
                  key={k}
                  className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
                >
                  <div className="text-xs font-medium text-slate-500">{k}</div>
                  <div className="mt-1 font-mono text-2xl font-extrabold">{v ?? "—"}</div>
                </div>
              ))}
            </div>

            <div className="grid gap-5 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <h2 className="mb-3 text-base font-bold">Train vs. Held-Out Test</h2>
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                    <tr>
                      <th className="py-2">Metric</th>
                      <th className="py-2">Train</th>
                      <th className="py-2">Test</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono dark:divide-slate-800">
                    {["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "log_loss"].map(
                      (m) => (
                        <tr key={m}>
                          <td className="py-2 font-sans font-medium capitalize">
                            {m.replace("_", " ")}
                          </td>
                          <td className="py-2">{modelCard.train_metrics?.[m]?.toFixed?.(4) ?? "—"}</td>
                          <td className="py-2 font-bold text-teal-700 dark:text-teal-400">
                            {modelCard.test_metrics?.[m]?.toFixed?.(4) ?? "—"}
                          </td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <h2 className="mb-3 text-base font-bold">Permutation Feature Importance</h2>
                <div className="space-y-3">
                  {(modelCard.top_features || []).slice(0, 8).map((f) => {
                    const max = Math.max(
                      ...(modelCard.top_features || []).map((x) => Math.abs(x.importance_mean || 0)),
                      0.001
                    );
                    const pct = Math.min(Math.max((Math.abs(f.importance_mean) / max) * 100, 4), 100);
                    return (
                      <div key={f.feature} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-medium">{f.feature}</span>
                          <span className="font-mono text-slate-500">
                            {Number(f.importance_mean).toFixed(4)}
                          </span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                          <div
                            className="h-full rounded-full bg-teal-600"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
                {modelCard.model_sha256 && (
                  <div className="mt-5 rounded-lg bg-slate-50 px-3 py-2 font-mono text-[10px] text-slate-500 dark:bg-slate-950">
                    SHA-256: {modelCard.model_sha256}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: Team & Guide */}
        {activeTab === "about" && (
          <div className="space-y-6">
            <div className="grid gap-5 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <h2 className="mb-3 text-base font-bold">How to Use</h2>
                <ol className="list-decimal space-y-2 pl-5 text-sm text-slate-600 dark:text-slate-300">
                  <li>Pick a disease module in the left sidebar.</li>
                  <li>Enter measurements (or click <strong>Load Typical</strong>) and run assessment.</li>
                  <li>Export a printable <strong>PDF Report</strong> or JSON summary.</li>
                  <li>Use <strong>What-If Sim</strong> to test how changes affect risk live.</li>
                  <li>Use <strong>Batch CSV</strong> to screen up to 500 records at once.</li>
                </ol>
              </div>
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-base font-bold">REST API Integration</h2>
                  <button
                    type="button"
                    onClick={() => copyText(apiCurl, "curl")}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    {copied === "curl" ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                    {copied === "curl" ? "Copied" : "Copy cURL"}
                  </button>
                </div>
                <pre className="max-h-44 overflow-auto rounded-xl bg-slate-950 p-3 text-[11px] text-slate-100">
                  <code>{apiCurl}</code>
                </pre>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-4">
                <h2 className="text-base font-bold">Development Team</h2>
                <p className="text-xs text-slate-500">
                  Connect with the developers behind MedDetectives on LinkedIn
                </p>
              </div>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {DEVELOPERS.map((dev) => (
                  <a
                    key={dev.name}
                    href={dev.linkedin}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="group flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3.5 transition hover:-translate-y-0.5 hover:border-[#0a66c2] hover:bg-white hover:shadow-md dark:border-slate-800 dark:bg-slate-950 dark:hover:border-[#0a66c2] dark:hover:bg-slate-900"
                  >
                    <div className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-teal-600 to-emerald-500 text-xs font-bold text-white">
                      {dev.initials}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-bold">{dev.name}</div>
                      <div className="truncate text-xs text-slate-500">{dev.role}</div>
                    </div>
                    <LinkedInIcon className="h-4 w-4 shrink-0 text-[#0a66c2] opacity-80 group-hover:opacity-100" />
                  </a>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Footer */}
        <footer className="mt-auto pt-8">
          <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1 border-t border-slate-200 pt-4 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
            <span className="font-semibold text-slate-700 dark:text-slate-200">Built by</span>
            {DEVELOPERS.map((dev, idx) => (
              <span key={dev.name} className="inline-flex items-center gap-3">
                <a
                  href={dev.linkedin}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 font-medium text-teal-700 hover:text-[#0a66c2] hover:underline dark:text-teal-400"
                >
                  {dev.name}
                  <ExternalLink className="h-3 w-3 opacity-60" />
                </a>
                {idx < DEVELOPERS.length - 1 && <span aria-hidden="true">·</span>}
              </span>
            ))}
          </div>
        </footer>
      </main>

      {toast && (
        <div
          role="status"
          className="fixed right-5 bottom-5 z-50 rounded-xl bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white shadow-lg dark:bg-teal-600"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
