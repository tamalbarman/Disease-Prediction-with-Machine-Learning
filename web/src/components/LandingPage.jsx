import {
  Activity,
  ArrowRight,
  BarChart3,
  FileDown,
  FileSpreadsheet,
  HeartPulse,
  Lock,
  Moon,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
  Users,
} from "lucide-react";
import { DEVELOPERS } from "../data/developers";

function LinkedInIcon({ className = "h-4 w-4" }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="currentColor" aria-hidden="true">
      <path d="M19 3A2 2 0 0 1 21 5V19A2 2 0 0 1 19 21H5A2 2 0 0 1 3 19V5A2 2 0 0 1 5 3H19M18.5 18.5V13.2A3.26 3.26 0 0 0 15.24 9.94C14.39 9.94 13.4 10.46 12.92 11.24V10.13H10.13V18.5H12.92V13.57C12.92 12.8 13.54 12.17 14.31 12.17A1.4 1.4 0 0 1 15.71 13.57V18.5H18.5M6.88 8.56A1.68 1.68 0 0 0 8.56 6.88C8.56 5.95 7.81 5.19 6.88 5.19A1.69 1.69 0 0 0 5.19 6.88C5.19 7.81 5.95 8.56 6.88 8.56M8.27 18.5V10.13H5.5V18.5H8.27Z" />
    </svg>
  );
}

const UNIQUE_FEATURES = [
  {
    icon: ShieldCheck,
    title: "Leak-Free ML Pipelines",
    desc: "Every imputer, scaler, and encoder is fitted strictly inside stratified cross-validation folds — with subject-level grouping for Parkinson's voice data.",
  },
  {
    icon: Activity,
    title: "Calibrated Risk Probabilities",
    desc: "Winning models are calibrated via out-of-fold Brier score comparison (sigmoid vs. isotonic) so percentages reflect real likelihoods.",
  },
  {
    icon: Sparkles,
    title: "Live Drift & Outlier Alerts",
    desc: "Flags out-of-range values, extreme z-scores, and unseen categories at prediction time so you always know when a model is extrapolating.",
  },
  {
    icon: Sliders,
    title: "Interactive What-If Simulator",
    desc: "Adjust key clinical sliders and watch the calibrated risk score respond live against your baseline assessment.",
  },
  {
    icon: FileDown,
    title: "Downloadable PDF Reports",
    desc: "Export a clean, printable A4 screening report with inputs, risk tier, drift alerts, contributing features, and artifact checksum.",
  },
  {
    icon: FileSpreadsheet,
    title: "Batch CSV Screening",
    desc: "Upload a CSV of up to 500 records, filter by risk tier, and export scored results — built for rapid research workflows.",
  },
];

const BENEFITS = [
  {
    step: "01",
    title: "Select a Module",
    desc: "Choose from Diabetes, Heart Disease, Parkinson's, Breast Cancer, or Lung Cancer — no login or signup required.",
  },
  {
    step: "02",
    title: "Enter or Simulate Inputs",
    desc: "Type clinical values, load typical defaults, or upload a CSV to compare scenarios with calibrated risk gauges.",
  },
  {
    step: "03",
    title: "Understand & Export",
    desc: "Inspect contributing features, drift alerts, and model metrics — then download a PDF report or JSON summary.",
  },
];

const PRIVACY_ITEMS = [
  {
    icon: Lock,
    title: "No Account or Sign-Up",
    desc: "Use every screening module completely free with zero registration, ads, or paywalls.",
  },
  {
    icon: ShieldCheck,
    title: "Privacy-First Design",
    desc: "PDF reports are generated directly in your browser. Never enter real patient names, IDs, or personal contact details.",
  },
  {
    icon: BarChart3,
    title: "Transparent & Auditable",
    desc: "Every model includes a live Model Card with held-out metrics, calibration method, dataset provenance, and SHA-256 checksum.",
  },
];

export default function LandingPage({ diseases, dark, onToggleDark, onStart }) {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-800/80 dark:bg-slate-950/80">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="grid h-9 w-9 place-items-center rounded-xl bg-teal-600 text-white shadow-sm shadow-teal-600/30">
              <HeartPulse className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-extrabold tracking-tight">MedDetectives</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">
                Clinical ML Risk Studio
              </div>
            </div>
          </div>

          <nav className="hidden items-center gap-6 text-xs font-semibold text-slate-600 dark:text-slate-300 md:flex">
            <a href="#features" className="hover:text-teal-600 dark:hover:text-teal-400">
              Features
            </a>
            <a href="#privacy" className="hover:text-teal-600 dark:hover:text-teal-400">
              Privacy &amp; Trust
            </a>
            <a href="#team" className="hover:text-teal-600 dark:hover:text-teal-400">
              Team
            </a>
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onToggleDark}
              className="rounded-lg border border-slate-200 p-2 text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              title={dark ? "Switch to light mode" : "Switch to dark mode"}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={() => onStart()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-teal-600 px-4 py-2 text-xs font-semibold text-white shadow-sm shadow-teal-600/25 transition hover:bg-teal-700"
            >
              Launch App <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="relative overflow-hidden border-b border-slate-200/70 bg-gradient-to-b from-teal-50/70 via-white to-slate-50 dark:border-slate-800/70 dark:from-teal-950/25 dark:via-slate-950 dark:to-slate-950">
        <div className="mx-auto max-w-6xl px-4 py-16 text-center sm:px-6 sm:py-22">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-teal-200 bg-white px-3.5 py-1 text-xs font-semibold text-teal-700 shadow-sm dark:border-teal-800 dark:bg-slate-900 dark:text-teal-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            Final Year Project &bull; Narula Institute of Technology &bull; Free &amp; Open-Source
          </div>

          <h1 className="mx-auto max-w-3xl text-3xl font-extrabold tracking-tight sm:text-5xl sm:leading-[1.12]">
            Transparent, calibrated{" "}
            <span className="text-teal-600 dark:text-teal-400">multi-disease ML screening</span>{" "}
            in one studio
          </h1>

          <p className="mx-auto mt-5 max-w-2xl text-sm leading-relaxed text-slate-600 dark:text-slate-300 sm:text-base">
            Built by a team of four ML developers, <strong>MedDetectives</strong> combines
            leak-free clinical pipelines, drift monitoring, live What-If simulation, batch CSV
            scoring, and downloadable PDF screening reports — completely free for research and
            learning.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => onStart()}
              className="inline-flex items-center gap-2 rounded-xl bg-teal-600 px-6 py-3 text-sm font-semibold text-white shadow-md shadow-teal-600/25 transition hover:-translate-y-0.5 hover:bg-teal-700"
            >
              Start Free Assessment <ArrowRight className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => onStart(undefined, "metrics")}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3 text-sm font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <BarChart3 className="h-4 w-4" /> Explore Model Cards
            </button>
            <a
              href="https://www.ijcrt.org/papers/IJCRT2406719.pdf"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50/70 px-5 py-3 text-sm font-semibold text-teal-700 transition hover:bg-teal-100 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300 dark:hover:bg-teal-950"
            >
              <FileDown className="h-4 w-4" /> Read Research Paper
            </a>
          </div>

          {/* Disease quick-launch strip */}
          {diseases?.length > 0 && (
            <div className="mt-12 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {diseases.map((d) => (
                <button
                  key={d.key}
                  type="button"
                  onClick={() => onStart(d.key, "assess")}
                  className="group rounded-2xl border border-slate-200 bg-white p-4 text-left shadow-sm transition hover:-translate-y-0.5 hover:border-teal-400 hover:shadow-md dark:border-slate-800 dark:bg-slate-900 dark:hover:border-teal-600"
                >
                  <div className="flex items-center justify-between">
                    <HeartPulse className="h-4 w-4 text-teal-600 dark:text-teal-400" />
                    <span className="font-mono text-[10px] text-slate-400">{d.num_features}f</span>
                  </div>
                  <div className="mt-2.5 text-sm font-bold group-hover:text-teal-700 dark:group-hover:text-teal-300">
                    {d.display_name.replace(" Prediction", "").replace(" Classification", "")}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">Launch module →</div>
                </button>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* What makes it unique */}
      <section id="features" className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <div className="mx-auto max-w-2xl text-center">
          <div className="text-xs font-bold uppercase tracking-widest text-teal-600 dark:text-teal-400">
            What Makes It Unique
          </div>
          <h2 className="mt-2 text-2xl font-extrabold tracking-tight sm:text-3xl">
            Engineered like a production ML system — not a demo form
          </h2>
        </div>

        <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {UNIQUE_FEATURES.map(({ icon: Icon, title, desc }) => (
            <div
              key={title}
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-teal-300 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-teal-700"
            >
              <div className="mb-3 grid h-10 w-10 place-items-center rounded-xl bg-teal-50 text-teal-600 dark:bg-teal-950/60 dark:text-teal-400">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-sm font-bold">{title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                {desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* How users benefit */}
      <section className="border-y border-slate-200 bg-white py-16 dark:border-slate-800 dark:bg-slate-900/50">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="mx-auto max-w-2xl text-center">
            <div className="text-xs font-bold uppercase tracking-widest text-teal-600 dark:text-teal-400">
              How It Works
            </div>
            <h2 className="mt-2 text-2xl font-extrabold tracking-tight sm:text-3xl">
              From raw clinical inputs to a shareable report in 3 steps
            </h2>
          </div>

          <div className="mt-10 grid gap-6 md:grid-cols-3">
            {BENEFITS.map((b) => (
              <div
                key={b.step}
                className="rounded-2xl border border-slate-200 bg-slate-50 p-6 dark:border-slate-800 dark:bg-slate-950"
              >
                <div className="font-mono text-2xl font-extrabold text-teal-600 dark:text-teal-400">
                  {b.step}
                </div>
                <h3 className="mt-2 text-base font-bold">{b.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  {b.desc}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Privacy & Disclaimer */}
      <section id="privacy" className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <div className="mx-auto max-w-2xl text-center">
          <div className="text-xs font-bold uppercase tracking-widest text-teal-600 dark:text-teal-400">
            Privacy, Trust &amp; Safety
          </div>
          <h2 className="mt-2 text-2xl font-extrabold tracking-tight sm:text-3xl">
            Built to be transparent, free, and responsible
          </h2>
        </div>

        <div className="mt-10 grid gap-5 md:grid-cols-3">
          {PRIVACY_ITEMS.map(({ icon: Icon, title, desc }) => (
            <div
              key={title}
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
            >
              <Icon className="mb-3 h-5 w-5 text-teal-600 dark:text-teal-400" />
              <h3 className="text-sm font-bold">{title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                {desc}
              </p>
            </div>
          ))}
        </div>

        <div className="mt-6 rounded-2xl border border-amber-200 bg-amber-50 p-5 text-xs leading-relaxed text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200">
          <strong>Medical &amp; Research Disclaimer:</strong> MedDetectives is an educational and
          research screening tool trained on public clinical datasets. It does{" "}
          <strong>not</strong> provide medical advice, diagnosis, or treatment recommendations.
          Always consult a qualified healthcare professional for medical decisions. Please do not
          submit personally identifiable information (PII) or protected health information (PHI).
        </div>
      </section>

      {/* Meet the 4 Team Members */}
      <section
        id="team"
        className="border-t border-slate-200 bg-white py-16 dark:border-slate-800 dark:bg-slate-900/50"
      >
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="mx-auto max-w-2xl text-center">
            <div className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-widest text-teal-600 dark:text-teal-400">
              <Users className="h-3.5 w-3.5" /> Meet the Builders
            </div>
            <h2 className="mt-2 text-2xl font-extrabold tracking-tight sm:text-3xl">
              Created by four dedicated ML developers
            </h2>
            <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
              Developed as a <strong>Final Year Project</strong> at{" "}
              <strong>Narula Institute of Technology</strong>, accompanying our{" "}
              <strong>research paper publication</strong> on multi-disease machine learning
              prediction. Connect with the team on LinkedIn for collaborations, paper requests, or
              feedback.
            </p>
          </div>

          <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {DEVELOPERS.map((dev) => (
              <a
                key={dev.name}
                href={dev.linkedin}
                target="_blank"
                rel="noopener noreferrer"
                className="group flex items-center gap-3.5 rounded-2xl border border-slate-200 bg-slate-50 p-4 transition hover:-translate-y-0.5 hover:border-[#0a66c2] hover:bg-white hover:shadow-md dark:border-slate-800 dark:bg-slate-950 dark:hover:border-[#0a66c2] dark:hover:bg-slate-900"
              >
                <div className="grid h-12 w-12 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-teal-600 to-emerald-500 text-sm font-bold text-white shadow-sm">
                  {dev.initials}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-bold">{dev.name}</div>
                  <div className="truncate text-xs text-slate-500">{dev.role}</div>
                  <div className="mt-1 inline-flex items-center gap-1 text-[11px] font-semibold text-[#0a66c2]">
                    <LinkedInIcon className="h-3 w-3" /> LinkedIn
                  </div>
                </div>
              </a>
            ))}
          </div>

          <div className="mt-12 text-center">
            <button
              type="button"
              onClick={() => onStart()}
              className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-6 py-3 text-sm font-semibold text-white transition hover:bg-slate-800 dark:bg-teal-600 dark:hover:bg-teal-700"
            >
              Try MedDetectives Free <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-slate-200 px-4 py-6 text-center text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
        MedDetectives v2.0 &bull; Final Year Project, Narula Institute of Technology &bull;{" "}
        <a
          href="https://www.ijcrt.org/papers/IJCRT2406719.pdf"
          target="_blank"
          rel="noopener noreferrer"
          className="font-medium text-teal-700 hover:underline dark:text-teal-400"
        >
          IJCRT Research Paper (IJCRT2406719)
        </a>{" "}
        &bull; MIT License
      </footer>
    </div>
  );
}
