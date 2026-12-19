export default function RiskGauge({ probability = 0, threshold = 0.5, riskLevel = "Low" }) {
  const radius = 84;
  const arcLength = Math.PI * radius;
  const clamped = Math.min(Math.max(probability, 0), 1);
  const offset = arcLength * (1 - clamped);

  const colorMap = {
    Low: "#10b981",
    Moderate: "#f59e0b",
    High: "#ef4444",
  };
  const stroke = colorMap[riskLevel] || "#0d9488";

  const angle = Math.PI * (1 - Math.min(Math.max(threshold, 0), 1));
  const cx = 110;
  const cy = 108;
  const x1 = cx + (radius - 13) * Math.cos(angle);
  const y1 = cy - (radius - 13) * Math.sin(angle);
  const x2 = cx + (radius + 13) * Math.cos(angle);
  const y2 = cy - (radius + 13) * Math.sin(angle);

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 220 126" className="w-64 max-w-full overflow-visible" aria-hidden="true">
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="currentColor"
          strokeWidth="15"
          strokeLinecap="round"
          className="text-slate-200 dark:text-slate-800"
        />
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={stroke}
          strokeWidth="15"
          strokeLinecap="round"
          strokeDasharray={arcLength}
          strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 600ms cubic-bezier(0.22, 1, 0.36, 1), stroke 300ms ease" }}
        />
        <line
          x1={x1}
          y1={y1}
          x2={x2}
          y2={y2}
          stroke="currentColor"
          strokeWidth="3"
          strokeLinecap="round"
          className="text-slate-800 dark:text-slate-100"
        />
      </svg>
      <div className="-mt-9 text-center">
        <div className="text-4xl font-extrabold tracking-tight tabular-nums">
          {(clamped * 100).toFixed(1)}%
        </div>
        <div className="mt-1 text-xs font-medium text-slate-500 dark:text-slate-400">
          Calibrated Risk &bull; Threshold{" "}
          <span className="font-mono text-slate-700 dark:text-slate-200">
            {threshold.toFixed(2)}
          </span>
        </div>
      </div>
    </div>
  );
}
