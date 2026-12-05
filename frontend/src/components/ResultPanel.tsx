import { useEffect, useState } from "react";
import { Activity, AlertTriangle, Check, Cpu, Download, EyeOff, Server } from "lucide-react";
import type { AnalysisResult } from "../types";

const LOADER_STEPS = [
  { label: "Connect API", detail: "Connecting to CareSense backend...", Icon: Server },
  { label: "Depth Mask", detail: "Converting frames to depth silhouettes...", Icon: EyeOff },
  { label: "3D ResNet", detail: "Scoring temporal motion windows...", Icon: Cpu },
  { label: "Timeline", detail: "Preparing activity breakdown...", Icon: Activity },
];

function AnalysisLoader() {
  const [step, setStep] = useState(0);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const start = Date.now();
    const timer = window.setInterval(() => {
      const sec = (Date.now() - start) / 1000;
      setElapsed(sec);
      if (sec < 1.2) setStep(0);
      else if (sec < 2.6) setStep(1);
      else if (sec < 4.5) setStep(2);
      else setStep(3);
    }, 200);
    return () => window.clearInterval(timer);
  }, []);

  const current = LOADER_STEPS[step];

  return (
    <div className="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-slate-200 bg-white px-6 py-12 text-center">
      <h3 className="text-xl font-semibold tracking-tight text-slate-900">
        Analyzing Activity
      </h3>
      <p className="mt-1.5 text-sm text-slate-500">
        {elapsed > 6
          ? "Preparing the model workspace for your first clip..."
          : current.detail}
      </p>

      <div className="mt-10 w-full max-w-xl">
        <div className="relative flex items-start justify-between">
          <div className="absolute top-5 right-8 left-8 h-[2px] bg-slate-200" />
          <div
            className="absolute top-5 left-8 h-[2px] bg-slate-900 transition-all duration-500"
            style={{ width: `calc(${(step / (LOADER_STEPS.length - 1)) * 100}% - ${step === 0 ? 0 : 4}rem)` }}
          />

          {LOADER_STEPS.map(({ label, Icon }, idx) => {
            const done = idx < step;
            const active = idx === step;
            return (
              <div key={label} className="relative z-10 flex w-20 flex-col items-center">
                <div
                  className={`flex h-10 w-10 items-center justify-center rounded-full border-2 transition-all duration-300 ${
                    active
                      ? "border-slate-900 bg-[#CBE2EE] text-slate-900 shadow-[0_0_0_6px_rgba(127,180,203,0.28)]"
                      : done
                        ? "border-slate-900 bg-slate-900 text-white"
                        : "border-slate-200 bg-white text-slate-400"
                  }`}
                >
                  {done ? <Check className="h-4 w-4" /> : <Icon className="h-4 w-4" />}
                </div>
                <span
                  className={`mt-2.5 text-xs font-medium transition-colors ${
                    active || done ? "text-slate-900" : "text-slate-400"
                  }`}
                >
                  {label}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

interface ResultPanelProps {
  result: AnalysisResult | null;
  loading: boolean;
}

export function exportResultCsv(result: AnalysisResult) {
  const header = [
    "window_index",
    "start_sec",
    "end_sec",
    "activity",
    "category",
    "confidence",
    "source",
    "model_id",
  ];
  const rows = result.timeline.map((w) => [
    w.window_index,
    w.start_sec,
    w.end_sec,
    `"${w.label_name}"`,
    `"${w.category}"`,
    (w.confidence * 100).toFixed(1) + "%",
    `"${result.source}"`,
    result.model_id,
  ]);
  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `activity-report-${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

export function ResultPanel({ result, loading }: ResultPanelProps) {
  if (loading) {
    return <AnalysisLoader />;
  }

  if (!result) {
    return (
      <div className="py-12 text-center">
        <p className="text-base font-medium text-slate-900">Ready to analyze</p>
        <p className="mt-1.5 text-sm text-slate-500">
          Select a clip, 5-second webcam test, or dataset sample above to view the breakdown.
        </p>
      </div>
    );
  }

  const warningAlerts = result.alerts.filter((a) => a.severity === "warning");

  return (
    <div className="space-y-6">
      {warningAlerts.map((alert, idx) => (
        <div
          key={`${alert.label_id}-${idx}`}
          className="flex items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
          <span>
            <strong className="font-medium">{alert.title}:</strong> {alert.detail}
          </span>
        </div>
      ))}

      <div className="rounded-2xl border border-slate-200 bg-white p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs text-slate-500">
              {result.source} · {result.duration_sec}s
            </p>
            <div className="mt-1.5 flex flex-wrap items-baseline gap-3">
              <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
                {result.primary.label_name}
              </h2>
              <span className="text-sm tabular-nums text-slate-500">
                {(result.primary.confidence * 100).toFixed(1)}% confidence
              </span>
            </div>
            {result.ground_truth && (
              <p className="mt-1 text-xs text-slate-500">
                Expected: {result.ground_truth.label_name}
              </p>
            )}
          </div>

          <button
            type="button"
            onClick={() => exportResultCsv(result)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 transition hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </button>
        </div>

        <div className="mt-6 border-t border-slate-100 pt-5">
          <p className="mb-3 text-xs font-medium text-slate-600">
            Anonymized Depth Preview
          </p>
          <div className="grid grid-cols-4 gap-2.5 sm:grid-cols-8">
            {result.previews.map((src, i) => (
              <div
                key={i}
                className="overflow-hidden rounded-lg border border-slate-200 bg-slate-900"
              >
                <img
                  src={src}
                  alt={`Anonymized frame ${i + 1}`}
                  className="aspect-square w-full object-cover"
                />
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Timestamped Breakdown
          </h3>
          <div className="mt-4 divide-y divide-slate-100">
            {result.timeline.map((win) => (
              <div
                key={win.window_index}
                className="flex items-center justify-between py-3 text-sm"
              >
                <div>
                  <span className="text-xs tabular-nums text-slate-500">
                    {win.start_sec.toFixed(1)}s to {win.end_sec.toFixed(1)}s
                  </span>
                  <p className="mt-0.5 font-medium text-slate-900">{win.label_name}</p>
                </div>
                <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs font-medium tabular-nums text-slate-700">
                  {(win.confidence * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Top-5 Predictions
          </h3>
          <div className="mt-4 space-y-3.5">
            {result.top5.map((item, idx) => {
              const pct = Math.round(item.confidence * 1000) / 10;
              return (
                <div key={item.label_id}>
                  <div className="flex items-center justify-between text-sm">
                    <span className={idx === 0 ? "font-semibold text-slate-900" : "text-slate-700"}>
                      {item.label_name}
                    </span>
                    <span className="text-xs tabular-nums text-slate-600">{pct.toFixed(1)}%</span>
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      className={`h-full rounded-full ${idx === 0 ? "bg-slate-900" : "bg-slate-400"}`}
                      style={{ width: `${Math.max(pct, 2)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
