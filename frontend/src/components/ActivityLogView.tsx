import { useState } from "react";
import { Download, Trash2 } from "lucide-react";
import type { AnalysisResult, LogEntry } from "../types";

interface ActivityLogViewProps {
  entries: LogEntry[];
  onSelectResult: (result: AnalysisResult) => void;
  onClear: () => void;
}

export function ActivityLogView({ entries, onSelectResult, onClear }: ActivityLogViewProps) {
  const [filter, setFilter] = useState<"all" | "alerts">("all");

  const filtered =
    filter === "alerts"
      ? entries.filter((e) => e.result.alerts.some((a) => a.severity === "warning"))
      : entries;

  const alertCount = entries.filter((e) =>
    e.result.alerts.some((a) => a.severity === "warning")
  ).length;

  const downloadFullCsv = () => {
    const header = [
      "timestamp",
      "source",
      "activity",
      "category",
      "confidence",
      "alerts",
    ];
    const rows = entries.map((e) => [
      e.timestamp,
      `"${e.result.source}"`,
      `"${e.result.primary.label_name}"`,
      `"${e.result.primary.category}"`,
      (e.result.primary.confidence * 100).toFixed(1) + "%",
      `"${e.result.alerts.map((a) => a.title).join("; ")}"`,
    ]);
    const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `caresense-activity-log-${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bg-gradient-to-b from-[#CBE2EE] via-[#EEF5F9] via-45% to-white">
      <section className="w-full pt-32 pb-8 sm:pt-28 sm:pb-10">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="flex flex-wrap items-end justify-between gap-6">
            <div>
              <h1 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-5xl">
                Activity Log
              </h1>
              <p className="mt-3 max-w-lg text-sm leading-relaxed text-slate-700 sm:text-base">
                Session history of analyzed clips, detected actions, and care alerts.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <div className="inline-flex rounded-full border border-white/70 bg-white/55 p-1 backdrop-blur-md">
                <button
                  type="button"
                  onClick={() => setFilter("all")}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                    filter === "all"
                      ? "bg-white text-slate-900 shadow-xs"
                      : "text-slate-800 hover:bg-white/30"
                  }`}
                >
                  All ({entries.length})
                </button>
                <button
                  type="button"
                  onClick={() => setFilter("alerts")}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                    filter === "alerts"
                      ? "bg-white text-slate-900 shadow-xs"
                      : "text-slate-800 hover:bg-white/30"
                  }`}
                >
                  Alerts ({alertCount})
                </button>
              </div>

              <button
                type="button"
                disabled={entries.length === 0}
                onClick={downloadFullCsv}
                className="inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-medium text-slate-900 shadow-xs transition hover:bg-slate-50 disabled:opacity-40"
              >
                <Download className="h-3.5 w-3.5" />
                Export CSV
              </button>

              <button
                type="button"
                disabled={entries.length === 0}
                onClick={onClear}
                className="inline-flex items-center gap-1.5 rounded-full bg-white/60 px-3.5 py-2 text-xs font-medium text-slate-800 transition hover:bg-white disabled:opacity-40"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear
              </button>
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 pb-16 sm:px-6">
        <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white">
          {filtered.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-base font-medium text-slate-900">No logged events</p>
              <p className="mt-1 text-sm text-slate-500">
                Analyze a clip in Live Demo to record it here.
              </p>
            </div>
          ) : (
            <>
              <div className="divide-y divide-slate-100 sm:hidden">
                {filtered.map((entry) => {
                  const warnAlert = entry.result.alerts.find((a) => a.severity === "warning");
                  return (
                    <div key={entry.id} className="flex items-center justify-between gap-3 p-4">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-slate-900">
                          {entry.result.primary.label_name}
                        </p>
                        <p className="mt-0.5 truncate text-xs text-slate-500">
                          {new Date(entry.timestamp).toLocaleTimeString()} ·{" "}
                          {(entry.result.primary.confidence * 100).toFixed(1)}% ·{" "}
                          {entry.result.source}
                        </p>
                        {warnAlert && (
                          <span className="mt-1.5 inline-flex rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800">
                            {warnAlert.tag}
                          </span>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => onSelectResult(entry.result)}
                        className="shrink-0 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-900 hover:bg-slate-50"
                      >
                        View
                      </button>
                    </div>
                  );
                })}
              </div>

              <div className="hidden overflow-x-auto sm:block">
                <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-200 bg-slate-50/70 text-xs text-slate-500">
                  <tr>
                    <th className="px-6 py-3.5 font-medium">Time</th>
                    <th className="px-6 py-3.5 font-medium">Source</th>
                    <th className="px-6 py-3.5 font-medium">Detected Activity</th>
                    <th className="px-6 py-3.5 font-medium">Confidence</th>
                    <th className="px-6 py-3.5 font-medium">Status</th>
                    <th className="px-6 py-3.5 text-right font-medium"></th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filtered.map((entry) => {
                    const warnAlert = entry.result.alerts.find((a) => a.severity === "warning");
                    return (
                      <tr key={entry.id} className="hover:bg-slate-50/70">
                        <td className="whitespace-nowrap px-6 py-4 text-xs tabular-nums text-slate-500">
                          {new Date(entry.timestamp).toLocaleTimeString()}
                        </td>
                        <td className="px-6 py-4 text-xs text-slate-600">
                          {entry.result.source}
                        </td>
                        <td className="px-6 py-4 font-medium text-slate-900">
                          {entry.result.primary.label_name}
                        </td>
                        <td className="px-6 py-4 text-xs tabular-nums text-slate-700">
                          {(entry.result.primary.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="px-6 py-4">
                          {warnAlert ? (
                            <span className="inline-flex rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800">
                              {warnAlert.tag}
                            </span>
                          ) : (
                            <span className="text-xs text-slate-500">Normal</span>
                          )}
                        </td>
                        <td className="px-6 py-4 text-right">
                          <button
                            type="button"
                            onClick={() => onSelectResult(entry.result)}
                            className="text-xs font-medium text-slate-900 hover:underline"
                          >
                            View
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
