import { useEffect, useRef, useState } from "react";
import { Activity, FileUp, Upload, Video } from "lucide-react";
import {
  analyzeSample,
  analyzeUpload,
  fetchClasses,
  fetchModels,
  fetchSamples,
} from "./api";
import { ActivityLogView } from "./components/ActivityLogView";
import { HomePage } from "./components/HomePage";
import { ModelPrivacyView } from "./components/ModelPrivacyView";
import { ResultPanel } from "./components/ResultPanel";
import { WebcamRecorder } from "./components/WebcamRecorder";
import type {
  ActivityClass,
  AnalysisResult,
  LogEntry,
  ModelInfo,
  SampleItem,
} from "./types";

type Tab = "home" | "analyze" | "log" | "model";
type InputMode = "upload" | "webcam" | "samples";

const LOG_STORAGE_KEY = "caresense_activity_log_v1";

export default function App() {
  const [tab, setTab] = useState<Tab>("home");
  const [inputMode, setInputMode] = useState<InputMode>("upload");

  const [backendError, setBackendError] = useState<string | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [classes, setClasses] = useState<ActivityClass[]>([]);
  const [categories, setCategories] = useState<string[]>([]);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);

  const [logEntries, setLogEntries] = useState<LogEntry[]>(() => {
    try {
      const saved = localStorage.getItem(LOG_STORAGE_KEY);
      return saved ? (JSON.parse(saved) as LogEntry[]) : [];
    } catch {
      return [];
    }
  });

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadInitialData = async () => {
    setBackendError(null);
    try {
      const [m, s, c] = await Promise.all([
        fetchModels(),
        fetchSamples(),
        fetchClasses(),
      ]);
      setModels(m.models);
      setSelectedModel(m.default_model ?? m.models[0]?.id ?? "");
      setSamples(s.samples);
      setClasses(c.classes);
      setCategories(c.categories);
    } catch (err) {
      setBackendError(
        err instanceof Error ? err.message : "Could not reach FastAPI backend."
      );
    }
  };

  useEffect(() => {
    void loadInitialData();
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(LOG_STORAGE_KEY, JSON.stringify(logEntries.slice(0, 50)));
    } catch {
      // ignore quota errors
    }
  }, [logEntries]);

  const recordResult = (res: AnalysisResult) => {
    setResult(res);
    setLogEntries((prev) => [
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toISOString(),
        result: res,
      },
      ...prev,
    ]);
  };

  const handleFileAnalyze = async (file: File, sourceKind: "upload" | "webcam") => {
    setError(null);
    setActiveSampleId(null);
    setLoading(true);
    try {
      const res = await analyzeUpload(file, {
        model_id: selectedModel || undefined,
        tta_flip: true,
        tta_crop: false,
        source_kind: sourceKind,
      });
      recordResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze clip.");
    } finally {
      setLoading(false);
    }
  };

  const handleSampleClick = async (sample: SampleItem) => {
    setError(null);
    setActiveSampleId(sample.id);
    setLoading(true);
    try {
      const res = await analyzeSample(sample.id, {
        model_id: selectedModel || undefined,
        tta_flip: true,
        tta_crop: false,
      });
      recordResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze sample.");
    } finally {
      setLoading(false);
    }
  };

  const switchTab = (nextTab: Tab) => {
    setTab(nextTab);
    window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
  };

  const openDemo = (mode?: InputMode) => {
    if (mode) setInputMode(mode);
    switchTab("analyze");
  };

  const usesFloatingHeader = true;

  return (
    <div className="flex min-h-screen flex-col bg-white text-slate-900">
      <header
        className={`z-30 transition-colors ${
          usesFloatingHeader
            ? "fixed inset-x-0 top-0 bg-transparent"
            : "sticky top-0 border-b border-slate-200 bg-white/95 backdrop-blur"
        }`}
      >
        <div className="mx-auto flex max-w-6xl flex-col gap-2.5 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:gap-4 sm:py-3.5 sm:px-6">
          <button
            type="button"
            onClick={() => switchTab("home")}
            className="flex items-center gap-2.5 self-start text-left sm:self-auto"
          >
            <svg
              viewBox="0 0 24 24"
              className="h-7 w-7 text-slate-900"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="12" cy="7.5" r="2.2" fill="currentColor" stroke="none" />
              <path d="M6.5 14.5c1.6-2 3.4-3 5.5-3s3.9 1 5.5 3" />
              <path d="M4 18.5c2.4-2.5 5-3.7 8-3.7s5.6 1.2 8 3.7" opacity="0.55" />
              <path d="M18.5 5.5a8.5 8.5 0 0 1 0 9" opacity="0.45" />
            </svg>
            <div>
              <span className="block text-sm font-semibold tracking-tight text-slate-900">
                CareSense
              </span>
              <span
                className={`hidden text-[11px] sm:block ${
                  usesFloatingHeader ? "text-slate-800/80" : "text-slate-500"
                }`}
              >
                CUHK-X Privacy HAR
              </span>
            </div>
          </button>

          <nav
            className={`no-scrollbar flex max-w-full items-center gap-1 overflow-x-auto rounded-full p-1 backdrop-blur-md transition ${
              usesFloatingHeader
                ? "border border-white/45 bg-white/30 shadow-sm"
                : "border border-slate-200/80 bg-slate-100/80"
            }`}
          >
            {(
              [
                ["home", "Home"],
                ["analyze", "Live Demo"],
                ["log", `Activity Log (${logEntries.length})`],
                ["model", "Model & Privacy"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => switchTab(key)}
                className={`shrink-0 whitespace-nowrap rounded-full px-3 py-1.5 text-[11px] font-medium transition sm:px-3.5 sm:text-xs ${
                  tab === key
                    ? "bg-white/95 text-slate-900 shadow-xs"
                    : usesFloatingHeader
                      ? "text-slate-900/85 hover:bg-white/25 hover:text-slate-950"
                      : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main
        className={
          usesFloatingHeader
            ? "w-full flex-1"
            : "mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6"
        }
      >
        <div key={tab} className="page-enter">
        {backendError && !usesFloatingHeader && (
          <div className="mb-5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
            <span className="font-semibold">Backend not connected:</span> {backendError}. Start FastAPI
            locally (<code className="font-mono">python -m uvicorn backend.app:app --reload --port 8000</code>) or set{" "}
            <code className="font-mono">VITE_API_URL</code> in Netlify.
          </div>
        )}

        {tab === "home" && (
          <HomePage
            samples={samples}
            selectedModel={selectedModel}
            onOpenDemo={openDemo}
            onResultReady={(res) => recordResult(res)}
          />
        )}

        {tab === "analyze" && (
          <div className="bg-gradient-to-b from-[#CBE2EE] via-[#EEF5F9] via-45% to-white">
            <section className="w-full pt-32 pb-10 sm:pt-28 sm:pb-12">
              <div className="mx-auto max-w-6xl px-4 sm:px-6">
                <div className="grid gap-8 lg:grid-cols-12 lg:items-end lg:gap-10">
                  <div className="lg:col-span-6">
                    <h1 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-5xl">
                      Live Demo
                    </h1>
                    <p className="mt-3 max-w-lg text-sm leading-relaxed text-slate-700 sm:text-base">
                      Upload a clip, record 5 seconds from your webcam, or test a real CUHK-X depth
                      sample.
                    </p>

                    <div className="mt-6 flex w-full rounded-full border border-white/70 bg-white/55 p-1 backdrop-blur-md sm:mt-7 sm:inline-flex sm:w-auto">
                      {(
                        [
                          ["upload", "Upload Clip", Upload],
                          ["webcam", "5s Webcam", Video],
                          ["samples", "Samples", Activity],
                        ] as const
                      ).map(([mode, label, Icon]) => (
                        <button
                          key={mode}
                          type="button"
                          onClick={() => setInputMode(mode)}
                          className={`inline-flex flex-1 items-center justify-center gap-1.5 rounded-full px-3 py-2 text-xs font-medium transition sm:flex-initial sm:px-4 ${
                            inputMode === mode
                              ? "bg-white text-slate-900 shadow-xs"
                              : "text-slate-900/85 hover:bg-white/25"
                          }`}
                        >
                          <Icon className="h-3.5 w-3.5 shrink-0" />
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="lg:col-span-6">
                    {inputMode === "upload" && (
                      <div>
                        <input
                          ref={fileInputRef}
                          type="file"
                          accept=".mp4,.webm,.mov,.avi,.mkv,.npy,.npz"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (f) void handleFileAnalyze(f, "upload");
                            e.target.value = "";
                          }}
                        />
                        <button
                          type="button"
                          disabled={loading}
                          onClick={() => fileInputRef.current?.click()}
                          onDragOver={(e) => e.preventDefault()}
                          onDrop={(e) => {
                            e.preventDefault();
                            const f = e.dataTransfer.files?.[0];
                            if (f) void handleFileAnalyze(f, "upload");
                          }}
                          className="flex w-full flex-col items-center justify-center rounded-2xl bg-white px-6 py-12 text-center shadow-sm transition hover:shadow-md disabled:opacity-50"
                        >
                          <FileUp className="mb-3 h-6 w-6 text-slate-700" />
                          <p className="text-sm font-medium text-slate-900">
                            Drop a video or depth file here
                          </p>
                          <p className="mt-1 text-xs text-slate-500">
                            .mp4, .webm, .mov, .npy, or .npz
                          </p>
                        </button>
                      </div>
                    )}

                    {inputMode === "webcam" && (
                      <div className="rounded-2xl bg-white p-5 shadow-sm">
                        <WebcamRecorder
                          disabled={loading}
                          onRecorded={(file) => void handleFileAnalyze(file, "webcam")}
                        />
                      </div>
                    )}

                    {inputMode === "samples" && (
                      <div className="max-h-60 space-y-1.5 overflow-y-auto rounded-2xl bg-white p-3 shadow-sm">
                        {samples.map((s) => {
                          const active = activeSampleId === s.id;
                          return (
                            <button
                              key={s.id}
                              type="button"
                              disabled={loading}
                              onClick={() => void handleSampleClick(s)}
                              className={`flex w-full items-center justify-between rounded-xl px-3.5 py-2.5 text-left text-xs transition ${
                                active
                                  ? "bg-slate-900 text-white"
                                  : "text-slate-800 hover:bg-slate-100"
                              }`}
                            >
                              <div>
                                <span className="font-medium">{s.label_name}</span>
                                <span
                                  className={`ml-2 text-[11px] ${
                                    active ? "text-slate-300" : "text-slate-500"
                                  }`}
                                >
                                  User {s.user_id}
                                </span>
                              </div>
                              <span
                                className={`font-mono text-[11px] ${
                                  active ? "text-slate-300" : "text-slate-400"
                                }`}
                              >
                                {s.id}
                              </span>
                            </button>
                          );
                        })}
                        {samples.length === 0 && (
                          <p className="py-4 text-center text-xs text-slate-600">
                            Start the FastAPI backend to load dataset samples.
                          </p>
                        )}
                      </div>
                    )}

                    {error && (
                      <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
                        {error}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </section>

            <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
              {backendError && (
                <div className="mb-6 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
                  <span className="font-semibold">Backend not connected:</span> {backendError}.
                </div>
              )}
              <ResultPanel result={result} loading={loading} />
            </section>
          </div>
        )}

        {tab === "log" && (
          <ActivityLogView
            entries={logEntries}
            onSelectResult={(res) => {
              setResult(res);
              setTab("analyze");
            }}
            onClear={() => setLogEntries([])}
          />
        )}

        {tab === "model" && (
          <ModelPrivacyView classes={classes} categories={categories} />
        )}
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-5 text-xs text-slate-500 sm:px-6">
          <span>CareSense · CUHK-X Small Model Track · Privacy-Preserving HAR</span>
          <div className="flex items-center gap-4">
            <button type="button" onClick={() => setTab("home")} className="hover:text-slate-800">
              Home
            </button>
            <button
              type="button"
              onClick={() => openDemo("upload")}
              className="hover:text-slate-800"
            >
              Live Demo
            </button>
            <button type="button" onClick={() => setTab("model")} className="hover:text-slate-800">
              Model &amp; Privacy
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
