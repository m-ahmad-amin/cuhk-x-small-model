import type {
  ActivityClass,
  AnalysisResult,
  HealthResponse,
  ModelInfo,
  SampleItem,
} from "./types";

const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      // ignore non-json
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return request("/api/health");
}

export function fetchModels(): Promise<{ default_model: string | null; models: ModelInfo[] }> {
  return request("/api/models");
}

export function fetchSamples(): Promise<{ samples: SampleItem[] }> {
  return request("/api/samples");
}

export function fetchClasses(): Promise<{
  total: number;
  categories: string[];
  classes: ActivityClass[];
}> {
  return request("/api/classes");
}

export function analyzeSample(
  sampleId: string,
  opts: { model_id?: string; tta_flip?: boolean; tta_crop?: boolean }
): Promise<AnalysisResult> {
  return request(`/api/analyze/sample/${encodeURIComponent(sampleId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(opts),
  });
}

export function analyzeUpload(
  file: File,
  opts: {
    model_id?: string;
    tta_flip?: boolean;
    tta_crop?: boolean;
    source_kind?: "upload" | "webcam";
  }
): Promise<AnalysisResult> {
  const form = new FormData();
  form.append("file", file);
  if (opts.model_id) form.append("model_id", opts.model_id);
  form.append("tta_flip", String(Boolean(opts.tta_flip)));
  form.append("tta_crop", String(Boolean(opts.tta_crop)));
  form.append("source_kind", opts.source_kind ?? "upload");
  return request("/api/analyze/upload", {
    method: "POST",
    body: form,
  });
}
