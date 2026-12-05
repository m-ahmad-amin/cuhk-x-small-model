export interface HealthResponse {
  status: string;
  device: string;
  default_model: string | null;
  models_count: number;
  samples_count: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  size_mb: number;
  loaded: boolean;
  modalities: string[];
  num_frames: number;
  image_size: number;
  param_millions?: number;
  memory_mb?: number;
}

export interface SampleItem {
  id: string;
  filename: string;
  label_id: number;
  label_raw: string;
  label_name: string;
  category: string;
  user_id: number;
  path_key: string;
}

export interface ActivityClass {
  id: number;
  raw: string;
  name: string;
  category: string;
}

export interface PredictionItem {
  label_id: number;
  label_raw: string;
  label_name: string;
  category: string;
  confidence: number;
}

export interface TimelineWindow {
  window_index: number;
  start_sec: number;
  end_sec: number;
  label_id: number;
  label_name: string;
  category: string;
  confidence: number;
  top5: PredictionItem[];
}

export interface CareAlert {
  severity: "warning" | "info" | "success";
  title: string;
  detail: string;
  tag: string;
  label_id: number;
}

export interface AnalysisResult {
  source: string;
  model_id: string;
  device: string;
  duration_sec: number;
  num_frames: number;
  latency_ms: number;
  tta: { flip: boolean; crop: boolean };
  primary: PredictionItem;
  top5: PredictionItem[];
  timeline: TimelineWindow[];
  alerts: CareAlert[];
  previews: string[];
  ground_truth: {
    label_id: number;
    label_name: string;
    matched: boolean;
  } | null;
}

export interface LogEntry {
  id: string;
  timestamp: string;
  result: AnalysisResult;
}
