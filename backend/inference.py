from __future__ import annotations

import base64
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from har.constants import CLASS_NAMES, NUM_CLASSES
from har.model import MultiModalHAR, _average_window_logits, model_from_train_cfg, model_size_mb

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / "checkpoints"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
CACHE_DEPTH_DIR = ROOT / "cache" / "depth"

DEFAULT_CHECKPOINT = "model_crop_depth.pt"

ALERT_RULES: dict[int, dict[str, str]] = {
    33: {
        "severity": "warning",
        "title": "Lying down detected",
        "detail": "Subject is lying down. Check for rest or possible fall.",
        "tag": "Check Required",
    },
    37: {
        "severity": "info",
        "title": "Medication taken",
        "detail": "Take-medicine motion detected and logged to routine.",
        "tag": "Medication",
    },
    6: {
        "severity": "success",
        "title": "Hydration logged",
        "detail": "Drinking water activity detected.",
        "tag": "Hydration",
    },
    7: {
        "severity": "success",
        "title": "Meal activity logged",
        "detail": "Eating food activity detected.",
        "tag": "Nutrition",
    },
    32: {
        "severity": "info",
        "title": "Transitioned to standing",
        "detail": "Stand-up posture transition detected.",
        "tag": "Mobility",
    },
}

CATEGORY_GROUPS: list[tuple[str, list[int]]] = [
    ("Daily Care & Health", [0, 1, 2, 3, 4, 5, 37, 38, 39]),
    ("Eating & Hydration", [6, 7, 8, 9, 10, 11]),
    ("Mobility & Exercise", [28, 29, 30, 31, 32, 33, 34, 35, 36]),
    ("Household & Desk", [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]),
]


def format_class_name(raw: str) -> str:
    """Convert '12_Sweep_the_floor' -> 'Sweep the floor'."""
    parts = raw.split("_", 1)
    text = parts[1] if len(parts) == 2 and parts[0].isdigit() else raw
    return text.replace("_", " ")


def category_for_label(label_id: int) -> str:
    for group_name, ids in CATEGORY_GROUPS:
        if label_id in ids:
            return group_name
    return "Other"


class ModelRegistry:
    """Loads and caches MultiModalHAR checkpoints from checkpoints/."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, tuple[MultiModalHAR, dict[str, Any]]] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._scan_checkpoints()

    def _scan_checkpoints(self) -> None:
        if not CHECKPOINTS_DIR.is_dir():
            return
        for path in sorted(CHECKPOINTS_DIR.glob("*.pt")):
            size_mb = round(path.stat().st_size / (1024 * 1024), 2)
            self._metadata[path.name] = {
                "id": path.name,
                "name": path.stem.replace("_", " "),
                "size_mb": size_mb,
                "loaded": False,
                "modalities": ["depth"],
                "num_frames": 8,
                "image_size": 64,
            }
        # Preload default model so first request is instant
        if DEFAULT_CHECKPOINT in self._metadata:
            self.get_model(DEFAULT_CHECKPOINT)

    def default_model_id(self) -> str | None:
        if DEFAULT_CHECKPOINT in self._metadata:
            return DEFAULT_CHECKPOINT
        return next(iter(self._metadata), None)

    def list_models(self) -> list[dict[str, Any]]:
        return list(self._metadata.values())

    def get_model(self, model_id: str | None = None) -> tuple[MultiModalHAR, dict[str, Any], str]:
        target = model_id or self.default_model_id()
        if target is None or target not in self._metadata:
            raise FileNotFoundError(f"Checkpoint not found: {model_id}")
        if target not in self._models:
            ckpt_path = CHECKPOINTS_DIR / target
            blob = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            cfg = dict(blob.get("train_cfg") or {}) if isinstance(blob, dict) else {}
            cfg.setdefault("modalities", ["depth"])
            cfg.setdefault("crop_person", False)
            cfg.setdefault("num_frames", 8)
            cfg.setdefault("image_size", 64)
            cfg.setdefault("width", 1.0)
            model = model_from_train_cfg(cfg, num_classes=NUM_CLASSES).to(self.device)
            state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
            model.load_state_dict(state, strict=False)
            model.eval()
            self._models[target] = (model, cfg)
            self._metadata[target].update(
                {
                    "loaded": True,
                    "modalities": cfg.get("modalities", ["depth"]),
                    "num_frames": int(cfg.get("num_frames", 8)),
                    "image_size": int(cfg.get("image_size", 64)),
                    "param_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                    "memory_mb": round(model_size_mb(model), 2),
                }
            )
        model, cfg = self._models[target]
        return model, cfg, target


def load_samples_manifest() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.is_file():
        return []
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in items:
        label_id = int(item["label"])
        raw_name = CLASS_NAMES[label_id] if 0 <= label_id < len(CLASS_NAMES) else f"Class_{label_id}"
        out.append(
            {
                "id": Path(item["filename"]).stem,
                "filename": item["filename"],
                "label_id": label_id,
                "label_raw": raw_name,
                "label_name": format_class_name(raw_name),
                "category": category_for_label(label_id),
                "user_id": int(item["user_id"]),
                "path_key": item["path_key"],
            }
        )
    return out


def resolve_sample_path(sample_id: str) -> Path | None:
    fname = sample_id if sample_id.endswith(".npy") else f"{sample_id}.npy"
    cand = SAMPLES_DIR / fname
    if cand.is_file():
        return cand
    cand2 = CACHE_DEPTH_DIR / fname
    if cand2.is_file():
        return cand2
    return None


def _normalize_depth_array(arr: np.ndarray, image_size: int) -> torch.Tensor:
    """Normalize numpy array to float32 tensor (3, T, H, W) in [0, 1]."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3:
        # (T, H, W) -> (3, T, H, W)
        x = np.repeat(x[None, ...], 3, axis=0)
    elif x.ndim == 4:
        if x.shape[0] in (1, 3):
            if x.shape[0] == 1:
                x = np.repeat(x, 3, axis=0)
        elif x.shape[-1] in (1, 3):
            x = np.transpose(x, (3, 0, 1, 2))
            if x.shape[0] == 1:
                x = np.repeat(x, 3, axis=0)
        else:
            raise ValueError(f"Unsupported 4D shape {x.shape}; expected (3, T, H, W) or (T, H, W, 3).")
    else:
        raise ValueError(f"Unsupported array dimensions {x.ndim}; expected 3D or 4D array.")

    if x.max() > 1.5:
        x = x / 255.0
    x = np.clip(x, 0.0, 1.0)

    t = torch.from_numpy(x)  # (3, T, H, W)
    if t.shape[-2] != image_size or t.shape[-1] != image_size:
        # Resize spatial dims
        t_perm = t.permute(1, 0, 2, 3)  # (T, 3, H, W)
        t_resized = F.interpolate(t_perm, size=(image_size, image_size), mode="bilinear", align_corners=False)
        t = t_resized.permute(1, 0, 2, 3)
    return t


def _video_bytes_to_depth_tensor(
    video_bytes: bytes,
    suffix: str,
    image_size: int,
    target_fps: float = 4.0,
    max_frames: int = 48,
) -> tuple[torch.Tensor, float]:
    """
    Convert uploaded video (.mp4/.webm/.mov) into an anonymized depth-like silhouette tensor
    (3, T, H, W) in [0, 1]. No raw RGB frames are retained.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise ValueError("Could not decode video file. Try .mp4, .webm, or .npy.")
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 0 or np.isnan(src_fps):
            src_fps = 24.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(src_fps / target_fps)))

        raw_grays: list[np.ndarray] = []
        idx = 0
        while len(raw_grays) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Center-square crop for clean aspect ratio
                h, w = gray.shape
                side = min(h, w)
                top = (h - side) // 2
                left = (w - side) // 2
                crop = gray[top : top + side, left : left + side]
                resized = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
                # Privacy-preserving smoothing + edge/depth-proxy normalization
                blurred = cv2.GaussianBlur(resized, (5, 5), 0)
                raw_grays.append(blurred.astype(np.float32) / 255.0)
            idx += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    if len(raw_grays) < 2:
        raise ValueError("Video clip is too short or unreadable (need at least 2 frames).")

    # Pad to at least 8 frames if short
    while len(raw_grays) < 8:
        raw_grays.append(raw_grays[-1].copy())

    stack = np.stack(raw_grays, axis=0)  # (T, H, W)
    # Build 3-channel anonymized representation:
    # Ch 0: background-subtracted motion/silhouette proxy
    # Ch 1: normalized smoothed luminance
    # Ch 2: temporal frame difference
    median_bg = np.median(stack, axis=0, keepdims=True)
    fg = np.clip(np.abs(stack - median_bg) * 2.5, 0.0, 1.0)
    diff = np.zeros_like(stack)
    diff[1:] = np.clip(np.abs(stack[1:] - stack[:-1]) * 3.0, 0.0, 1.0)
    rgb_proxy = np.stack([fg, stack, diff], axis=0)  # (3, T, H, W)

    duration_sec = round(max(len(raw_grays) / target_fps, frame_count / src_fps if frame_count > 0 else 0.0), 2)
    return torch.from_numpy(rgb_proxy.astype(np.float32)), duration_sec


def _tensor_to_preview_b64(depth: torch.Tensor, max_previews: int = 8) -> list[str]:
    """Render anonymized grayscale depth preview frames as base64 PNG data URLs."""
    # depth: (3, T, H, W) in [0, 1]
    t_len = int(depth.shape[1])
    indices = np.linspace(0, t_len - 1, num=min(t_len, max_previews), dtype=int)
    previews: list[str] = []
    for i in indices:
        frame = depth[:, int(i), :, :].mean(dim=0).clamp(0.0, 1.0).numpy()
        u8 = (frame * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="L").resize((96, 96), Image.Resampling.NEAREST)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        previews.append(f"data:image/png;base64,{b64}")
    return previews


def _top_k(probs: torch.Tensor, k: int = 5) -> list[dict[str, Any]]:
    vals, idxs = torch.topk(probs, k=min(k, probs.numel()))
    out = []
    for v, idx in zip(vals.tolist(), idxs.tolist()):
        raw = CLASS_NAMES[idx]
        out.append(
            {
                "label_id": idx,
                "label_raw": raw,
                "label_name": format_class_name(raw),
                "category": category_for_label(idx),
                "confidence": round(float(v), 4),
            }
        )
    return out


def _build_alerts(timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    seen: set[int] = set()
    for seg in timeline:
        lbl = int(seg["label_id"])
        if lbl in ALERT_RULES and lbl not in seen:
            seen.add(lbl)
            rule = ALERT_RULES[lbl]
            alerts.append(
                {
                    "severity": rule["severity"],
                    "title": rule["title"],
                    "detail": f"{rule['detail']} (window {seg['start_sec']}s–{seg['end_sec']}s)",
                    "tag": rule["tag"],
                    "label_id": lbl,
                }
            )
    return alerts


def run_clip_analysis(
    registry: ModelRegistry,
    depth: torch.Tensor,
    duration_sec: float,
    source_name: str,
    model_id: str | None = None,
    tta_flip: bool = False,
    tta_crop: bool = False,
    ground_truth_id: int | None = None,
) -> dict[str, Any]:
    """Run sliding-window inference over (3, T, H, W) tensor and return full analysis."""
    t0 = time.perf_counter()
    model, cfg, used_model_id = registry.get_model(model_id)
    win_frames = int(cfg.get("num_frames", 8))
    modalities = cfg.get("modalities") or ["depth"]

    t_len = int(depth.shape[1])
    if t_len <= win_frames:
        starts = [0]
    else:
        starts = list(range(0, t_len - win_frames + 1, win_frames))
        if starts[-1] != t_len - win_frames:
            starts.append(t_len - win_frames)

    timeline: list[dict[str, Any]] = []
    all_logits: list[torch.Tensor] = []

    for start in starts:
        end = min(start + win_frames, t_len)
        seg = depth[:, start:end, :, :]
        if seg.shape[1] < win_frames:
            pad_n = win_frames - seg.shape[1]
            seg = torch.cat([seg, seg[:, -1:, :, :].repeat(1, pad_n, 1, 1)], dim=1)

        batch: dict[str, Any] = {
            "depth": seg,
            "mask": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32),
        }
        if "skeleton" in modalities:
            batch["skeleton"] = torch.zeros((32, 17, 3), dtype=torch.float32)
        if "imu" in modalities:
            batch["imu"] = torch.zeros((128, 45), dtype=torch.float32)

        logits = _average_window_logits(
            model,
            batch,
            registry.device,
            tta_flip=tta_flip,
            win_frames=win_frames,
            tta_crop=tta_crop,
        ).squeeze(0)
        all_logits.append(logits)
        probs = F.softmax(logits, dim=0)
        top5 = _top_k(probs, k=5)
        start_sec = round((start / max(t_len, 1)) * duration_sec, 1)
        end_sec = round((end / max(t_len, 1)) * duration_sec, 1)
        if end_sec <= start_sec:
            end_sec = round(duration_sec, 1)

        timeline.append(
            {
                "window_index": len(timeline),
                "start_sec": start_sec,
                "end_sec": end_sec,
                "label_id": top5[0]["label_id"],
                "label_name": top5[0]["label_name"],
                "category": top5[0]["category"],
                "confidence": top5[0]["confidence"],
                "top5": top5,
            }
        )

    mean_logits = torch.stack(all_logits, dim=0).mean(dim=0)
    overall_probs = F.softmax(mean_logits, dim=0)
    overall_top5 = _top_k(overall_probs, k=5)
    primary = overall_top5[0]

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    alerts = _build_alerts(timeline)
    previews = _tensor_to_preview_b64(depth, max_previews=8)

    gt_info = None
    if ground_truth_id is not None and 0 <= ground_truth_id < len(CLASS_NAMES):
        raw_gt = CLASS_NAMES[ground_truth_id]
        gt_info = {
            "label_id": ground_truth_id,
            "label_name": format_class_name(raw_gt),
            "matched": primary["label_id"] == ground_truth_id,
        }

    return {
        "source": source_name,
        "model_id": used_model_id,
        "device": str(registry.device),
        "duration_sec": duration_sec,
        "num_frames": t_len,
        "latency_ms": latency_ms,
        "tta": {"flip": tta_flip, "crop": tta_crop},
        "primary": primary,
        "top5": overall_top5,
        "timeline": timeline,
        "alerts": alerts,
        "previews": previews,
        "ground_truth": gt_info,
    }
