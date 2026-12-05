from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.inference import (
    CATEGORY_GROUPS,
    ModelRegistry,
    _normalize_depth_array,
    _video_bytes_to_depth_tensor,
    category_for_label,
    format_class_name,
    load_samples_manifest,
    resolve_sample_path,
    run_clip_analysis,
)
from har.constants import CLASS_NAMES

app = FastAPI(
    title="CUHK-X Privacy HAR API",
    description="Privacy-preserving Human Activity Recognition API for depth clips and anonymized video.",
    version="1.0.0",
)

cors_env = os.environ.get("CORS_ORIGINS", "*").strip()
allow_origins = ["*"] if cors_env == "*" else [o.strip() for o in cors_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

registry = ModelRegistry()
samples_manifest = load_samples_manifest()


class SampleAnalyzeRequest(BaseModel):
    model_id: str | None = None
    tta_flip: bool = False
    tta_crop: bool = False


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(registry.device),
        "default_model": registry.default_model_id(),
        "models_count": len(registry.list_models()),
        "samples_count": len(samples_manifest),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {
        "default_model": registry.default_model_id(),
        "models": registry.list_models(),
    }


@app.get("/api/classes")
def list_classes() -> dict[str, Any]:
    classes = [
        {
            "id": i,
            "raw": name,
            "name": format_class_name(name),
            "category": category_for_label(i),
        }
        for i, name in enumerate(CLASS_NAMES)
    ]
    return {
        "total": len(classes),
        "categories": [g[0] for g in CATEGORY_GROUPS],
        "classes": classes,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    return {"samples": samples_manifest}


@app.post("/api/analyze/sample/{sample_id}")
def analyze_sample(sample_id: str, body: SampleAnalyzeRequest | None = None) -> dict[str, Any]:
    req = body or SampleAnalyzeRequest()
    sample_path = resolve_sample_path(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    meta = next((s for s in samples_manifest if s["id"] == sample_id), None)
    gt_id = meta["label_id"] if meta else None

    _, cfg, _ = registry.get_model(req.model_id)
    image_size = int(cfg.get("image_size", 64))
    arr = np.load(sample_path)
    depth = _normalize_depth_array(arr, image_size=image_size)
    duration_sec = round(depth.shape[1] / 4.0, 1)

    return run_clip_analysis(
        registry=registry,
        depth=depth,
        duration_sec=duration_sec,
        source_name=f"Sample: {meta['label_name'] if meta else sample_id}",
        model_id=req.model_id,
        tta_flip=req.tta_flip,
        tta_crop=req.tta_crop,
        ground_truth_id=gt_id,
    )


@app.post("/api/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    model_id: str | None = Form(None),
    tta_flip: bool = Form(False),
    tta_crop: bool = Form(False),
    source_kind: str = Form("upload"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    filename = file.filename or "clip.mp4"
    suffix = Path(filename).suffix.lower()
    _, cfg, _ = registry.get_model(model_id)
    image_size = int(cfg.get("image_size", 64))

    try:
        if suffix == ".npy":
            arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
            depth = _normalize_depth_array(arr, image_size=image_size)
            duration_sec = round(depth.shape[1] / 4.0, 1)
        elif suffix == ".npz":
            npz = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
            key = "depth" if "depth" in npz.files else npz.files[0]
            depth = _normalize_depth_array(npz[key], image_size=image_size)
            duration_sec = round(depth.shape[1] / 4.0, 1)
        elif suffix in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
            depth, duration_sec = _video_bytes_to_depth_tensor(
                raw_bytes, suffix=suffix, image_size=image_size
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Upload .mp4, .webm, .mov, .npy, or .npz.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    label_prefix = "5s Webcam Test" if source_kind == "webcam" else f"Upload: {filename}"
    return run_clip_analysis(
        registry=registry,
        depth=depth,
        duration_sec=duration_sec,
        source_name=label_prefix,
        model_id=model_id,
        tta_flip=tta_flip,
        tta_crop=tta_crop,
        ground_truth_id=None,
    )
