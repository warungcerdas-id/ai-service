"""FastAPI APIRouter for Warung SKU Detection & Counting with guaranteed Open CORS (*)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from service.inference import SKU_CLASSES, SKU_DISPLAY_NAMES, WarungONNXDetector


DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/warung_yolo11s_best.onnx"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "15")) * 1024 * 1024

CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Expose-Headers": "X-Total-Items, X-SKU-Counts, X-Inference-Ms",
}

detector: WarungONNXDetector | None = None
startup_error: str | None = None

api_router = APIRouter()


def load_detector() -> WarungONNXDetector:
    global detector, startup_error
    if detector is None:
        if not DEFAULT_MODEL_PATH.exists():
            startup_error = f"Model file not found at '{DEFAULT_MODEL_PATH}'."
            raise FileNotFoundError(startup_error)
        detector = WarungONNXDetector(model_path=DEFAULT_MODEL_PATH)
        startup_error = None
        print(
            f"[startup] Loaded ONNX model: {DEFAULT_MODEL_PATH} "
            f"(providers={detector.active_providers})"
        )
    return detector


def _require_detector() -> WarungONNXDetector:
    try:
        return load_detector()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def _read_upload_bytes(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return data


@api_router.options("/health")
@api_router.options("/predict")
@api_router.options("/predict/image")
def cors_preflight() -> Response:
    return Response(status_code=204, headers=CORS_HEADERS)


@api_router.get("/health")
def health() -> JSONResponse:
    loaded = detector is not None
    return JSONResponse(
        content={
            "status": "ok" if loaded else "waiting_for_model",
            "model_loaded": loaded,
            "model_path": str(DEFAULT_MODEL_PATH),
            "providers": detector.active_providers if loaded else [],
            "num_classes": len(SKU_CLASSES),
            "classes": [
                {"id": i, "sku": s, "display_name": SKU_DISPLAY_NAMES.get(s, s)}
                for i, s in enumerate(SKU_CLASSES)
            ],
            "error": None if loaded else startup_error,
        },
        headers=CORS_HEADERS,
    )


@api_router.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Product or bundle photo (JPG, PNG, WebP, HEIC)"),
    conf: float = Query(0.60, ge=0.05, le=0.95, description="Confidence threshold"),
    iou: float = Query(0.45, ge=0.10, le=0.90, description="NMS IoU threshold"),
    max_output_dim: int = Query(1280, ge=320, le=2048, description="Max annotated image side (px)"),
) -> JSONResponse:
    """Detect & count SKUs, returning annotated image (base64) + tabular SKU/amount list."""
    det = _require_detector()
    raw_bytes = await _read_upload_bytes(file)
    try:
        payload, _ = det.predict(
            raw_bytes,
            conf_threshold=conf,
            iou_threshold=iou,
            max_output_dim=max_output_dim,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=payload, headers=CORS_HEADERS)


@api_router.post("/predict/image")
async def predict_image(
    file: UploadFile = File(..., description="Product or bundle photo (JPG, PNG, WebP, HEIC)"),
    conf: float = Query(0.60, ge=0.05, le=0.95),
    iou: float = Query(0.45, ge=0.10, le=0.90),
    max_output_dim: int = Query(1280, ge=320, le=2048),
) -> Response:
    """Return raw annotated JPEG bytes with SKU counts in response headers."""
    det = _require_detector()
    raw_bytes = await _read_upload_bytes(file)
    try:
        payload, jpeg_bytes = det.predict(
            raw_bytes,
            conf_threshold=conf,
            iou_threshold=iou,
            max_output_dim=max_output_dim,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sku_map = {row["sku"]: row["amount"] for row in payload["items"]}
    headers = {
        **CORS_HEADERS,
        "X-Total-Items": str(payload["total_items"]),
        "X-SKU-Counts": json.dumps(sku_map),
        "X-Inference-Ms": str(payload["meta"]["inference_ms"]),
    }
    return Response(content=jpeg_bytes, media_type="image/jpeg", headers=headers)
