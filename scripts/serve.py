#!/usr/bin/env python
"""
FastAPI inference server for BiometricFusionModel (TorchScript).

Endpoints:
    GET  /health           — liveness probe
    POST /predict          — single-sample inference
    POST /predict_batch    — batch inference (up to max_batch_size samples)

Model path is resolved in order:
    1. BIOMETRIC_MODEL_PATH environment variable
    2. outputs/exports/model.torchscript.pt (default)

The model is loaded once at startup inside a lifespan context so the app
responds with 503 Service Unavailable if loading fails, rather than raising a
hard import-time error.

Usage:
    uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
    BIOMETRIC_MODEL_PATH=/path/to/model.pt uvicorn scripts.serve:app ...

Security notes:
    - Image size is capped at MAX_IMAGE_BYTES to prevent resource exhaustion.
    - All inputs are decoded and validated before inference.
"""

from __future__ import annotations

import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
from src.feature_eng.fusion import BiometricDataset

log = logging.getLogger("biometrics.serve")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB per image
MAX_BATCH_SIZE = 32                   # cap to prevent OOM on large batches
MODEL_LOAD_RETRIES = 3


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class PredictResponse(BaseModel):
    class_id: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    inference_ms: float


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    total_ms: float


# ---------------------------------------------------------------------------
# Global model holder (populated at startup)
# ---------------------------------------------------------------------------

_model: Optional[Any] = None
_iris_transform = BiometricDataset(None).transform_iris
_fp_transform = BiometricDataset(None).transform_fp


def _resolve_model_path() -> Path:
    env_path = os.getenv("BIOMETRIC_MODEL_PATH", "")
    if env_path:
        return Path(env_path)
    return Path("outputs/exports/model.torchscript.pt")


def _load_model_with_retry(model_path: Path, retries: int = MODEL_LOAD_RETRIES) -> Any:
    """Load TorchScript model with retry on transient I/O errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            model = torch.jit.load(str(model_path), map_location="cpu")
            model.eval()
            log.info("Model loaded from %s (attempt %d)", model_path, attempt)
            return model
        except (FileNotFoundError, OSError) as exc:
            raise  # Not retriable — surface immediately
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries:
                log.warning("Model load attempt %d/%d failed: %s. Retrying…", attempt, retries, exc)
                time.sleep(1)
    raise RuntimeError(f"Failed to load model after {retries} attempts") from last_exc


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _model
    model_path = _resolve_model_path()
    if not model_path.exists():
        log.error(
            "Model file not found at %s. "
            "Run training first or set BIOMETRIC_MODEL_PATH.", model_path,
        )
    else:
        try:
            _model = _load_model_with_retry(model_path)
        except Exception as exc:
            log.error("Model loading failed at startup: %s", exc)
            _model = None
    yield
    # Shutdown: nothing to clean up for TorchScript


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Biometric Fusion Inference API",
    version="2.0",
    description=(
        "Multimodal biometric recognition: iris (left + right) + fingerprint → subject ID."
    ),
    lifespan=_lifespan,
)


def _require_model():
    if _model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Check server logs.",
        )


def _decode_and_transform(image_bytes: bytes, is_iris: bool) -> torch.Tensor:
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MB limit.",
        )
    try:
        mode = "L" if is_iris else "RGB"
        img = Image.open(io.BytesIO(image_bytes)).convert(mode)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid image data: {exc}",
        ) from exc
    transform = _iris_transform if is_iris else _fp_transform
    return transform(img).unsqueeze(0)


def _infer(il_t: torch.Tensor, ir_t: torch.Tensor, fp_t: torch.Tensor) -> PredictResponse:
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = _model(il_t, ir_t, fp_t)
        probs = torch.softmax(outputs, dim=1)
        pred_id = int(probs.argmax().item())
        confidence = float(probs[0, pred_id].item())
    return PredictResponse(
        class_id=pred_id,
        confidence=confidence,
        inference_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "healthy" if _model is not None else "degraded",
        "model_loaded": _model is not None,
        "model_path": str(_resolve_model_path()),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(
    iris_left: UploadFile = File(..., description="Iris left image (grayscale)"),
    iris_right: UploadFile = File(..., description="Iris right image (grayscale)"),
    fingerprint: UploadFile = File(..., description="Fingerprint image (RGB)"),
) -> PredictResponse:
    """Single-sample biometric inference."""
    _require_model()
    il_t = _decode_and_transform(await iris_left.read(), is_iris=True)
    ir_t = _decode_and_transform(await iris_right.read(), is_iris=True)
    fp_t = _decode_and_transform(await fingerprint.read(), is_iris=False)
    return _infer(il_t, ir_t, fp_t)


@app.post("/predict_batch", response_model=BatchPredictResponse)
async def predict_batch(
    iris_left: List[UploadFile] = File(...),
    iris_right: List[UploadFile] = File(...),
    fingerprint: List[UploadFile] = File(...),
) -> BatchPredictResponse:
    """
    Batch inference for multiple samples in one request.

    All three lists must have the same length (≤ MAX_BATCH_SIZE).
    Samples are processed sequentially; the response preserves input order.
    """
    _require_model()

    n = len(iris_left)
    if not (n == len(iris_right) == len(fingerprint)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="iris_left, iris_right, and fingerprint lists must have the same length.",
        )
    if n > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Batch size {n} exceeds maximum of {MAX_BATCH_SIZE}.",
        )

    t0 = time.perf_counter()
    predictions: List[PredictResponse] = []
    for il_file, ir_file, fp_file in zip(iris_left, iris_right, fingerprint):
        il_t = _decode_and_transform(await il_file.read(), is_iris=True)
        ir_t = _decode_and_transform(await ir_file.read(), is_iris=True)
        fp_t = _decode_and_transform(await fp_file.read(), is_iris=False)
        predictions.append(_infer(il_t, ir_t, fp_t))

    return BatchPredictResponse(
        predictions=predictions,
        total_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
