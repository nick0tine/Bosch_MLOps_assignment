#!/usr/bin/env python
"""FastAPI serving for BiometricFusionModel (TorchScript).
Supports local/Azure inference.
Usage: uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path
from typing import List, Dict
import io

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from pydantic import BaseModel
from omegaconf import OmegaConf

from src.feature_eng.fusion import BiometricDataset
from src.models.biometric_model import BiometricFusionModel  # For dummy input
from omegaconf import OmegaConf

app = FastAPI(title="Biometric Fusion API", version="1.0")

# Load model (train first or mount volume)
model_path = Path("outputs/exports/model.torchscript.pt")
if not model_path.exists():
    raise HTTPException(404, "Model not found. Run training first.")

model = torch.jit.load(str(model_path))
model.eval()

# Match dataset transforms
iris_transform = BiometricDataset(None).transform_iris  # Grayscale, resize, norm
fp_transform = BiometricDataset(None).transform_fp      # RGB, resize, norm

class PredictRequest(BaseModel):
    iris_left: bytes
    iris_right: bytes
    fingerprint: bytes

class PredictResponse(BaseModel):
    class_id: int
    confidence: float

@app.get("/health")
async def health():
    return {"status": "healthy", "model": str(model_path)}

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    # Decode images
    il_img = Image.open(io.BytesIO(request.iris_left)).convert("L")
    ir_img = Image.open(io.BytesIO(request.iris_right)).convert("L")
    fp_img = Image.open(io.BytesIO(request.fingerprint)).convert("RGB")
    
    # Transform
    il_tensor = iris_transform(il_img).unsqueeze(0)
    ir_tensor = iris_transform(ir_img).unsqueeze(0)
    fp_tensor = fp_transform(fp_img).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(il_tensor, ir_tensor, fp_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_id = probs.argmax().item()
        confidence = probs[0, pred_id].item()
    
    return PredictResponse(class_id=pred_id, confidence=confidence)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
