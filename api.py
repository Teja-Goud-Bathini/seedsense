import os
import uuid
import shutil
import tempfile
import base64
from pathlib import Path

import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from inference import load_model, run_inference

MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")

if not Path(MODEL_PATH).exists():
    raise RuntimeError(f"Model not found: {MODEL_PATH}")

print(f"[api] Loading model from {MODEL_PATH}…")
model = load_model(MODEL_PATH)
print("[api] Model ready ✓")

app = FastAPI(title="SeedSense API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(400, "Only JPG and PNG images are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    result = None
    try:
        result = run_inference(model, tmp_path)

        # Read annotated image from disk and encode as base64
        annotated_b64 = ""
        ap = result.get("annotated_path")
        if ap and os.path.exists(ap):
            with open(ap, "rb") as f:
                annotated_b64 = base64.b64encode(f.read()).decode("utf-8")

        return JSONResponse(content={
            "total":         result["total"],
            "counts":        result["counts"],
            "grams":         result["grams"],
            "quality_score": result["quality_score"],
            "defect_count":  result["defect_count"],
            "detections":    result["detections"],
            "inference_ms":  result["inference_ms"],
            "timestamp":     result["timestamp"],
            "annotated_b64": annotated_b64,
        })

    except Exception as e:
        raise HTTPException(500, f"Inference error: {e}")
    finally:
        # Clean up temp input file
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        # Clean up annotated output file
        if result:
            ap = result.get("annotated_path")
            if ap and os.path.exists(ap):
                try:
                    os.unlink(ap)
                except Exception:
                    pass