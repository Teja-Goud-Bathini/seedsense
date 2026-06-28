
"""
============================================================
  Corn Seed Quality Detection — Inference Script
  Model  : best.pt  (your trained YOLOv11 weights)
  Input  : Single image / folder / webcam / base64
  Output : Seed counts + quality score + annotated image
============================================================

SETUP:
    pip install ultralytics opencv-python pillow fastapi uvicorn python-multipart

USAGE:
    # 1. Single image
    python inference.py --image seeds.jpg

    # 2. Folder of images
    python inference.py --folder ./test_images/

    # 3. Start REST API server
    python inference.py --api
"""

import os
import tempfile
import traceback
import cv2
import json
import time
import uuid
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — Edit these
# ──────────────────────────────────────────────────────────────────────────────

MODEL_PATH   = "best.pt"          # path to your trained weights
CONF_THRESH  = 0.25               # confidence threshold (0.0 – 1.0)
IOU_THRESH   = 0.3                # NMS IoU threshold
IMG_SIZE     = 640                # must match what you trained with
SAVE_OUTPUT  = True               # save annotated image to output folder
OUTPUT_DIR   = "inference_results"
USE_CLAHE    = True               # normalize brightness (helps low-light images)

CLASS_NAMES = {
    0: "healthy",
    1: "defective",
    2: "broken",
    3: "small_black",
    4: "others",
}

# Color for each class — BGR format for OpenCV
CLASS_COLORS = {
    "healthy":       (56,  200, 34),    # green
    "defective":     (0,   0,   0),     # pure black — clearly visible
    "broken":        (27,  159, 239),   # blue/amber
    "small_black":   (48,  90,  216),   # red-blue
    "others":        (128, 128, 128),   # grey
}

# ── Seed weights in grams per seed ───────────────────────────────────────────
# Adjust these values to match your actual measurements
SEED_WEIGHT_G = {
    "healthy":     0.30,
    "defective":   0.28,
    "broken":      0.18,
    "small_black": 0.20,
    "others":      0.25,
}


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load Model (call once at startup)
# ──────────────────────────────────────────────────────────────────────────────

def load_model(model_path: str = MODEL_PATH) -> YOLO:
    """Load the trained YOLO model. Call once — reuse for all predictions."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at '{model_path}'\n"
            "Make sure best.pt is in the same folder as this script."
        )
    print(f"  Loading model: {model_path}")
    model = YOLO(model_path)
    print(f"  Model loaded ✓  |  Classes: {list(model.names.values())}")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 2. Image Preprocessing (CLAHE — fixes low-light / uneven lighting)
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_image(img: np.ndarray, use_clahe: bool = USE_CLAHE) -> np.ndarray:
    """
    Normalize image brightness using CLAHE.
    Helps when seeds are captured under dim or uneven lighting.
    """
    if not use_clahe:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: compute grams dict from counts dict
# ──────────────────────────────────────────────────────────────────────────────

def compute_grams(counts: dict) -> dict:
    """Return a dict of grams per class and total, rounded to 1 decimal."""
    grams = {k: round(counts[k] * SEED_WEIGHT_G[k], 1) for k in counts}
    grams["total"] = round(sum(grams.values()), 1)
    return grams



# ──────────────────────────────────────────────────────────────────────────────
# 3a. Cross-Class NMS — removes duplicate boxes across different classes
# ──────────────────────────────────────────────────────────────────────────────

def cross_class_nms(detections, iou_threshold=0.4):
    # Standard YOLO NMS only suppresses within the same class.
    # This removes overlapping boxes across ALL classes.
    # Defective/broken/small_black always beat healthy on overlap.
    if not detections:
        return detections

    PRIORITY = {"healthy": 0, "others": 1, "broken": 2, "small_black": 2, "defective": 3}

    def iou(a, b):
        ax1, ay1, ax2, ay2 = a["bbox"]["x1"], a["bbox"]["y1"], a["bbox"]["x2"], a["bbox"]["y2"]
        bx1, by1, bx2, by2 = b["bbox"]["x1"], b["bbox"]["y1"], b["bbox"]["x2"], b["bbox"]["y2"]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    sorted_dets = sorted(
        detections,
        key=lambda d: (PRIORITY.get(d["class"], 0), d["confidence"]),
        reverse=True
    )

    kept = []
    suppressed = set()

    for i, det in enumerate(sorted_dets):
        if i in suppressed:
            continue
        kept.append(det)
        for j, other in enumerate(sorted_dets):
            if j <= i or j in suppressed:
                continue
            if iou(det, other) > iou_threshold:
                suppressed.add(j)

    for idx, d in enumerate(kept):
        d["id"] = idx + 1

    return kept

# ──────────────────────────────────────────────────────────────────────────────
# 3. Core Inference Function
# ──────────────────────────────────────────────────────────────────────────────

def run_inference(
    model:      YOLO,
    image_path: str,
    conf:       float = CONF_THRESH,
    iou:        float = IOU_THRESH,
) -> dict:
    """
    Run inference on a single image.

    Returns a dict with:
        total         : total seeds detected
        counts        : per-class seed counts
        grams         : per-class + total weight in grams
        quality_score : % of good seeds
        detections    : list of individual detection details
        annotated_path: path to saved annotated image (if SAVE_OUTPUT=True)
        inference_ms  : inference time in milliseconds
    """

    # ── Load & preprocess image ──────────────────────────────────────────────
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img_processed = preprocess_image(img)

    # ── Run YOLO prediction ──────────────────────────────────────────────────
    start = time.time()
    results = model.predict(
        source  = img_processed,
        conf    = conf,
        iou     = iou,
        imgsz   = IMG_SIZE,
        verbose = False,
        device  = "cpu",          # change to 0 if using GPU
    )
    inference_ms = round((time.time() - start) * 1000, 1)

    # ── Parse detections ─────────────────────────────────────────────────────
    counts     = {name: 0 for name in CLASS_NAMES.values()}
    detections = []

    for result in results:
        boxes = result.boxes
        for i in range(len(boxes)):
            cls_id     = int(boxes.cls[i].item())
            confidence = round(float(boxes.conf[i].item()), 3)
            x1, y1, x2, y2 = [round(v, 1) for v in boxes.xyxy[i].tolist()]
            label = CLASS_NAMES.get(cls_id, "unknown")

            counts[label] += 1
            detections.append({
                "id":         len(detections) + 1,
                "class":      label,
                "confidence": confidence,
                "bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "center":     {"x": round((x1+x2)/2, 1), "y": round((y1+y2)/2, 1)},
            })

    # ── Cross-class NMS: remove duplicate boxes across classes ─────────────
    detections = cross_class_nms(detections, iou_threshold=0.4)

    # Recount after NMS (some detections may have been removed)
    counts = {name: 0 for name in CLASS_NAMES.values()}
    for det in detections:
        counts[det["class"]] += 1

    # ── Compute summary metrics ──────────────────────────────────────────────
    total         = sum(counts.values())
    good_count    = counts["healthy"]
    defect_count  = total - good_count
    quality_score = round(good_count / total * 100, 1) if total > 0 else 0.0
    grams         = compute_grams(counts)

    # ── Draw annotations on image ────────────────────────────────────────────
    annotated_path = None
    annotated_img  = draw_annotations(img.copy(), detections, counts, grams, quality_score, total)

    if SAVE_OUTPUT:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        stem   = Path(image_path).stem
        ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_fp = os.path.join(OUTPUT_DIR, f"{stem}_result_{ts}.jpg")
        cv2.imwrite(out_fp, annotated_img)
        annotated_path = out_fp

    return {
        "image_path":     image_path,
        "total":          total,
        "counts":         counts,
        "grams":          grams,
        "quality_score":  quality_score,
        "defect_count":   defect_count,
        "detections":     detections,
        "annotated_path": annotated_path,
        "inference_ms":   inference_ms,
        "timestamp":      datetime.now().isoformat(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 4. Draw Annotations on Image
# ──────────────────────────────────────────────────────────────────────────────

def draw_annotations(
    img:           np.ndarray,
    detections:    list,
    counts:        dict,
    grams:         dict,
    quality_score: float,
    total:         int,
) -> np.ndarray:
    """Draw bounding boxes and summary panel on the image."""

    h, w = img.shape[:2]
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, min(w, h) / 1200)

    # ── Draw each bounding box ───────────────────────────────────────────────
    for det in detections:
        label  = det["class"]
        x1, y1 = int(det["bbox"]["x1"]), int(det["bbox"]["y1"])
        x2, y2 = int(det["bbox"]["x2"]), int(det["bbox"]["y2"])
        color  = CLASS_COLORS.get(label, (128, 128, 128))

        thickness = 1.6# if label == "defective" else 3
        cv2.rectangle(img, (x1, y1), (x2, y2), color, int(thickness))

    # ── Summary panel (top-left) ─────────────────────────────────────────────
    panel_h = 190
    panel_w = 290
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    lines = [
        (f"Total Seeds : {total}  ({grams['total']}g)",                             (255, 255, 255)),
        (f"Healthy     : {counts['healthy']}  ({grams['healthy']}g)",               (80,  200, 80)),
        (f"Defective   : {counts['defective']}  ({grams['defective']}g)",           (160, 160, 160)),
        (f"Broken      : {counts['broken']}  ({grams['broken']}g)",                 (80,  180, 240)),
        (f"Small Black : {counts['small_black']}  ({grams['small_black']}g)",       (80,  100, 220)),
        (f"Others      : {counts['others']}  ({grams['others']}g)",                 (160, 160, 160)),
        (f"Quality     : {quality_score}%",
            (80, 200, 80) if quality_score >= 80 else (40, 120, 240)),
    ]

    for idx, (text, color) in enumerate(lines):
        cv2.putText(img, text, (18, 34 + idx * 24),
                    font, 0.52, color, 1, cv2.LINE_AA)

    return img


# ──────────────────────────────────────────────────────────────────────────────
# 5. Print Results to Console
# ──────────────────────────────────────────────────────────────────────────────

def print_results(result: dict):
    g = result["grams"]
    c = result["counts"]

    print("\n" + "=" * 60)
    print(f"  IMAGE          : {Path(result['image_path']).name}")
    print(f"  Inference time : {result['inference_ms']} ms")
    print("─" * 60)
    print(f"  Total seeds    : {result['total']}  ({g['total']} g)")
    print(f"  Healthy seeds  : {c['healthy']}  ({g['healthy']} g)")
    print(f"  Defective seeds: {c['defective']}  ({g['defective']} g)")
    print(f"  Broken         : {c['broken']}  ({g['broken']} g)")
    print(f"  Small Black    : {c['small_black']}  ({g['small_black']} g)")
    print(f"  Others         : {c['others']}  ({g['others']} g)")
    print("─" * 60)
    print(f"  Quality Score  : {result['quality_score']}%")
    print(f"  Defect count   : {result['defect_count']}")
    if result["annotated_path"]:
        print(f"  Saved to       : {result['annotated_path']}")
    print("=" * 60 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# 6. Batch Inference (folder of images)
# ──────────────────────────────────────────────────────────────────────────────

def run_batch(model: YOLO, folder: str) -> list:
    """Run inference on all images in a folder."""
    folder_path = Path(folder)
    image_files = (
        list(folder_path.glob("*.jpg")) +
        list(folder_path.glob("*.jpeg")) +
        list(folder_path.glob("*.png"))
    )

    if not image_files:
        print(f"  No images found in {folder}")
        return []

    print(f"\n  Found {len(image_files)} images in '{folder}'")
    all_results = []

    for i, img_path in enumerate(image_files, 1):
        print(f"  [{i}/{len(image_files)}] Processing: {img_path.name}")
        try:
            result = run_inference(model, str(img_path))
            print_results(result)
            all_results.append(result)
        except Exception as e:
            print(f"  Error on {img_path.name}: {e}")

    # ── Batch summary ────────────────────────────────────────────────────────
    if all_results:
        print("\n" + "=" * 60)
        print("  BATCH SUMMARY")
        print("=" * 60)

        total_seeds      = sum(r["total"]                  for r in all_results)
        total_healthy    = sum(r["counts"]["healthy"]      for r in all_results)
        total_defective  = sum(r["counts"]["defective"]    for r in all_results)
        total_broken     = sum(r["counts"]["broken"]       for r in all_results)
        total_small_black= sum(r["counts"]["small_black"]  for r in all_results)
        total_others     = sum(r["counts"]["others"]       for r in all_results)
        avg_quality      = round(total_healthy / total_seeds * 100, 1) if total_seeds else 0

        # Batch grams
        total_g           = round(sum(r["grams"]["total"]       for r in all_results), 1)
        healthy_g         = round(sum(r["grams"]["healthy"]     for r in all_results), 1)
        defective_g       = round(sum(r["grams"]["defective"]   for r in all_results), 1)
        broken_g          = round(sum(r["grams"]["broken"]      for r in all_results), 1)
        small_black_g     = round(sum(r["grams"]["small_black"] for r in all_results), 1)
        others_g          = round(sum(r["grams"]["others"]      for r in all_results), 1)

        print(f"  Images processed : {len(all_results)}")
        print(f"  Total seeds      : {total_seeds}  ({total_g} g)")
        print(f"  Healthy seeds    : {total_healthy}  ({healthy_g} g)")
        print(f"  Defective seeds  : {total_defective}  ({defective_g} g)")
        print(f"  Broken           : {total_broken}  ({broken_g} g)")
        print(f"  Small Black      : {total_small_black}  ({small_black_g} g)")
        print(f"  Others           : {total_others}  ({others_g} g)")
        print(f"  Avg quality      : {avg_quality}%")
        print("=" * 60)

        # Save batch report as JSON
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        report_path = os.path.join(OUTPUT_DIR, "batch_report.json")
        with open(report_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Full report saved: {report_path}")

    return all_results


# ──────────────────────────────────────────────────────────────────────────────
# 7. FastAPI REST Server (for mobile / web app integration)
# ──────────────────────────────────────────────────────────────────────────────

def start_api_server(model_path: str = MODEL_PATH, port: int = 8000):
    """
    Start a REST API server.

    Endpoints:
        POST /analyze          — upload image, get JSON results (with grams)
        POST /analyze/detailed — same + full per-seed detection list
        GET  /health           — check server is running
    """
    try:
        from fastapi import FastAPI, UploadFile, File, HTTPException
        from fastapi.responses import JSONResponse
        import uvicorn
        import shutil
    except ImportError:
        print("Install: pip install fastapi uvicorn python-multipart")
        return

    app   = FastAPI(title="Corn Seed Quality Detection API")
    model = load_model(model_path)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_path}

    @app.post("/analyze")
    async def analyze(file: UploadFile = File(...)):
        if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            raise HTTPException(400, "Only JPG and PNG images are supported.")

        tmp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}_{file.filename}")
        try:
            with open(tmp_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            result = run_inference(model, tmp_path)
            result.pop("image_path", None)
            result.pop("detections", None)   # cleaner API response
            return JSONResponse(content=result)

        except Exception as e:
            traceback.print_exc() 
            raise HTTPException(500, f"Inference failed: {str(e)}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @app.post("/analyze/detailed")
    async def analyze_detailed(file: UploadFile = File(...)):
        """Same as /analyze but includes full per-seed detection list."""
        tmp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}_{file.filename}")
        try:
            with open(tmp_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            result = run_inference(model, tmp_path)
            result.pop("image_path", None)
            return JSONResponse(content=result)
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(500, f"Inference failed: {str(e)}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    print(f"\n  API server starting at http://0.0.0.0:{port}")
    print(f"  Docs available at  http://localhost:{port}/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=port)


# ──────────────────────────────────────────────────────────────────────────────
# 8. Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corn Seed Quality Detection Inference")
    parser.add_argument("--model",   default=MODEL_PATH, help="Path to best.pt")
    parser.add_argument("--image",   default=None,       help="Single image path")
    parser.add_argument("--folder",  default=None,       help="Folder of images")
    parser.add_argument("--api",     action="store_true",help="Start REST API server")
    parser.add_argument("--port",    default=8000, type=int, help="API server port")
    parser.add_argument("--conf",    default=CONF_THRESH, type=float)
    parser.add_argument("--iou",     default=IOU_THRESH,  type=float)
    args = parser.parse_args()

    if args.api:
        start_api_server(args.model, args.port)

    elif args.image:
        model  = load_model(args.model)
        result = run_inference(model, args.image, conf=args.conf, iou=args.iou)
        print_results(result)

    elif args.folder:
        model = load_model(args.model)
        run_batch(model, args.folder)

    else:
        print("\n  No arguments provided. Usage examples:")
        print("    python inference.py --image seeds.jpg")
        print("    python inference.py --folder ./test_images/")
        print("    python inference.py --api")
        print("    python inference.py --image seeds.jpg --conf 0.35 --iou 0.50\n")