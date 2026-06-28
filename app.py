"""
============================================================
  SeedSense - Corn Seed Quality Detection
  Run:  streamlit run app.py
  Requires: pip install streamlit ultralytics opencv-python pillow fpdf2

  FILE STRUCTURE (top → bottom):
  1.  Imports & page config
  2.  Image compression utility
  3.  CSS — Google-palette design system
  4.  CSS — Mobile / responsive overrides
  5.  Model loader (cached)
  6.  Helper constants & small functions
  7.  render_class_breakdown()   — class-by-class seed breakdown HTML
  8.  render_scanning_animation() — loading spinner while inference runs
  9.  filter_results()           — filter results list by seed class
  10. render_charts()            — Plotly analytics dashboard (3 tabs)
  11. render_image_section()     — paginated image grid / detail view
  12. generate_pdf_report()      — FPDF batch PDF generator
  13. render_report_section()    — download CTA block
  14. App settings (conf/iou/weights)
  15. Top bar + Hero section     — static page header
  16. Model loading gate
  17. File uploader
  18. Inference loop + caching
  19. Batch metrics bar          — 7-card summary grid
  20. Section renders            — charts → image grid → report
============================================================
"""

# ══════════════════════════════════════════════════════════════════════════════
# 1. IMPORTS & PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
import os
import cv2
import time
import tempfile
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image
import base64
import streamlit as st
import requests

# Must be the very first Streamlit call.
# layout="wide"        → full-width content area (no centred narrow column)
# initial_sidebar_state="collapsed" → sidebar hidden by default (we hide it fully via CSS)
st.set_page_config(
    page_title="SeedSense - Corn Quality Inspector",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Local module — handles YOLO model loading, inference, annotation drawing, and
# per-class gram weights. Teja owns inference.py independently.
from inference import (
    load_model,
    run_inference,
    draw_annotations,
    compute_grams,
    SEED_WEIGHT_G,    # dict: {"healthy": 0.30, "defective": 0.28, …}
    CLASS_NAMES,      # list of raw class name strings
    CLASS_COLORS,     # dict: class → BGR color tuple for cv2 drawing
)

# ── FastAPI integration ────────────────────────────────────────────────────────
# API_BASE_URL is read from environment variable (set in docker-compose.yml).
# When running locally without Docker, falls back to localhost:8000.
# The Streamlit container calls the API container by its Docker service name "api".
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


# ══════════════════════════════════════════════════════════════════════════════
# 2. IMAGE COMPRESSION UTILITY
# Purpose: shrink user uploads to ≤ 200 KB before passing to YOLO so
#          inference stays fast and memory stays low on mobile networks.
# ══════════════════════════════════════════════════════════════════════════════
def compress_image_bytes(file_bytes: bytes, target_kb: int = 180) -> bytes:
    """
    Compress raw image bytes to at most `target_kb` kilobytes.

    Strategy:
      1. Decode bytes → OpenCV array.
      2. If largest dimension > 960 px, downscale proportionally.
      3. Re-encode as JPEG at progressively lower qualities (85 → 25).
      4. Return the first encoding that fits; if none does, halve dimensions
         and encode at quality 40 as a last resort.

    Returns original bytes unchanged if decoding fails.
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return file_bytes   # Can't decode — pass through unchanged

    # ── Step 1: cap longest side at 960 px ────────────────────────────────
    h, w = img.shape[:2]
    if max(h, w) > 960:
        scale = 960 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)

    # ── Step 2: try decreasing JPEG quality until size fits ───────────────
    target_bytes = target_kb * 1024
    for quality in [85, 75, 65, 55, 45, 35, 25]:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(buf) <= target_bytes:
            return buf.tobytes()

    # ── Step 3: absolute last resort — halve resolution ───────────────────
    img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2),
                     interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return buf.tobytes() if ok else file_bytes


# ══════════════════════════════════════════════════════════════════════════════
# 3. CSS — GOOGLE-PALETTE DESIGN SYSTEM
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  /* ── Google Fonts ─────────────────────────────────────────────────────── */
  @import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&family=Roboto:wght@300;400;500;700&family=Roboto+Mono:wght@400;600&display=swap');

  /* ── Design tokens (CSS custom properties) ───────────────────────────── */
  :root {
    --g-blue:   #4285F4;
    --g-red:    #EA4335;
    --g-yellow: #FBBC05;
    --g-green:  #34A853;
    --g-blue-l: #E8F0FE;
    --g-red-l:  #FCE8E6;
    --g-yel-l:  #FEF7E0;
    --g-grn-l:  #E6F4EA;
    --surface:  #FFFFFF;
    --bg:       #F8F9FA;
    --border:   #DADCE0;
    --text-1:   #202124;
    --text-2:   #5F6368;
    --text-3:   #80868B;
  }

  html, body, [class*="css"] { font-family: 'Roboto', sans-serif; }
  .stApp { background: var(--bg); color: var(--text-1); }

  section[data-testid="stSidebar"]              { display: none !important; }
  button[data-testid="stSidebarCollapseButton"],
  button[data-testid="collapsedControl"],
  [data-testid="stSidebarCollapsedControl"]     { display: none !important; }
  header[data-testid="stHeader"]                { display: none; }
  .block-container { padding-top: 0 !important; max-width: 100% !important; }

  .stApp p, .stApp span, .stApp label, .stApp div { color: var(--text-1); }
  .stSelectbox label, .stTextInput label            { color: var(--text-1) !important; }
  .stRadio label                                    { color: var(--text-1) !important; }

  .topbar {
    position: fixed; top: 0; left: 0; right: 0; z-index: 9999;
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 10px 28px; display: flex; align-items: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.10);
  }
  .topbar-logo { height: 32px; width: auto; object-fit: contain; }

  .hero-outer { background: var(--surface); border-bottom: 1px solid var(--border); width: 100%; }
  .hero-content {
    max-width: 820px; margin: 0 auto;
    padding: 56px 24px 44px; text-align: center;
    display: flex; flex-direction: column; align-items: center;
  }

  .hero-chip {
    display: inline-flex; align-items: center; gap: 8px;
    background: var(--g-blue-l); border-radius: 999px;
    padding: 5px 16px; font-size: 11px; font-weight: 500;
    letter-spacing: 0.06em; text-transform: uppercase; color: var(--g-blue);
    margin-bottom: 20px;
  }
  .hero-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--g-blue); animation: pulse 1.8s infinite; }

  .hero-headline {
    font-family: 'Google Sans', 'Roboto', sans-serif;
    font-size: clamp(1.8rem,4vw,2.8rem); font-weight: 700;
    line-height: 1.18; color: var(--text-1); letter-spacing: -0.01em; margin-bottom: 14px;
  }
  .hero-headline em { font-style: normal; color: var(--g-blue); }
  .hero-sub { font-size: 1rem; color: var(--text-2); line-height: 1.65; max-width: 480px; margin: 0 auto; }

  .section-title {
    font-size: 11px; font-weight: 600; letter-spacing: 0.10em;
    text-transform: uppercase; color: var(--text-2);
    border-left: 3px solid var(--g-blue); padding-left: 10px;
    margin: 32px 0 14px;
  }

  .batch-grid {
    display: grid; grid-template-columns: repeat(7,1fr);
    gap: 10px; margin-bottom: 8px;
  }
  .metric-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px 10px; text-align: center;
    box-shadow: 0 1px 2px rgba(0,0,0,0.06);
    transition: box-shadow .2s, transform .2s;
    position: relative; overflow: hidden;
  }
  .metric-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0;
    height: 3px; background: var(--g-blue);
  }
  .metric-card:hover { box-shadow: 0 4px 14px rgba(0,0,0,0.12); transform: translateY(-2px); }

  .metric-card .label { font-size: 9px; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-2) !important; margin-bottom: 8px; }
  .metric-card .value { font-size: 24px; font-weight: 700; color: var(--text-1) !important; font-family: 'Roboto Mono',monospace; line-height: 1; }
  .metric-card .sub   { font-size: 10px; color: var(--text-3); margin-top: 5px; font-family: 'Roboto Mono',monospace; }

  .metric-card.defective::before { background: var(--g-red); }
  .metric-card.defective .value  { color: var(--g-red) !important; }
  .metric-card.defective .sub    { color: var(--g-red); }

  .metric-card.broken::before    { background: var(--g-blue); }
  .metric-card.broken .value     { color: var(--g-blue) !important; }
  .metric-card.broken .sub       { color: var(--g-blue); }

  .metric-card.wrinkled::before  { background: var(--g-yellow); }
  .metric-card.wrinkled .value   { color: #B06000 !important; }
  .metric-card.wrinkled .sub     { color: #B06000; }

  .metric-card.quality::before   { background: var(--g-green); }
  .metric-card.quality .value    { color: var(--g-green) !important; }
  .metric-card.quality .sub      { color: var(--g-green); }

  @media (max-width:768px){
    .batch-grid { grid-template-columns: repeat(4,1fr); gap: 8px; }
    .metric-card { padding: 10px 4px; border-radius: 10px; }
    .metric-card .label { font-size: 7px; margin-bottom: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .metric-card .value { font-size: 15px; }
    .metric-card .sub   { font-size: 7px; margin-top: 3px; }
    .metric-card.quality {
      grid-column: 1/-1; display: flex; align-items: center;
      justify-content: center; gap: 14px; padding: 10px 16px;
      background: var(--g-grn-l); border-color: #A8D5B5;
    }
    .metric-card.quality .label,
    .metric-card.quality .value,
    .metric-card.quality .sub { margin: 0; white-space: nowrap; }
    .metric-card.quality .value { font-size: 20px; }
  }

  @media (max-width:420px){
    .batch-grid { grid-template-columns: repeat(3,1fr); }
    .metric-card .value { font-size: 14px; }
  }

  div[data-testid="stRadio"] { display: none !important; height: 0 !important; min-height: 0 !important; margin: 0 !important; padding: 0 !important; }
  div[data-testid="stRadio"] + div { margin-top: 0 !important; }

  .badge { font-size: 10px; font-weight: 600; padding: 3px 10px; border-radius: 12px; }
  .badge-good { background: var(--g-grn-l); color: #137333; border: 1px solid #A8D5B5; }
  .badge-warn { background: var(--g-yel-l); color: #B06000; border: 1px solid #FADA86; }
  .badge-bad  { background: var(--g-red-l); color: #C5221F; border: 1px solid #F5C6C2; font-weight: 700 !important; }

  .class-row { display: flex; align-items: center; padding: 6px 0; border-bottom: 1px solid #F1F3F4; font-size: 12px; }
  .class-dot  { width: 10px; height: 10px; border-radius: 50%; margin-right: 10px; flex-shrink: 0; }
  .class-name { flex: 1; color: var(--text-1) !important; }
  .class-count { font-family: 'Roboto Mono',monospace; color: var(--text-1) !important; font-weight: 600; min-width: 28px; text-align: right; }
  .class-grams { font-family: 'Roboto Mono',monospace; color: var(--text-2) !important; font-size: 11px; min-width: 52px; text-align: right; }

  .result-row {
    display: grid;
    grid-template-columns: 2fr 55px 65px 65px 65px 65px 75px 75px;
    align-items: center; padding: 9px 14px;
    border-bottom: 1px solid #F1F3F4;
    font-size: 12px; font-family: 'Roboto Mono',monospace;
    transition: background .12s;
  }
  .result-row:hover { background: #F8F9FA; }
  .result-row.hdr {
    font-size: 10px; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--text-2) !important;
    border-bottom: 1px solid var(--border); background: #F8F9FA;
  }
  .result-row .fn  { color: var(--text-1) !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .result-row .num { text-align: right; color: var(--text-1) !important; }

  .page-bar {
    display: flex; align-items: center; justify-content: center;
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 18px; margin-bottom: 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }
  .page-info { font-size: 13px; font-family: 'Roboto Mono',monospace; color: var(--text-1) !important; }
  .page-info b { color: var(--g-blue); }

  .stTabs [data-baseweb="tab-list"] { background: var(--surface) !important; border-bottom: 1px solid var(--border); gap: 0; }
  .stTabs [data-baseweb="tab"] { color: var(--text-2) !important; font-weight: 500; font-size: 13px; background: transparent !important; border: none !important; padding: 10px 20px; }
  .stTabs [aria-selected="true"] { color: var(--g-blue) !important; border-bottom: 3px solid var(--g-blue) !important; font-weight: 600; }
  .stTabs [data-baseweb="tab"]:hover { color: var(--g-blue) !important; background: #F8F9FA !important; }
  .stTabs [data-baseweb="tab-panel"] { background: var(--bg) !important; }

  div[data-baseweb="select"] * { color: var(--text-1) !important; background-color: var(--surface) !important; }
  div[data-baseweb="select"] svg { fill: var(--text-2) !important; }
  div[data-baseweb="radio"] label { color: var(--text-1) !important; }

  .stFileUploader { background: var(--surface) !important; border: 2px dashed var(--border) !important; border-radius: 12px !important; padding: 24px !important; }
  .stFileUploader span,.stFileUploader p,.stFileUploader small,.stFileUploader div { color: var(--text-2) !important; }
  .stFileUploader button { color: var(--g-blue) !important; background: var(--g-blue-l) !important; border: none !important; }
  .stFileUploader svg { color: var(--text-3) !important; fill: var(--text-3) !important; }

  .stTextInput input { color: var(--text-1) !important; background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; }
  .stTextInput input::placeholder { color: var(--text-3) !important; opacity: 1 !important; }
  .stTextInput input:focus { border-color: var(--g-blue) !important; box-shadow: 0 0 0 2px rgba(66,133,244,0.18) !important; }

  .quality-bar-wrap { margin-top: 10px; }

  .stButton > button {
    background: var(--surface) !important; color: var(--g-blue) !important;
    border: 1px solid var(--border) !important; border-radius: 8px !important;
    font-weight: 500 !important; font-size: 13px !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.08) !important; transition: all .15s !important;
  }
  .stButton > button:hover { background: var(--g-blue-l) !important; border-color: var(--g-blue) !important; }

  div.stDownloadButton > button {
    width: 240px !important; height: 46px !important; border-radius: 24px !important;
    font-weight: 600 !important; font-size: 14px !important;
    background: var(--g-blue) !important; border: none !important; color: #fff !important;
    box-shadow: 0 2px 8px rgba(66,133,244,0.35) !important; transition: all .2s !important;
  }
  div.stDownloadButton > button:hover {
    background: #3367D6 !important; box-shadow: 0 4px 14px rgba(66,133,244,0.45) !important;
  }

  .stProgress > div > div > div { background: var(--g-blue) !important; }

  .report-cta {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: 48px 40px; text-align: center; margin: 40px 0 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
  }
  .report-cta h2 { font-family: 'Google Sans','Roboto',sans-serif; font-size: 1.6rem; font-weight: 700; color: var(--text-1); margin-bottom: 10px; }
  .report-cta p  { color: var(--text-2); font-size: .95rem; line-height: 1.6; max-width: 460px; margin: 0 auto 28px; }
  .report-meta { display: flex; justify-content: center; gap: 32px; margin-bottom: 32px; flex-wrap: wrap; }
  .report-meta-item { text-align: center; }
  .report-meta-val   { font-family: 'Roboto Mono',monospace; font-size: 1.4rem; font-weight: 700; color: var(--g-blue); }
  .report-meta-label { font-size: 10px; color: var(--text-3); letter-spacing: 0.1em; text-transform: uppercase; margin-top: 2px; }

  .upload-hint { text-align: center; padding: 48px 20px; font-size: 14px; line-height: 1.8; color: var(--text-2); }
  .upload-icon { font-size: 52px; margin-bottom: 12px; }

  .scan-wrap { display:flex;flex-direction:column;align-items:center;justify-content:center;padding:48px 24px;gap:20px; }
  .scan-ring { width:56px;height:56px;border-radius:50%;border:3px solid var(--border);border-top-color:var(--g-blue);animation:spin .8s linear infinite; }
  .scan-line-wrap { width:240px;height:4px;background:var(--border);border-radius:3px;overflow:hidden; }
  .scan-line { height:100%;width:40%;background:linear-gradient(90deg,transparent,var(--g-blue),transparent);animation:scanSlide 1.2s ease-in-out infinite;border-radius:3px; }
  .scan-label { font-family:'Roboto Mono',monospace;font-size:.75rem;color:var(--text-2);letter-spacing:.1em; }
  .scan-file  { font-size:.7rem;color:var(--g-blue);max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap; }

  @media (max-width:640px){
    .stButton > button { font-size:11px !important; padding:4px 8px !important; min-height:32px !important; }
    .report-cta { padding:28px 16px; }
  }

  @keyframes pulse     { 0%,100%{opacity:1;transform:scale(1);}50%{opacity:.5;transform:scale(.75);} }
  @keyframes spin      { to{transform:rotate(360deg);} }
  @keyframes scanSlide { 0%{transform:translateX(-100%);}100%{transform:translateX(350%);} }
  @keyframes countUp   { from{opacity:0;transform:translateY(6px);}to{opacity:1;transform:translateY(0);} }
  .animate-in { animation: countUp .35s ease both; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 4. CSS — MOBILE / RESPONSIVE OVERRIDES (second block)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
div[class*="st-key-pagination_mobile_"]  { display: none !important; }
div[class*="st-key-pagination_desktop_"] { display: block !important; }

@media (max-width:768px){
  div[data-testid="stRadio"]                { display: none !important; }
  html,body,.stApp,.block-container         { max-width:100vw !important; overflow-x:hidden !important; }
  div[class*="st-key-pagination_desktop_"]  { display: none !important; }
  div[class*="st-key-pagination_mobile_"]   { display: block !important; }
  div[class*="st-key-pagination_mobile_"] .stButton > button                    { display: none !important; }
  div[class*="st-key-pagination_mobile_"] div[data-testid="stHorizontalBlock"]  { display: none !important; }
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 5. MODEL LOADER (CACHED)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def get_model():
    """Load and cache the YOLO model from best.pt."""
    return load_model("best.pt")


# ══════════════════════════════════════════════════════════════════════════════
# 6. HELPER CONSTANTS & SMALL FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

CLASS_DOT_COLORS = {
    "healthy":     "#34A853",
    "defective":   "#EA4335",
    "broken":      "#4285F4",
    "small_black": "#FBBC05",
    "others":      "#80868B",
}

CLASS_DISPLAY_NAMES = {
    "healthy":     "Healthy",
    "defective":   "Fungus",
    "broken":      "Broken",
    "small_black": "Wrinkled",
    "others":      "Others",
}


def get_base64_image(path):
    """Read a PNG/JPG file and return it as a base64 string for embedding in HTML."""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""


def quality_badge(score):
    """Return an HTML <span> badge for a quality score."""
    if score >= 90:
        return f'<span class="badge badge-good">✦ Premium &nbsp;{score}%</span>'
    elif score >= 75:
        return f'<span class="badge badge-warn">◈ Moderate &nbsp;{score}%</span>'
    else:
        return f'<span class="badge badge-bad">✗ Low Quality &nbsp;{score}%</span>'


def cv2_to_pil(img):
    """Convert an OpenCV BGR image array to a PIL RGB image for st.image()."""
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def run_on_upload(uploaded_file, model, conf, iou):
    """
    Full pipeline for a single uploaded file.

    PRIMARY path  → calls FastAPI /analyze endpoint (API_BASE_URL).
    FALLBACK path → runs inference locally if the API is unreachable.

    The result dict shape is identical in both paths so every downstream
    function (charts, PDF, image grid) works without any changes.

    Returns a result dict with keys:
      total, counts, grams, quality_score, annotated_path,
      pil_image, filename, orig_kb, comp_kb
    """
    raw_bytes        = uploaded_file.read()
    compressed_bytes = compress_image_bytes(raw_bytes, target_kb=80)

    # ── Try FastAPI first ──────────────────────────────────────────────────
    try:
        resp = requests.post(
            f"{API_BASE_URL}/analyze",
            files={"file": (uploaded_file.name, compressed_bytes, "image/jpeg")},
            timeout=60,
        )
        resp.raise_for_status()
        api_result = resp.json()

        # API returns JSON with counts/grams/quality_score but no pil_image.
        # We decode the compressed bytes locally just for display purposes —
        # no YOLO is run here, this is only for showing the image in the UI.
        nparr = np.frombuffer(compressed_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((100, 100, 3), dtype=np.uint8)

        # Re-draw annotations on the client side using data from the API response
        # so bounding boxes appear on the displayed image.
        detections = api_result.get("detections", [])
        counts     = api_result.get("counts", {})
        grams      = api_result.get("grams", {})
        qs         = api_result.get("quality_score", 0)
        total      = api_result.get("total", 0)

        if detections:
            img = draw_annotations(img.copy(), detections, counts, grams, qs, total)

        api_result["pil_image"] = cv2_to_pil(img)
        api_result["filename"]  = uploaded_file.name
        api_result["orig_kb"]   = len(raw_bytes) // 1024
        api_result["comp_kb"]   = len(compressed_bytes) // 1024

        # Ensure annotated_path key exists (not returned by API, not needed by UI)
        api_result.setdefault("annotated_path", None)
        return api_result

    except Exception as api_err:
        # ── Fallback: run inference locally ───────────────────────────────
        # This keeps the app working even when running without Docker.
        st.warning(f"API unreachable ({api_err}) — running local inference.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(compressed_bytes)
            tmp_path = tmp.name

        result = run_inference(model, tmp_path, conf=conf, iou=iou)
        os.unlink(tmp_path)

        orig = cv2.imread(result["annotated_path"]) if result.get("annotated_path") else None
        if orig is None:
            orig = np.zeros((100, 100, 3), dtype=np.uint8)

        result["pil_image"] = cv2_to_pil(orig)
        result["filename"]  = uploaded_file.name
        result["orig_kb"]   = len(raw_bytes) // 1024
        result["comp_kb"]   = len(compressed_bytes) // 1024
        return result


# ══════════════════════════════════════════════════════════════════════════════
# 7. render_class_breakdown(counts, grams)
# ══════════════════════════════════════════════════════════════════════════════
def render_class_breakdown(counts, grams):
    """Build and return an HTML string for the class breakdown list."""
    html = ""
    total = sum(counts[c] for c in counts) or 1

    for cls in ["healthy", "defective", "broken", "small_black", "others"]:
        dot  = CLASS_DOT_COLORS[cls]
        name = CLASS_DISPLAY_NAMES[cls]
        cnt  = counts[cls]
        pct  = int(cnt / total * 100)
        html += f"""
        <div class="class-row">
          <div class="class-dot" style="background:{dot}"></div>
          <div class="class-name">{name}</div>
          <div style="flex:2;margin:0 8px">
            <div style="background:#F1F3F4;border-radius:3px;height:5px">
              <div style="background:{dot};width:{pct}%;height:5px;border-radius:3px"></div>
            </div>
          </div>
          <div class="class-count">{cnt}</div>
          <div class="class-grams">{grams[cls]}g</div>
        </div>"""

    tc = sum(counts[c] for c in counts)
    html += f"""
        <div class="class-row" style="border-top:1px solid #DADCE0;margin-top:2px;padding-top:8px;border-bottom:none">
          <div class="class-dot" style="background:transparent"></div>
          <div class="class-name" style="color:#4285F4;font-weight:700">Total</div>
          <div style="flex:2;margin:0 8px"></div>
          <div class="class-count" style="color:#4285F4;font-weight:700">{tc}</div>
          <div class="class-grams" style="color:#4285F4;font-weight:700">{grams['total']}g</div>
        </div>"""
    return html


# ══════════════════════════════════════════════════════════════════════════════
# 8. render_scanning_animation(filename)
# ══════════════════════════════════════════════════════════════════════════════
def render_scanning_animation(filename):
    """Render the spinning ring + shimmer bar while inference is running."""
    st.markdown(f"""
    <div class="scan-wrap">
      <div class="scan-ring"></div>
      <div class="scan-line-wrap"><div class="scan-line"></div></div>
      <div class="scan-label">Compressing &amp; analysing…</div>
      <div class="scan-file">{filename}</div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 9. filter_results(results, active_filter)
# ══════════════════════════════════════════════════════════════════════════════
def filter_results(results, active_filter):
    """Filter the results list by the active toolbar filter key."""
    if active_filter == "all":
        return results
    if active_filter == "healthy":
        return [r for r in results if r["counts"]["defective"] == 0
                and r["counts"]["broken"] == 0 and r["counts"]["small_black"] == 0]
    return [r for r in results if r["counts"].get(active_filter, 0) > 0]


# ══════════════════════════════════════════════════════════════════════════════
# 10. render_charts(all_results)
# ══════════════════════════════════════════════════════════════════════════════
def render_charts(all_results):
    """Build and display the 3-tab Plotly analytics dashboard."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        st.warning("Install plotly: `pip install plotly`"); return

    ts  = sum(r["total"]                 for r in all_results)
    th  = sum(r["counts"]["healthy"]     for r in all_results)
    td  = sum(r["counts"]["defective"]   for r in all_results)
    tb  = sum(r["counts"]["broken"]      for r in all_results)
    tsb = sum(r["counts"]["small_black"] for r in all_results)
    tot = sum(r["counts"]["others"]      for r in all_results)

    st.markdown('<div class="section-title">Analytics Dashboard</div>', unsafe_allow_html=True)

    GCOL = ["#34A853","#EA4335","#4285F4","#FBBC05","#80868B"]
    CL   = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font=dict(color="#202124", family="Roboto, sans-serif"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#202124"), orientation="h"),
        margin=dict(t=60, b=40, l=40, r=20), height=360)
    AX = dict(
        gridcolor="#F1F3F4", color="#5F6368",
        tickfont=dict(color="#5F6368", size=11),
        title_font=dict(color="#5F6368", size=12),
        zerolinecolor="#DADCE0")

    tab1, tab2, tab3 = st.tabs(["Composition", "Per-Image Bars", "Quality Trend"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            vals = [th, td, tb, tsb, tot]
            lbls = ["Healthy","Fungus","Broken","Wrinkled","Others"]
            nz = [(l,v,c) for l,v,c in zip(lbls,vals,GCOL) if v > 0]
            if nz:
                l2, v2, c2_ = zip(*nz)
                fig = go.Figure(go.Pie(
                    labels=list(l2), values=list(v2), hole=0.58,
                    marker=dict(colors=list(c2_), line=dict(color="#fff", width=3)),
                    textinfo="percent+label", textfont=dict(size=12, color="#202124"),
                ))
                fig.add_annotation(
                    text=f"<b>{ts}</b><br><span style='font-size:11px'>Seeds</span>",
                    x=0.5, y=0.5, showarrow=False, font=dict(size=18, color="#202124"))
                fig.update_layout(
                    title=dict(text="Seed Composition", font=dict(size=14, color="#202124"), x=0.5),
                    **CL)
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            gp = round(th/ts*100, 1) if ts else 0
            bp = round(100-gp, 1)
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=["Healthy","Needs Attention"], y=[gp, bp],
                marker_color=["#34A853","#EA4335"],
                text=[f"{gp}%", f"{bp}%"], textposition="outside",
                textfont=dict(size=14, color="#202124")))
            fig2.update_layout(
                title=dict(text="Health vs Problem", font=dict(size=14, color="#202124"), x=0.5),
                yaxis=dict(**AX, range=[0,120], title="Percentage (%)"),
                xaxis=dict(**AX), showlegend=False, **CL)
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        fnames = [r.get("filename", f"Img {i+1}")[:20] for i,r in enumerate(all_results)]
        cats = {
            "Healthy" :[r["counts"]["healthy"]     for r in all_results],
            "Fungus"  :[r["counts"]["defective"]   for r in all_results],
            "Broken"  :[r["counts"]["broken"]      for r in all_results],
            "Wrinkled":[r["counts"]["small_black"] for r in all_results],
            "Others"  :[r["counts"]["others"]      for r in all_results],
        }
        fig3 = go.Figure()
        for (cat, vals), clr in zip(cats.items(), GCOL):
            if sum(vals) > 0:
                fig3.add_trace(go.Bar(
                    name=cat, x=fnames, y=vals, marker_color=clr,
                    text=vals, textfont=dict(color="#202124", size=10),
                    hovertemplate=f"<b>{cat}</b><br>%{{y}}<extra></extra>"))
        fig3.update_layout(
            barmode="stack",
            title=dict(text="Seeds per Image", font=dict(size=14, color="#202124"), x=0.5),
            yaxis=dict(**AX, title="Count"),
            xaxis=dict(**AX, tickangle=-30 if len(fnames) > 6 else 0),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#202124"),
                        orientation="h", y=-0.3),
            **{k:v for k,v in CL.items() if k not in ("legend","margin")},
            margin=dict(t=60, b=100, l=40, r=20))
        st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        qs  = [r["quality_score"] for r in all_results]
        fn2 = [r.get("filename", f"Img {i+1}")[:18] for i,r in enumerate(all_results)]
        cqs = ["#34A853" if q>=90 else "#FBBC05" if q>=75 else "#EA4335" for q in qs]
        fig4 = go.Figure()
        fig4.add_hline(y=90, line_dash="dot", line_color="#34A853", opacity=0.5,
                       annotation_text="Premium (90%)",
                       annotation_font=dict(color="#34A853", size=11))
        fig4.add_hline(y=75, line_dash="dot", line_color="#FBBC05", opacity=0.5,
                       annotation_text="Moderate (75%)",
                       annotation_font=dict(color="#B06000", size=11))
        fig4.add_trace(go.Scatter(
            x=fn2, y=qs, mode="lines+markers+text",
            line=dict(color="#4285F4", width=2.5),
            marker=dict(color=cqs, size=12, line=dict(color="#fff", width=2)),
            text=[f"{q}%" for q in qs], textposition="top center",
            textfont=dict(color="#202124", size=11),
            fill="tozeroy", fillcolor="rgba(66,133,244,0.06)",
            hovertemplate="<b>%{x}</b><br>Quality: %{y}%<extra></extra>"))
        fig4.update_layout(
            title=dict(text="Quality Score Trend", font=dict(size=14, color="#202124"), x=0.5),
            yaxis=dict(**AX, range=[0,115], title="Quality (%)"),
            xaxis=dict(**AX, tickangle=-30 if len(fn2) > 6 else 0),
            showlegend=False,
            **{k:v for k,v in CL.items() if k not in ("legend","margin")},
            margin=dict(t=60, b=80, l=50, r=20))
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 11. render_image_section(all_results)
# ══════════════════════════════════════════════════════════════════════════════
def render_image_section(all_results):
    """Render the paginated image inspector grid with filter/sort toolbar."""
    PAGE_SIZE = 9

    st.markdown('<div class="section-title">Image Inspector</div>', unsafe_allow_html=True)

    for key, default in [
        ("img_page",   0),
        ("img_view",   "cards"),
        ("img_search", ""),
        ("img_sort",   "Original order"),
        ("img_filter", "all"),
        ("detail_idx", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    if st.session_state["detail_idx"] is not None:
        idx = st.session_state["detail_idx"]
        if 0 <= idx < len(all_results):
            r  = all_results[idx]
            qs = r["quality_score"]
            bc = "#34A853" if qs >= 90 else "#FBBC05" if qs >= 75 else "#EA4335"
            st.markdown(f"""
            <div style="background:var(--surface);border:1px solid #DADCE0;border-radius:16px;
                        padding:28px;margin-bottom:24px;box-shadow:0 2px 8px rgba(0,0,0,0.08)">
              <div style="font-size:12px;color:#5F6368;font-family:monospace;margin-bottom:14px">
                📄 {r.get('filename','')}
              </div>""", unsafe_allow_html=True)
            ci, cn = st.columns([2, 1])
            with ci:
                st.image(r["pil_image"], use_container_width=True)
            with cn:
                st.markdown(quality_badge(qs), unsafe_allow_html=True)
                st.markdown(render_class_breakdown(r["counts"], r["grams"]), unsafe_allow_html=True)
                st.markdown(
                    f'<div style="margin-top:10px">'
                    f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#5F6368;margin-bottom:4px">'
                    f'<span>Quality</span><span style="color:{bc};font-weight:700">{qs}%</span></div>'
                    f'<div style="background:#F1F3F4;border-radius:4px;height:8px">'
                    f'<div style="background:{bc};width:{qs}%;height:8px;border-radius:4px"></div>'
                    f'</div></div>', unsafe_allow_html=True)
                if st.button("← Back to Gallery", key="detail_back"):
                    st.session_state["detail_idx"] = None
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
            return

    t1, t2, t3 = st.columns([3, 2, 2])

    with t1:
        search = st.text_input(
            "search", value=st.session_state["img_search"],
            placeholder="Search filename…", label_visibility="collapsed", key="search_inp")
        if search != st.session_state["img_search"]:
            st.session_state["img_search"] = search
            st.session_state["img_page"]   = 0

    with t2:
        fc = {
            "all":         len(all_results),
            "healthy":     len([r for r in all_results
                                if r["counts"]["defective"]==0
                                and r["counts"]["broken"]==0
                                and r["counts"]["small_black"]==0]),
            "defective":   len([r for r in all_results if r["counts"]["defective"]  > 0]),
            "broken":      len([r for r in all_results if r["counts"]["broken"]     > 0]),
            "small_black": len([r for r in all_results if r["counts"]["small_black"]> 0]),
            "others":      len([r for r in all_results if r["counts"]["others"]     > 0]),
        }
        fl = {
            "all":         f"All ({fc['all']})",
            "healthy":     f"Healthy ({fc['healthy']})",
            "defective":   f"Fungus ({fc['defective']})",
            "broken":      f"Broken ({fc['broken']})",
            "small_black": f"Wrinkled ({fc['small_black']})",
            "others":      f"Others ({fc['others']})",
        }
        fk = list(fl.keys()); fd = list(fl.values())
        sl = st.selectbox("filter", fd,
                          index=fk.index(st.session_state["img_filter"]),
                          label_visibility="collapsed", key="filter_sel")
        sk = fk[fd.index(sl)]
        if sk != st.session_state["img_filter"]:
            st.session_state["img_filter"] = sk
            st.session_state["img_page"]   = 0
            st.rerun()

    with t3:
        opts = ["Original order","Quality ↓","Quality ↑","Total seeds ↓"]
        sc = st.selectbox("sort", opts,
                          index=opts.index(st.session_state["img_sort"]),
                          label_visibility="collapsed", key="sort_sel")
        st.session_state["img_sort"] = sc

    filtered = filter_results(all_results, st.session_state["img_filter"])
    if st.session_state["img_search"]:
        q = st.session_state["img_search"].lower()
        filtered = [r for r in filtered if q in (r.get("filename") or "").lower()]
    if   "Quality ↓"    in sc: filtered.sort(key=lambda r: r["quality_score"], reverse=True)
    elif "Quality ↑"    in sc: filtered.sort(key=lambda r: r["quality_score"])
    elif "Total seeds"  in sc: filtered.sort(key=lambda r: r["total"],         reverse=True)

    n           = len(filtered)
    total_pages = max(1, (n + PAGE_SIZE - 1) // PAGE_SIZE)
    page        = min(st.session_state["img_page"], total_pages - 1)
    st.session_state["img_page"] = page
    page_items  = filtered[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]

    def _pgbar(pos):
        dc = st.container(key=f"pagination_desktop_{pos}")
        with dc:
            pa, pb, pc, pd, pe = st.columns([0.6, 0.6, 3, 0.6, 0.6])
            with pa:
                if st.button("⏮", key=f"f_{pos}", use_container_width=True, disabled=(page==0)):
                    st.session_state["img_page"] = 0; st.rerun()
            with pb:
                if st.button("◀", key=f"p_{pos}", use_container_width=True, disabled=(page==0)):
                    st.session_state["img_page"] = page - 1; st.rerun()
            with pc:
                s = page * PAGE_SIZE + 1
                e = min((page + 1) * PAGE_SIZE, n)
                st.markdown(
                    f'<div class="page-bar" style="margin:0"><span class="page-info">'
                    f'<b style="color:#4285F4">{s}–{e}</b> / <b style="color:#4285F4">{n}</b>'
                    f' &nbsp;·&nbsp; Page <b style="color:#4285F4">{page+1}</b> of {total_pages}'
                    f'</span></div>', unsafe_allow_html=True)
            with pd:
                if st.button("▶", key=f"n_{pos}", use_container_width=True, disabled=(page>=total_pages-1)):
                    st.session_state["img_page"] = page + 1; st.rerun()
            with pe:
                if st.button("⏭", key=f"l_{pos}", use_container_width=True, disabled=(page>=total_pages-1)):
                    st.session_state["img_page"] = total_pages - 1; st.rerun()

        def _plist(cur, tot):
            if tot <= 5:
                return list(range(tot))
            items = sorted({0, tot-1, cur, max(0,cur-1), min(tot-1,cur+1)})
            res, prev = [], None
            for it in items:
                if prev is not None and it - prev > 1:
                    res.append("…")
                res.append(it)
                prev = it
            return res

        pl = _plist(page, total_pages)
        pills = ""
        for it in pl:
            if it == "…":
                pills += '<span style="color:#9AA0A6;font-size:13px;padding:0 4px">…</span>'
            elif it == page:
                pills += (f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                          f'width:32px;height:32px;border-radius:8px;background:#4285F4;'
                          f'color:#fff;font-weight:700;font-size:13px">{it+1}</span>')
            else:
                pills += (f'<span onclick="document.getElementById(\'mpbtn_{pos}_{it}\').click()" '
                          f'style="display:inline-flex;align-items:center;justify-content:center;'
                          f'width:32px;height:32px;border-radius:8px;color:#5F6368;'
                          f'font-weight:500;font-size:13px;cursor:pointer">{it+1}</span>')

        po  = "0.3" if page == 0               else "1"
        no  = "0.3" if page >= total_pages - 1 else "1"
        pc_ = "" if page == 0               else f"document.getElementById('mpbtn_{pos}_{page-1}').click()"
        nc_ = "" if page >= total_pages - 1 else f"document.getElementById('mpbtn_{pos}_{page+1}').click()"
        fc_ = "" if page == 0               else f"document.getElementById('mpbtn_{pos}_0').click()"
        lc_ = "" if page >= total_pages - 1 else f"document.getElementById('mpbtn_{pos}_{total_pages-1}').click()"

        mc = st.container(key=f"pagination_mobile_{pos}")
        with mc:
            st.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:center;gap:4px;padding:8px 0">
              <span onclick="{fc_}" style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:8px;color:#5F6368;font-size:15px;cursor:pointer;opacity:{po}">⏮</span>
              <span onclick="{pc_}" style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:8px;color:#5F6368;font-size:15px;cursor:pointer;opacity:{po}">◀</span>
              <div style="display:flex;align-items:center;gap:4px">{pills}</div>
              <span onclick="{nc_}" style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:8px;color:#5F6368;font-size:15px;cursor:pointer;opacity:{no}">▶</span>
              <span onclick="{lc_}" style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:8px;color:#5F6368;font-size:15px;cursor:pointer;opacity:{no}">⏭</span>
            </div>""", unsafe_allow_html=True)

            nb = [it for it in pl if it != "…"]
            hc = st.columns(max(len(nb), 1))
            for i, it in enumerate(nb):
                with hc[i]:
                    st.markdown(f'<div id="mpbtn_{pos}_{it}" style="display:none">',
                                unsafe_allow_html=True)
                    if st.button(f"{it+1}", key=f"mhb_{pos}_{it}"):
                        st.session_state["img_page"] = it; st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

    if n == 0:
        st.markdown(
            '<div style="text-align:center;padding:40px;color:#5F6368;font-size:13px;">'
            'No images match this filter.</div>', unsafe_allow_html=True)
        return

    if st.session_state["img_view"] == "cards":
        _pgbar("top")
        for row in [page_items[i:i+3] for i in range(0, len(page_items), 3)]:
            cols = st.columns(3)
            for col, r in zip(cols, row):
                qs       = r["quality_score"]
                bc       = "#34A853" if qs >= 90 else "#FBBC05" if qs >= 75 else "#EA4335"
                fname    = r.get("filename", "")
                short    = fname[:28] + ("…" if len(fname) > 28 else "")
                comp_kb  = r.get("comp_kb", 0)
                with col:
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
                        f'<span style="font-size:11px;color:#5F6368;font-family:monospace;overflow:hidden;'
                        f'text-overflow:ellipsis;white-space:nowrap">{short}</span>'
                        f'<span style="font-size:9px;background:#E8F0FE;color:#4285F4;border-radius:8px;'
                        f'padding:2px 7px;white-space:nowrap;margin-left:6px">{comp_kb} KB</span>'
                        f'</div>', unsafe_allow_html=True)
                    st.image(r["pil_image"], use_container_width=True)
                    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
                    st.markdown(quality_badge(qs), unsafe_allow_html=True)
                    st.markdown(render_class_breakdown(r["counts"], r["grams"]),
                                unsafe_allow_html=True)
                    st.markdown(
                        f'<div style="margin-top:10px">'
                        f'<div style="display:flex;justify-content:space-between;font-size:11px;'
                        f'color:#5F6368;margin-bottom:4px">'
                        f'<span>Quality</span><span style="color:{bc};font-weight:700">{qs}%</span></div>'
                        f'<div style="background:#F1F3F4;border-radius:4px;height:6px">'
                        f'<div style="background:{bc};width:{qs}%;height:6px;border-radius:4px"></div>'
                        f'</div></div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
        _pgbar("bot")


# ══════════════════════════════════════════════════════════════════════════════
# 12. generate_pdf_report(all_results)
# ══════════════════════════════════════════════════════════════════════════════
def generate_pdf_report(all_results):
    """Build and return a PDF report as bytes, or None if fpdf2 is not installed."""
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    class PDF(FPDF):
        def header(self):
            try:
                if os.path.exists("logo.png"):
                    self.image("logo.png", x=12, y=4, w=14); tx = 32
                else:
                    tx = 12
            except:
                tx = 12
            self.set_fill_color(255,255,255); self.rect(0, 0, 210, 20, "F")
            self.set_font("Helvetica", "B", 13); self.set_text_color(66,133,244)
            self.set_x(tx); self.cell(0, 12, "3Frames - Corn Quality Inspection Report", ln=True)
            self.set_font("Helvetica", "", 8); self.set_text_color(95,99,104)
            self.set_x(tx)
            self.cell(0, 6, f"  Generated: {datetime.now().strftime('%d %b %Y  %H:%M:%S')}", ln=True)
            self.ln(2)

        def footer(self):
            self.set_y(-12); self.set_font("Helvetica", "", 8); self.set_text_color(95,99,104)
            self.cell(0, 8, f"Page {self.page_no()}  /  SeedSense Quality Report", align="C")

    pdf = PDF(); pdf.set_auto_page_break(auto=True, margin=15); pdf.set_margins(12, 22, 12)
    pdf.add_page(); pdf.set_font("Helvetica", "B", 16); pdf.set_text_color(32,33,36)
    pdf.cell(0, 10, "Batch Summary", ln=True); pdf.ln(3)

    ts  = sum(r["total"]                 for r in all_results)
    th  = sum(r["counts"]["healthy"]     for r in all_results)
    td  = sum(r["counts"]["defective"]   for r in all_results)
    tb  = sum(r["counts"]["broken"]      for r in all_results)
    tsb = sum(r["counts"]["small_black"] for r in all_results)
    tot = sum(r["counts"]["others"]      for r in all_results)
    tg  = round(sum(r["grams"]["total"]  for r in all_results), 1)
    aq  = round(th / ts * 100, 1) if ts else 0

    rows_data = [
        ("Images analysed", str(len(all_results)), ""),
        ("Total seeds",      str(ts),              f"{tg} g"),
        ("Healthy",          str(th),              f"{round(th  * SEED_WEIGHT_G['healthy'],   1)} g"),
        ("Fungus",           str(td),              f"{round(td  * SEED_WEIGHT_G['defective'], 1)} g"),
        ("Broken",           str(tb),              f"{round(tb  * SEED_WEIGHT_G['broken'],    1)} g"),
        ("Wrinkled",         str(tsb),             f"{round(tsb * SEED_WEIGHT_G['small_black'],1)} g"),
        ("Others",           str(tot),             f"{round(tot * SEED_WEIGHT_G['others'],    1)} g"),
        ("Average Quality",  f"{aq}%",             ""),
    ]

    pdf.set_font("Helvetica", "B", 8); pdf.set_text_color(95,99,104)
    pdf.cell(70, 7, "METRIC", border="B")
    pdf.cell(35, 7, "COUNT",  border="B", align="R")
    pdf.cell(35, 7, "WEIGHT", border="B", align="R"); pdf.ln()

    for metric, count, weight in rows_data:
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(32,33,36); pdf.cell(70, 7, metric)
        pdf.set_font("Helvetica", "B", 9); pdf.cell(35, 7, count, align="R")
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(66,133,244)
        pdf.cell(35, 7, weight, align="R"); pdf.ln()

    # PDF uses pil_image (already in memory) — no annotated_path needed
    for r in all_results:
        pil_img = r.get("pil_image")
        if pil_img is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as t:
                pil_img.save(t.name, "JPEG", quality=88)
                ti = t.name
            try:
                pdf.image(ti, x=12, w=180)
            except:
                pass
            finally:
                os.unlink(ti)
            pdf.ln(4)

    pb = bytes(pdf.output(dest="S"))
    return pb.encode("latin-1") if isinstance(pb, str) else pb


# ══════════════════════════════════════════════════════════════════════════════
# 13. render_report_section(all_results, pdf_bytes)
# ══════════════════════════════════════════════════════════════════════════════
def render_report_section(all_results, pdf_bytes):
    """Render the 'Download Full Inspection Report' CTA card."""
    ts = sum(r["total"]              for r in all_results)
    th = sum(r["counts"]["healthy"]  for r in all_results)
    aq = round(th / ts * 100, 1)     if ts else 0
    tg = round(sum(r["grams"]["total"] for r in all_results), 1)

    st.markdown(f"""
    <div class="report-cta">
      <div style="font-size:2.5rem;margin-bottom:12px">📋</div>
      <h2>Download Full Inspection Report</h2>
      <p>Complete batch analysis — annotated images, seed counts, weight estimates,
         and quality grades for all {len(all_results)} image(s).</p>
      <div class="report-meta">
        <div class="report-meta-item"><div class="report-meta-val">{len(all_results)}</div><div class="report-meta-label">Images</div></div>
        <div class="report-meta-item"><div class="report-meta-val">{ts}</div><div class="report-meta-label">Seeds Analysed</div></div>
        <div class="report-meta-item"><div class="report-meta-val">{aq}%</div><div class="report-meta-label">Avg Quality</div></div>
        <div class="report-meta-item"><div class="report-meta-val">{tg}g</div><div class="report-meta-label">Total Weight</div></div>
      </div>
    </div>""", unsafe_allow_html=True)

    if pdf_bytes:
        _, c, _ = st.columns([2, 1, 2])
        with c:
            st.download_button(
                "📄  Download PDF Report", pdf_bytes,
                file_name=f"SeedSense_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf")
    else:
        st.warning("Install fpdf2: `pip install fpdf2`")


# ══════════════════════════════════════════════════════════════════════════════
# 14. SETTINGS — confidence/IOU thresholds + seed gram weights
# ══════════════════════════════════════════════════════════════════════════════
conf_thresh   = 0.25
iou_thresh    = 0.40

w_healthy    = 0.30
w_defective  = 0.28
w_broken     = 0.18
w_smallblack = 0.20
w_others     = 0.25

import inference as _inf
_inf.SEED_WEIGHT_G["healthy"]    = w_healthy
_inf.SEED_WEIGHT_G["defective"]  = w_defective
_inf.SEED_WEIGHT_G["broken"]     = w_broken
_inf.SEED_WEIGHT_G["small_black"]= w_smallblack
_inf.SEED_WEIGHT_G["others"]     = w_others


# ══════════════════════════════════════════════════════════════════════════════
# 15. STATIC PAGE HEADER — topbar + hero
# ══════════════════════════════════════════════════════════════════════════════
logo_b64  = get_base64_image("logo.png")
logo_html = f'<img src="data:image/png;base64,{logo_b64}" class="topbar-logo">' if logo_b64 else ""

st.markdown(
    f'<div class="topbar"><div>{logo_html}</div></div>'
    f'<div style="height:62px"></div>',
    unsafe_allow_html=True)

st.markdown("""
<div class="hero-outer"><div class="hero-content">
  <div class="hero-chip"><span class="hero-dot"></span>Automated Corn Seed Quality Detection</div>
  <h1 class="hero-headline">The <em>AI-Powered</em> Seed Quality Inspector</h1>
  <p class="hero-sub">Upload batch images and instantly get seed counts, weight estimates,
    quality scores and analytics — powered by a custom-trained computer-vision model.</p>
</div></div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 16. MODEL LOADING GATE
# ══════════════════════════════════════════════════════════════════════════════
if not Path("best.pt").exists():
    st.error("⚠️  `best.pt` not found. Place model weights in the same folder as `app.py`.")
    st.stop()

with st.spinner("Loading model…"):
    model = get_model()


# ══════════════════════════════════════════════════════════════════════════════
# 17. FILE UPLOADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Upload Images</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Drop images", type=["jpg","jpeg","png"],
    accept_multiple_files=True, label_visibility="collapsed")

if not uploaded_files:
    st.markdown("""
    <div class="upload-hint">
      <div class="upload-icon">🌽</div>
      <strong style="color:#202124;font-size:16px">Drop your corn seed images here</strong><br>
      <span style="color:#5F6368">JPG · PNG · Batch analysis supported</span><br>
      <span style="font-size:12px;color:#80868B;margin-top:6px;display:block">
        Images are auto-compressed to &lt;200 KB before processing
      </span>
    </div>""", unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# 18. INFERENCE LOOP WITH CACHING
# ══════════════════════════════════════════════════════════════════════════════
cache_key = f"v3_{[f.name for f in uploaded_files]}_{conf_thresh}_{iou_thresh}"

if st.session_state.get("cache_key") != cache_key:
    st.session_state["img_page"] = 0
    all_results = []

    prog = st.progress(0, text="Analysing images…")
    ph   = st.empty()

    for i, uf in enumerate(uploaded_files, 1):
        with ph:
            render_scanning_animation(uf.name)
        all_results.append(run_on_upload(uf, model, conf_thresh, iou_thresh))
        prog.progress(i / len(uploaded_files), text=f"Processing {uf.name}…")

    prog.progress(1.0, text="Done!")
    time.sleep(0.3)
    ph.empty()
    prog.empty()

    st.session_state["all_results"] = all_results
    st.session_state["cache_key"]   = cache_key
else:
    all_results = st.session_state["all_results"]


# ══════════════════════════════════════════════════════════════════════════════
# 19. BATCH METRICS BAR
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Batch Overview</div>', unsafe_allow_html=True)

total_seeds   = sum(r["total"]                 for r in all_results)
total_healthy = sum(r["counts"]["healthy"]     for r in all_results)
total_defect  = sum(r["counts"]["defective"]   for r in all_results)
total_broken  = sum(r["counts"]["broken"]      for r in all_results)
total_sb      = sum(r["counts"]["small_black"] for r in all_results)
total_others  = sum(r["counts"]["others"]      for r in all_results)
total_grams   = round(sum(r["grams"]["total"]  for r in all_results), 1)
avg_quality   = round(total_healthy / total_seeds * 100, 1) if total_seeds else 0

batch_items = [
    ("Total Seeds", total_seeds,          f"{total_grams} g",                        ""),
    ("Healthy",     total_healthy,        f"{round(total_healthy * w_healthy, 1)} g", ""),
    ("Fungus",      total_defect,         f"{round(total_defect  * w_defective,1)} g","defective"),
    ("Broken",      total_broken,         f"{round(total_broken  * w_broken,   1)} g","broken"),
    ("Wrinkled",    total_sb,             f"{round(total_sb      * w_smallblack,1)} g","wrinkled"),
    ("Others",      total_others,         f"{round(total_others  * w_others,   1)} g",""),
    ("Avg Quality", f"{avg_quality}%",    f"{len(all_results)} image(s)",             "quality"),
]

st.markdown(
    '<div class="batch-grid">'
    + "".join(
        f'<div class="metric-card {cls} animate-in">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{val}</div>'
        f'<div class="sub">{sub}</div>'
        f'</div>'
        for label, val, sub, cls in batch_items)
    + '</div>',
    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 20. SECTION RENDERS — charts → image grid → report
# ══════════════════════════════════════════════════════════════════════════════
render_charts(all_results)
render_image_section(all_results)
pdf_bytes = generate_pdf_report(all_results)
render_report_section(all_results, pdf_bytes)