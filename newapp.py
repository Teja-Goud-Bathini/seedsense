"""
============================================================
  SeedSense - Corn Seed Quality Detection
  Run:  streamlit run app.py
  Requires: pip install streamlit ultralytics opencv-python pillow fpdf2
============================================================
"""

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

st.set_page_config(
    page_title="SeedSense - Corn Quality Inspector",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from inference import (
    load_model,
    run_inference,
    draw_annotations,
    compute_grams,
    SEED_WEIGHT_G,
    CLASS_NAMES,
    CLASS_COLORS,
)

# ──────────────────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .stApp { background: #0a0e18; color: #e8eaf0; }

  section[data-testid="stSidebar"] { display: none !important; }
  button[data-testid="stSidebarCollapseButton"],
  button[data-testid="collapsedControl"],
  [data-testid="stSidebarCollapsedControl"] { display: none !important; }
  header[data-testid="stHeader"] { display: none; }
  .block-container { padding-top: 0 !important; max-width: 100% !important; }

  .stApp p, .stApp span, .stApp label, .stApp div { color: #ffffff; }
  .stSelectbox label, .stTextInput label { color: #ffffff !important; }
  .stRadio label { color: #ffffff !important; }
  /* Hide radio widget but kill its reserved space too */

  

  /* Topbar */
  .topbar {
    position: fixed; top: 0; left: 0; right: 0; z-index: 9999;
    background: white; backdrop-filter: blur(10px);
    border-bottom: 1px solid #1a2235;
    padding: 14px 32px; display: flex; align-items: center; justify-content: space-between;
  }
  .topbar-brand { display: flex; align-items: center; gap: 12px; }
  .topbar-logo { height: 36px; width: auto; object-fit: contain; }
  .topbar-title { font-family: 'Space Grotesk',sans-serif; font-size: 18px; font-weight: 700; color: #22c55e; }
  .topbar-sub { font-size: 11px; color: #c8d0e0; letter-spacing: 0.08em; }

  /* Hero */
  .hero-outer {
    width: 100%; overflow: hidden;
    background: linear-gradient(135deg, #050e08 0%, #071410 40%, #060c18 100%);
    border-bottom: 1px solid #1a2f1d;
  }
  .hero-content {
    max-width: 860px; margin: 0 auto;
    padding: 80px 24px 60px; text-align: center;
    display: flex; flex-direction: column; align-items: center;
  }
  .hero-headline {
    font-family: 'Space Grotesk',sans-serif;
    font-size: clamp(2rem,5vw,3.4rem); font-weight: 800;
    line-height: 1.1; color: #eaf2ec; letter-spacing: -0.03em; margin-bottom: 16px;
  }
  .hero-headline em { font-style: normal; color: #22c55e; }
  .hero-sub { font-size: 1rem; color: #7a9e84; line-height: 1.65; max-width: 520px; margin: 0 auto 0; }

  /* Section titles */
  .section-title {
    font-size: 11px; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: #22c55e;
    border-left: 3px solid #22c55e; padding-left: 10px;
    margin: 36px 0 18px 0;
  }

  /* Metric cards */
  .batch-grid {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 12px;
    margin-bottom: 8px;
  }
  .metric-card {
    background: #0f1520; border: 1px solid #1a2235;
    border-radius: 14px; padding: 20px 16px; text-align: center;
    transition: border-color 0.2s, transform 0.2s;
  }
  .metric-card:hover { border-color: #22c55e; transform: translateY(-2px); }
  .metric-card .label { font-size: 10px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #ffffff !important; margin-bottom: 10px; }
  .metric-card .value { font-size: 28px; font-weight: 700; color: #ffffff !important; font-family: 'JetBrains Mono',monospace; line-height: 1; }
  .metric-card .sub   { font-size: 12px; color: #4caf50; margin-top: 6px; font-family: 'JetBrains Mono',monospace; }
  .metric-card.defective .value { color: #ff5252 !important; }
  .metric-card.defective .sub   { color: #ff5252; }
  .metric-card.quality   .value { color: #4caf50 !important; }
  .metric-card.quality   .sub   { color: #81c784; }
  .metric-card.broken    .value { color: #29b6f6 !important; }
  .metric-card.broken    .sub   { color: #29b6f6; }

  @media (max-width: 768px) {
    .batch-grid { grid-template-columns: repeat(4, 1fr); gap: 8px; }
    .metric-card { padding: 10px 4px; border-radius: 10px; }
    .metric-card .label { font-size: 7px; margin-bottom: 5px; line-height: 1.2; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .metric-card .value { font-size: 16px; }
    .metric-card .sub   { font-size: 7px; margin-top: 3px; }
    .metric-card.quality {
      grid-column: 1 / -1;
      display: flex; align-items: center; justify-content: center; gap: 14px;
      padding: 12px 16px;
      background: linear-gradient(135deg, rgba(34,197,94,0.10), rgba(34,197,94,0.02));
      border-color: rgba(34,197,94,0.35);
    }
    .metric-card.quality .label,
    .metric-card.quality .value,
    .metric-card.quality .sub { margin: 0; white-space: nowrap; }
    .metric-card.quality .value { font-size: 22px; }
  }
  @media (max-width: 420px) {
    .batch-grid { grid-template-columns: repeat(3, 1fr); }
    .metric-card .value { font-size: 15px; }
  }

  /* Badge */
  .badge { font-size: 10px; font-weight: 700; padding: 3px 10px; border-radius: 20px; letter-spacing: 0.06em; }
  .badge-good { background: #1b3a1e; color: #4caf50; }
  .badge-warn { background: #3a2a1b; color: #ff9800; }
  .badge-bad  { background: rgba(255,82,82,0.18) !important; color: #ff5252 !important; border: 1px solid #ff5252 !important; font-weight: 800 !important; }

  /* Class rows */
  .class-row { display: flex; align-items: center; padding: 7px 0; border-bottom: 1px solid #131a26; font-size: 12px; }
  .class-dot  { width: 9px; height: 9px; border-radius: 50%; margin-right: 10px; flex-shrink: 0; }
  .class-name { flex: 1; color: #ffffff !important; }
  .class-count { font-family: 'JetBrains Mono',monospace; color: #ffffff !important; font-weight: 600; min-width: 28px; text-align: right; }
  .class-grams { font-family: 'JetBrains Mono',monospace; color: #ffffff !important; font-size: 11px; min-width: 52px; text-align: right; }

  /* Table */
  .result-row {
    display: grid;
    grid-template-columns: 2fr 55px 65px 65px 65px 65px 75px 75px;
    align-items: center; padding: 9px 14px;
    border-bottom: 1px solid #0e1420;
    color: #ffffff !important;
    font-size: 12px; font-family: 'JetBrains Mono',monospace;
    transition: background 0.12s;
  }
  .result-row:hover { background: #131a26; }
  .result-row.hdr {
    font-size: 10px; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: #ffffff !important;
    border-bottom: 1px solid #1a2235;
  }
  .result-row.hdr:hover { background: transparent; }
  .result-row .fn { color: #ffffff !important; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .result-row .num { text-align: right; color: #ffffff !important; }

  /* Pagination desktop bar */
  .page-bar {
    display: flex; align-items: center; justify-content: center;
    background: #0f1520; border: 1px solid #22c55e; border-radius: 10px;
    padding: 10px 18px; margin-bottom: 12px;
  }
  .page-info { font-size: 13px; font-family: 'JetBrains Mono',monospace; color: #ffffff !important; }
  .page-info b { color: #22c55e; }

  /* Charts */
  .stTabs [data-baseweb="tab-list"] { background: #0f1520 !important; border-bottom: 1px solid #1a2235; gap: 4px; }
  .stTabs [data-baseweb="tab"] { color: #ffffff !important; font-weight: 600; font-size: 13px; background: transparent !important; border: none !important; padding: 8px 20px; }
  .stTabs [aria-selected="true"] { color: #22c55e !important; border-bottom: 2px solid #22c55e !important; }
  .stTabs [data-baseweb="tab"]:hover { color: #22c55e !important; }
  .stTabs [data-baseweb="tab-panel"] { background: #0a0e18 !important; }

  div[data-baseweb="select"] * { color: #ffffff !important; background-color: #0f1520 !important; }
  div[data-baseweb="select"] svg { fill: #ffffff !important; }
  div[data-baseweb="radio"] label { color: #ffffff !important; }

  .stFileUploader [data-testid="stFileUploaderDropzoneInstructions"] svg,
  .stFileUploader svg { color: #ffffff !important; fill: #ffffff !important; }

  .stTextInput input { color: #ffffff !important; background: #0f1520 !important; border: 1px solid #1a2235 !important; }
  .stTextInput input::placeholder { color: #ffffff !important; opacity: 0.65 !important; }

  .quality-bar-wrap { margin-top: 10px; margin-bottom: 0; }

  /* Report CTA */
  .report-cta {
    background: rgba(1,1,9,0.1);
    border: 1px solid #1a3d22; border-radius: 20px;
    padding: 48px 40px; text-align: center; margin: 40px 0 20px;
  }
  .report-cta h2 { font-family:'Space Grotesk',sans-serif; font-size: 1.8rem; font-weight: 800; color: #eaf2ec; margin-bottom: 10px; }
  .report-cta p  { color: #a0b8a8; font-size: 0.95rem; line-height: 1.6; max-width: 460px; margin: 0 auto 28px; }
  .report-meta { display: flex; justify-content: center; gap: 32px; margin-bottom: 32px; flex-wrap: wrap; }
  .report-meta-item { text-align: center; }
  .report-meta-val   { font-family:'JetBrains Mono',monospace; font-size: 1.4rem; font-weight: 700; color: #22c55e; }
  .report-meta-label { font-size: 10px; color: #6b9e7a; letter-spacing: 0.1em; text-transform: uppercase; margin-top: 2px; }

  /* Upload hint */
  .upload-hint { text-align:center; padding:48px 20px; font-size:14px; line-height:1.8; color:#ffffff; }
  .upload-icon { font-size:52px; margin-bottom:12px; }

  /* Scan */
  .scan-wrap { display:flex;flex-direction:column;align-items:center;justify-content:center;padding:48px 24px;gap:20px; }
  .scan-ring { width:68px;height:68px;border-radius:50%;border:3px solid #1a2f1d;border-top-color:#22c55e;animation:spin 0.8s linear infinite; }
  .scan-line-wrap { width:240px;height:5px;background:#0e1a11;border-radius:3px;overflow:hidden; }
  .scan-line { height:100%;width:40%;background:linear-gradient(90deg,transparent,#22c55e,transparent);animation:scanSlide 1.2s ease-in-out infinite;border-radius:3px; }
  .scan-label { font-family:'JetBrains Mono',monospace;font-size:0.75rem;color:#ffffff;letter-spacing:0.1em; }
  .scan-file  { font-size:0.7rem;color:#22c55e;opacity:0.7;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap; }

  /* Progress */
  .stProgress > div > div > div { background: #22c55e !important; }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #1b3a1e, #0e2412) !important; color: #ffffff !important;
    border: 1px solid #2d5c30; border-radius: 8px;
    font-weight: 600; font-size: 13px; transition: all 0.2s;
  }
  .stButton > button:hover { background: #4caf50 !important; color: #0a0e18 !important; border-color: #4caf50; }

  div.stDownloadButton > button {
    width: 260px !important; height: 54px !important; border-radius: 12px !important;
    font-weight: 700 !important; font-size: 15px !important;
    background: linear-gradient(135deg, #1b3a1e, #0e2412) !important;
    border: 1.5px solid #22c55e !important; color: #22c55e !important;
    letter-spacing: 0.04em !important; transition: all 0.2s !important;
  }
  div.stDownloadButton > button:hover {
    background: #22c55e !important; color: #0a0e18 !important;
    box-shadow: 0 0 24px rgba(34,197,94,0.4) !important;
  }

  .stFileUploader { background: #0f1520 !important; color: black !important; border: 2px dashed #22c55e !important; border-radius: 18px !important; padding: 28px !important; }
  .stFileUploader span, .stFileUploader p, .stFileUploader small, .stFileUploader div { color: black !important; }
  .stFileUploader button { color: black !important; background: #e8eaf0 !important; }

  @media (max-width: 640px) {
    .stButton > button { font-size: 10px !important; padding: 2px 4px !important; min-height: 28px !important; height: 28px !important; line-height: 1 !important; }
    .page-bar { padding: 5px 8px !important; margin-bottom: 8px !important; }
    .page-info { font-size: 10px !important; }
  }

  @keyframes fadeSlideDown { from{opacity:0;transform:translateY(-12px);}to{opacity:1;transform:translateY(0);} }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1);}50%{opacity:0.4;transform:scale(0.7);} }
  @keyframes spin  { to{transform:rotate(360deg);} }
  @keyframes scanSlide { 0%{transform:translateX(-100%);}100%{transform:translateX(350%);} }
  @keyframes countUp { from{opacity:0;transform:translateY(8px);}to{opacity:1;transform:translateY(0);} }
  .animate-in { animation: countUp 0.4s ease both; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* Desktop: show desktop bar, hide mobile bar */
div[class*="st-key-pagination_mobile_"] { display: none !important; }
div[class*="st-key-pagination_desktop_"] { display: block !important; }

@media (max-width: 768px) {
    /* Hide Cards/Table radio on mobile */
    div[data-testid="stRadio"] { display: none !important; }

    /* No horizontal scroll */
    html, body, .stApp, .block-container {
        max-width: 100vw !important;
        overflow-x: hidden !important;
    }

    /* Swap: hide desktop, show mobile */
    div[class*="st-key-pagination_desktop_"] { display: none !important; }
    div[class*="st-key-pagination_mobile_"]  { display: block !important; }

    /* Hide the actual Streamlit buttons (triggered by HTML onclick) */
    div[class*="st-key-pagination_mobile_"] .stButton > button {
        display: none !important;
    }
    /* Hide the columns wrapper — no layout artifacts */
    div[class*="st-key-pagination_mobile_"] div[data-testid="stHorizontalBlock"] {
        display: none !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model("best.pt")


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

CLASS_DOT_COLORS = {
    "healthy":     "#4caf50",
    "defective":   "#ff5252",
    "broken":      "#29b6f6",
    "small_black": "#7c4dff",
    "others":      "#90a4ae",
}

CLASS_DISPLAY_NAMES = {
    "healthy":     "Healthy",
    "defective":   "Fungus",
    "broken":      "Broken",
    "small_black": "Wrinkled",
    "others":      "Others",
}

def get_base64_image(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""

def quality_badge(score):
    if score >= 90:
        return f'<span class="badge badge-good">✦ PREMIUM {score}%</span>'
    elif score >= 75:
        return f'<span class="badge badge-warn">◈ MODERATE {score}%</span>'
    else:
        return f'<span class="badge badge-bad">✗ LOW QUALITY {score}%</span>'

def cv2_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def run_on_upload(uploaded_file, model, conf, iou):
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    result = run_inference(model, tmp_path, conf=conf, iou=iou)
    os.unlink(tmp_path)
    orig = cv2.imread(result["annotated_path"]) if result.get("annotated_path") else None
    if orig is None:
        orig = np.zeros((100, 100, 3), dtype=np.uint8)
    result["pil_image"] = cv2_to_pil(orig)
    result["filename"]  = uploaded_file.name
    return result

def render_class_breakdown(counts, grams):
    html = ""
    for cls in ["healthy", "defective", "broken", "small_black", "others"]:
        dot  = CLASS_DOT_COLORS[cls]
        name = CLASS_DISPLAY_NAMES[cls]
        html += f"""
        <div class="class-row">
          <div class="class-dot" style="background:{dot}"></div>
          <div class="class-name" style="color:#ffffff">{name}</div>
          <div class="class-count" style="color:#ffffff">{counts[cls]}</div>
          <div class="class-grams" style="color:#ffffff">{grams[cls]}g</div>
        </div>"""
    total_count = sum(counts[c] for c in counts)
    total_g     = grams["total"]
    html += f"""
        <div class="class-row" style="border-top:1px solid #2d3a50;margin-top:2px;padding-top:8px;border-bottom:none">
          <div class="class-dot" style="background:transparent"></div>
          <div class="class-name" style="color:#22c55e;font-weight:700">Total</div>
          <div class="class-count" style="color:#22c55e;font-weight:700">{total_count}</div>
          <div class="class-grams" style="color:#22c55e;font-weight:700">{total_g}g</div>
        </div>"""
    return html

def render_scanning_animation(filename):
    st.markdown(f"""
    <div class="scan-wrap">
      <div class="scan-ring"></div>
      <div class="scan-line-wrap"><div class="scan-line"></div></div>
      <div class="scan-label">Scanning image</div>
      <div class="scan-file">{filename}</div>
    </div>""", unsafe_allow_html=True)

def filter_results(results, active_filter):
    if active_filter == "all":
        return results
    if active_filter == "healthy":
        return [r for r in results if r["counts"]["defective"] == 0 and r["counts"]["broken"] == 0 and r["counts"]["small_black"] == 0]
    return [r for r in results if r["counts"].get(active_filter, 0) > 0]


# ──────────────────────────────────────────────────────────────────────────────
# CHARTS
# ──────────────────────────────────────────────────────────────────────────────

def render_charts(all_results):
    try:
        import plotly.graph_objects as go
        HAS_PLOTLY = True
    except ImportError:
        HAS_PLOTLY = False

    total_seeds   = sum(r["total"]                 for r in all_results)
    total_healthy = sum(r["counts"]["healthy"]     for r in all_results)
    total_defect  = sum(r["counts"]["defective"]   for r in all_results)
    total_broken  = sum(r["counts"]["broken"]      for r in all_results)
    total_sb      = sum(r["counts"]["small_black"] for r in all_results)
    total_others  = sum(r["counts"]["others"]      for r in all_results)

    st.markdown('<div class="section-title">Analytics Dashboard</div>', unsafe_allow_html=True)

    if not HAS_PLOTLY:
        st.warning("Install plotly for charts: `pip install plotly`")
        return

    CHART_LAYOUT = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ffffff", family="Inter, sans-serif"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#ffffff"), orientation="h"),
        margin=dict(t=60, b=40, l=40, r=20),
        height=360,
    )
    AXIS_STYLE = dict(
        gridcolor="#1a2235", color="#ffffff",
        tickfont=dict(color="#ffffff", size=12),
        title_font=dict(color="#ffffff", size=13),
        zerolinecolor="#1a2235",
    )

    tab1, tab2, tab3 = st.tabs(["Composition", "Per-Image Bars", "Quality Trend"])

    with tab1:
        c1, c2 = st.columns([1, 1])
        with c1:
            labels  = ["Healthy", "Fungus", "Broken", "Wrinkled", "Others"]
            values  = [total_healthy, total_defect, total_broken, total_sb, total_others]
            colors  = ["#4caf50", "#ff5252", "#29b6f6", "#7c4dff", "#90a4ae"]
            non_zero = [(l,v,c) for l,v,c in zip(labels,values,colors) if v > 0]
            if non_zero:
                l2, v2, c2_ = zip(*non_zero)
                fig = go.Figure(go.Pie(
                    labels=list(l2), values=list(v2), hole=0.6,
                    marker=dict(colors=list(c2_), line=dict(color="#0a0e18", width=3)),
                    textinfo="percent+label", textfont=dict(size=13, color="#ffffff"),
                    hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
                ))
                fig.add_annotation(
                    text=f"<b>{total_seeds}</b><br><span style='font-size:11px;color:#ffffff'>Total Seeds</span>",
                    x=0.5, y=0.5, showarrow=False, font=dict(size=20, color="#ffffff"),
                )
                fig.update_layout(title=dict(text="Seed Composition", font=dict(size=15, color="#ffffff"), x=0.5), **CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            good_pct = round(total_healthy / total_seeds * 100, 1) if total_seeds else 0
            bad_pct  = round(100 - good_pct, 1)
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=["Healthy", "Needs Attention"], y=[good_pct, bad_pct],
                marker_color=["#4caf50", "#ff5252"],
                text=[f"{good_pct}%", f"{bad_pct}%"], textposition="outside",
                textfont=dict(size=15, color="#ffffff"),
            ))
            fig2.update_layout(
                title=dict(text="Health vs Problem Ratio", font=dict(size=15, color="#ffffff"), x=0.5),
                yaxis=dict(**AXIS_STYLE, range=[0, 120], title="Percentage (%)"),
                xaxis=dict(**AXIS_STYLE), showlegend=False, **CHART_LAYOUT,
            )
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        fnames   = [r.get("filename", f"Image {i+1}")[:20] for i, r in enumerate(all_results)]
        cat_data = {
            "Healthy":  [r["counts"]["healthy"]     for r in all_results],
            "Fungus":   [r["counts"]["defective"]   for r in all_results],
            "Broken":   [r["counts"]["broken"]      for r in all_results],
            "Wrinkled": [r["counts"]["small_black"] for r in all_results],
            "Others":   [r["counts"]["others"]      for r in all_results],
        }
        cat_colors = ["#4caf50", "#ff5252", "#29b6f6", "#7c4dff", "#90a4ae"]
        fig3 = go.Figure()
        for (cat, vals), clr in zip(cat_data.items(), cat_colors):
            if sum(vals) > 0:
                fig3.add_trace(go.Bar(
                    name=cat, x=fnames, y=vals, marker_color=clr,
                    hovertemplate=f"<b>{cat}</b><br>Count: %{{y}}<extra></extra>",
                    text=vals, textfont=dict(color="#ffffff", size=11),
                ))
        fig3.update_layout(
            barmode="stack",
            title=dict(text="Seed Count per Image", font=dict(size=15, color="#ffffff"), x=0.5),
            yaxis=dict(**AXIS_STYLE, title="Seed Count"),
            xaxis=dict(**AXIS_STYLE, tickangle=-30 if len(fnames) > 6 else 0),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#ffffff"), orientation="h", y=-0.3),
            **{k: v for k, v in CHART_LAYOUT.items() if k not in ("legend", "margin")},
            margin=dict(t=60, b=100, l=40, r=20),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        qs_vals   = [r["quality_score"] for r in all_results]
        fnames2   = [r.get("filename", f"Img {i+1}")[:18] for i, r in enumerate(all_results)]
        colors_qs = ["#4caf50" if q >= 90 else "#ff9800" if q >= 75 else "#ff5252" for q in qs_vals]
        fig4 = go.Figure()
        fig4.add_hline(y=90, line_dash="dot", line_color="#4caf50", opacity=0.6,
                       annotation_text="Premium (90%)", annotation_font=dict(color="#4caf50", size=12))
        fig4.add_hline(y=75, line_dash="dot", line_color="#ff9800", opacity=0.6,
                       annotation_text="Moderate (75%)", annotation_font=dict(color="#ff9800", size=12))
        fig4.add_trace(go.Scatter(
            x=fnames2, y=qs_vals, mode="lines+markers+text",
            line=dict(color="#22c55e", width=2.5),
            marker=dict(color=colors_qs, size=12, line=dict(color="#0a0e18", width=2)),
            text=[f"{q}%" for q in qs_vals], textposition="top center",
            textfont=dict(color="#ffffff", size=12),
            hovertemplate="<b>%{x}</b><br>Quality: %{y}%<extra></extra>",
            fill="tozeroy", fillcolor="rgba(34,197,94,0.08)",
        ))
        fig4.update_layout(
            title=dict(text="Quality Score Across Images", font=dict(size=15, color="#ffffff"), x=0.5),
            yaxis=dict(**AXIS_STYLE, range=[0, 115], title="Quality Score (%)"),
            xaxis=dict(**AXIS_STYLE, tickangle=-30 if len(fnames2) > 6 else 0),
            showlegend=False,
            **{k: v for k, v in CHART_LAYOUT.items() if k not in ("legend", "margin")},
            margin=dict(t=60, b=80, l=50, r=20),
        )
        st.plotly_chart(fig4, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# PAGINATED IMAGE GRID
# ──────────────────────────────────────────────────────────────────────────────

def render_image_section(all_results):
    PAGE_SIZE = 9
    st.markdown('<div class="section-title">Image Inspector</div>', unsafe_allow_html=True)

    for key, default in [("img_page", 0), ("img_view", "cards"), ("img_search", ""),
                         ("img_sort", "Original order"), ("img_filter", "all"),
                         ("detail_idx", None)]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Detail view ───────────────────────────────────────────────────────
    if st.session_state["detail_idx"] is not None:
        idx = st.session_state["detail_idx"]
        if 0 <= idx < len(all_results):
            r         = all_results[idx]
            fname     = r.get("filename", "")
            qs        = r["quality_score"]
            bar_color = "#4caf50" if qs >= 90 else "#ff9800" if qs >= 75 else "#ff5252"
            st.markdown(f"""
            <div style="background:#0f1520;border:1px solid #22c55e;border-radius:18px;
                        padding:28px;margin-bottom:24px">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
                <div style="font-size:13px;color:#22c55e;font-family:monospace;font-weight:700">📄 {fname}</div>
              </div>
            """, unsafe_allow_html=True)
            col_img, col_info = st.columns([2, 1])
            with col_img:
                st.image(r["pil_image"], use_container_width=True)
            with col_info:
                st.markdown(quality_badge(qs), unsafe_allow_html=True)
                st.markdown(render_class_breakdown(r["counts"], r["grams"]), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="quality-bar-wrap">'
                    f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#ffffff;margin-bottom:4px">'
                    f'<span>Quality Score</span><span style="color:{bar_color};font-weight:700">{qs}%</span></div>'
                    f'<div style="background:#131a26;border-radius:3px;height:8px">'
                    f'<div style="background:{bar_color};width:{qs}%;height:8px;border-radius:3px"></div>'
                    f'</div></div>', unsafe_allow_html=True
                )
                if st.button("← Back to Gallery", key="detail_back"):
                    st.session_state["detail_idx"] = None
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
            return

    # ── Toolbar ───────────────────────────────────────────────────────────
    t1, t2, t3, t4 = st.columns([3, 2, 2, 1.5])

    with t1:
        search = st.text_input(
            "search", value=st.session_state["img_search"],
            placeholder="Search by filename…", label_visibility="collapsed", key="search_inp"
        )
        if search != st.session_state["img_search"]:
            st.session_state["img_search"] = search
            st.session_state["img_page"]   = 0

    with t2:
        filter_counts = {
            "all":         len(all_results),
            "healthy":     len([r for r in all_results if r["counts"]["defective"] == 0 and r["counts"]["broken"] == 0 and r["counts"]["small_black"] == 0]),
            "defective":   len([r for r in all_results if r["counts"]["defective"]   > 0]),
            "broken":      len([r for r in all_results if r["counts"]["broken"]      > 0]),
            "small_black": len([r for r in all_results if r["counts"]["small_black"] > 0]),
            "others":      len([r for r in all_results if r["counts"]["others"]      > 0]),
        }
        filter_labels = {
            "all":         f"All ({filter_counts['all']})",
            "healthy":     f"Healthy ({filter_counts['healthy']})",
            "defective":   f"Fungus ({filter_counts['defective']})",
            "broken":      f"Broken ({filter_counts['broken']})",
            "small_black": f"Wrinkled ({filter_counts['small_black']})",
            "others":      f"Others ({filter_counts['others']})",
        }
        filter_keys    = list(filter_labels.keys())
        filter_display = list(filter_labels.values())
        current_filter_idx    = filter_keys.index(st.session_state["img_filter"])
        selected_filter_label = st.selectbox(
            "filter", filter_display, index=current_filter_idx,
            label_visibility="collapsed", key="filter_sel"
        )
        selected_filter_key = filter_keys[filter_display.index(selected_filter_label)]
        if selected_filter_key != st.session_state["img_filter"]:
            st.session_state["img_filter"] = selected_filter_key
            st.session_state["img_page"]   = 0
            st.rerun()

    with t3:
        sort_opts = ["Original order", "Quality ↓", "Quality ↑", "Total seeds ↓"]
        sc = st.selectbox(
            "sort", sort_opts,
            index=sort_opts.index(st.session_state["img_sort"]),
            label_visibility="collapsed", key="sort_sel"
        )
        st.session_state["img_sort"] = sc

    with t4:
        vc = st.radio(
            "view", ["Cards", "Table"],
            index=0 if st.session_state["img_view"] == "cards" else 1,
            horizontal=True, label_visibility="collapsed", key="view_rad"
        )
        st.session_state["img_view"] = "cards" if "Cards" in vc else "table"

    # ── Filter + search + sort ────────────────────────────────────────────
    filtered = filter_results(all_results, st.session_state["img_filter"])
    if st.session_state["img_search"]:
        q        = st.session_state["img_search"].lower()
        filtered = [r for r in filtered if q in (r.get("filename") or "").lower()]
    if "Quality ↓" in sc:
        filtered.sort(key=lambda r: r["quality_score"], reverse=True)
    elif "Quality ↑" in sc:
        filtered.sort(key=lambda r: r["quality_score"])
    elif "Total seeds" in sc:
        filtered.sort(key=lambda r: r["total"], reverse=True)

    n           = len(filtered)
    total_pages = max(1, (n + PAGE_SIZE - 1) // PAGE_SIZE)
    page        = min(st.session_state["img_page"], total_pages - 1)
    st.session_state["img_page"] = page
    page_items  = filtered[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]

    # ── Pagination helper ─────────────────────────────────────────────────
    def _pgbar(pos):
        # Desktop bar
        desktop_container = st.container(key=f"pagination_desktop_{pos}")
        with desktop_container:
            pa, pb, pc, pd, pe = st.columns([0.6, 0.6, 3, 0.6, 0.6])
            with pa:
                if st.button("⏮", key=f"f_{pos}", use_container_width=True, disabled=(page == 0)):
                    st.session_state["img_page"] = 0; st.rerun()
            with pb:
                if st.button("◀", key=f"p_{pos}", use_container_width=True, disabled=(page == 0)):
                    st.session_state["img_page"] = page - 1; st.rerun()
            with pc:
                start = page * PAGE_SIZE + 1
                end   = min((page + 1) * PAGE_SIZE, n)
                st.markdown(
                    f'<div class="page-bar" style="margin:0">'
                    f'<span class="page-info" style="color:#ffffff;white-space:nowrap">'
                    f'<b style="color:#22c55e">{start}–{end}</b>/<b style="color:#22c55e">{n}</b>'
                    f' &nbsp;·&nbsp; Pg <b style="color:#22c55e">{page+1}</b>/{total_pages}</span>'
                    f'</div>', unsafe_allow_html=True
                )
            with pd:
                if st.button("▶", key=f"n_{pos}", use_container_width=True, disabled=(page >= total_pages - 1)):
                    st.session_state["img_page"] = page + 1; st.rerun()
            with pe:
                if st.button("⏭", key=f"l_{pos}", use_container_width=True, disabled=(page >= total_pages - 1)):
                    st.session_state["img_page"] = total_pages - 1; st.rerun()

        # Mobile bar — pure HTML pill row + hidden real buttons
        def _page_list(current, total):
            if total <= 5:
                return list(range(total))
            items = sorted({0, total - 1, current,
                            max(0, current - 1), min(total - 1, current + 1)})
            result, prev = [], None
            for it in items:
                if prev is not None and it - prev > 1:
                    result.append("…")
                result.append(it)
                prev = it
            return result

        pages_list = _page_list(page, total_pages)

        pills_html = ""
        for it in pages_list:
            if it == "…":
                pills_html += '<span style="color:#6b7a99;font-size:13px;padding:0 4px">…</span>'
            elif it == page:
                pills_html += (
                    f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                    f'width:32px;height:32px;border-radius:7px;background:#22c55e;'
                    f'color:#0a0e18;font-weight:800;font-size:13px">{it + 1}</span>'
                )
            else:
                pills_html += (
                    f'<span onclick="document.getElementById(\'mpbtn_{pos}_{it}\').click()" '
                    f'style="display:inline-flex;align-items:center;justify-content:center;'
                    f'width:32px;height:32px;border-radius:7px;background:transparent;'
                    f'color:#6b7a99;font-weight:700;font-size:13px;cursor:pointer">{it + 1}</span>'
                )

        prev_op    = "0.25" if page == 0 else "1"
        next_op    = "0.25" if page >= total_pages - 1 else "1"
        prev_click = "" if page == 0 else f"document.getElementById('mpbtn_{pos}_{page - 1}').click()"
        next_click = "" if page >= total_pages - 1 else f"document.getElementById('mpbtn_{pos}_{page + 1}').click()"
        first_click= "" if page == 0 else f"document.getElementById('mpbtn_{pos}_0').click()"
        last_click = "" if page >= total_pages - 1 else f"document.getElementById('mpbtn_{pos}_{total_pages - 1}').click()"

        mobile_container = st.container(key=f"pagination_mobile_{pos}")
        with mobile_container:
            st.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:center;
                        gap:4px;padding:8px 0;margin:4px 0">
              <span onclick="{first_click}" style="display:inline-flex;align-items:center;justify-content:center;
                width:32px;height:32px;border-radius:7px;background:transparent;
                color:#6b7a99;font-size:15px;cursor:pointer;opacity:{prev_op}">⏮</span>
              <span onclick="{prev_click}" style="display:inline-flex;align-items:center;justify-content:center;
                width:32px;height:32px;border-radius:7px;background:transparent;
                color:#6b7a99;font-size:15px;cursor:pointer;opacity:{prev_op}">◀</span>
              <div style="display:flex;align-items:center;gap:4px">{pills_html}</div>
              <span onclick="{next_click}" style="display:inline-flex;align-items:center;justify-content:center;
                width:32px;height:32px;border-radius:7px;background:transparent;
                color:#6b7a99;font-size:15px;cursor:pointer;opacity:{next_op}">▶</span>
              <span onclick="{last_click}" style="display:inline-flex;align-items:center;justify-content:center;
                width:32px;height:32px;border-radius:7px;background:transparent;
                color:#6b7a99;font-size:15px;cursor:pointer;opacity:{next_op}">⏭</span>
            </div>
            """, unsafe_allow_html=True)

            # Hidden real Streamlit buttons triggered by HTML onclick
            num_btns    = [it for it in pages_list if it != "…"]
            hidden_cols = st.columns(max(len(num_btns), 1))
            for btn_idx, it in enumerate(num_btns):
                with hidden_cols[btn_idx]:
                    st.markdown(f'<div id="mpbtn_{pos}_{it}" style="display:none">', unsafe_allow_html=True)
                    if st.button(f"{it+1}", key=f"mhb_{pos}_{it}"):
                        st.session_state["img_page"] = it; st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

    # ── Empty state ───────────────────────────────────────────────────────
    if n == 0:
        st.markdown(
            '<div style="text-align:center;padding:40px;color:#ffffff;font-size:13px;">No images match this filter.</div>',
            unsafe_allow_html=True
        )
        return

    # ══════════════════════════════════════════════════════════════════════
    # CARDS VIEW
    # ══════════════════════════════════════════════════════════════════════
    if st.session_state["img_view"] == "cards":
        COLS = 3
        rows_of_items = [page_items[i:i + COLS] for i in range(0, len(page_items), COLS)]
        for row in rows_of_items:
            cols = st.columns(COLS)
            for col, r in zip(cols, row):
                fname     = r.get("filename", "")
                qs        = r["quality_score"]
                bar_color = "#4caf50" if qs >= 90 else "#ff9800" if qs >= 75 else "#ff5252"
                with col:
                    short_name = fname[:28] + ("…" if len(fname) > 28 else "")
                    st.markdown(
                        f'<div style="font-size:11px;color:#ffffff;font-family:monospace;'
                        f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'
                        f'padding:8px 0 4px">🖼 {short_name}</div>',
                        unsafe_allow_html=True
                    )
                    # Image with black background
                    st.markdown(
                        '<div style="background:#000000;border:1px solid #1a2235;'
                        'border-radius:10px;overflow:hidden;margin-bottom:8px">',
                        unsafe_allow_html=True
                    )
                    st.image(r["pil_image"], use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                    st.markdown(quality_badge(qs), unsafe_allow_html=True)
                    st.markdown(render_class_breakdown(r["counts"], r["grams"]), unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="quality-bar-wrap">'
                        f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#ffffff;margin-bottom:3px">'
                        f'<span style="color:#ffffff">Quality</span>'
                        f'<span style="color:{bar_color};font-weight:700">{qs}%</span></div>'
                        f'<div style="background:#131a26;border-radius:3px;height:6px">'
                        f'<div style="background:{bar_color};width:{qs}%;height:6px;border-radius:3px;'
                        f'{"box-shadow:0 0 8px #ff5252" if qs < 75 else ""}"></div>'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )
                    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # TABLE VIEW
    # ══════════════════════════════════════════════════════════════════════
    else:
        header = """<div class="result-row hdr">
          <span style="color:#ffffff">Filename</span>
          <span style="text-align:right;color:#ffffff">Total</span>
          <span style="text-align:right;color:#ffffff">Healthy</span>
          <span style="text-align:right;color:#ffffff">Fungus</span>
          <span style="text-align:right;color:#ffffff">Broken</span>
          <span style="text-align:right;color:#ffffff">Wrinkled</span>
          <span style="text-align:right;color:#ffffff">Weight</span>
          <span style="text-align:right;color:#ffffff">Quality</span>
        </div>"""
        rows = ""
        for r in page_items:
            fname = r.get("filename", "")
            qs    = r["quality_score"]
            clr   = "#4caf50" if qs >= 90 else "#ff9800" if qs >= 75 else "#ff5252"
            short = fname if len(fname) <= 50 else "…" + fname[-28:]
            rows += f"""<div class="result-row">
              <span class="fn" title="{fname}" style="color:#ffffff">{short}</span>
              <span class="num" style="color:#ffffff">{r['total']}</span>
              <span class="num" style="color:#4caf50">{r['counts']['healthy']}</span>
              <span class="num" style="color:#ff5252">{r['counts']['defective']}</span>
              <span class="num" style="color:#29b6f6">{r['counts']['broken']}</span>
              <span class="num" style="color:#7c4dff">{r['counts']['small_black']}</span>
              <span class="num" style="color:#ffffff">{r['grams']['total']}g</span>
              <span class="num" style="color:{clr};font-weight:700">{qs}%</span>
            </div>"""
        st.markdown(
            f'<div style="background:#0f1520;border:1px solid #1a2235;border-radius:12px;'
            f'overflow:hidden;margin-bottom:12px">{header}{rows}</div>',
            unsafe_allow_html=True
        )

    # Bottom pagination
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    _pgbar("bot")


# ──────────────────────────────────────────────────────────────────────────────
# PDF REPORT
# ──────────────────────────────────────────────────────────────────────────────

def generate_pdf_report(all_results):
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    class PDF(FPDF):
        def header(self):
            try:
                lp = "logo.png"
                if os.path.exists(lp):
                    self.image(lp, x=12, y=4, w=14); tx = 32
                else:
                    tx = 12
            except Exception:
                tx = 12
            self.set_fill_color(255,255,255); self.rect(0,0,210,20,"F")
            self.set_font("Helvetica","B",13); self.set_text_color(76,175,80)
            self.set_x(tx); self.cell(0,12,"3Frames - Corn Quality Inspection Report",ln=True)
            self.set_font("Helvetica","",8); self.set_text_color(100,110,130)
            self.set_x(tx); self.cell(0,6,f"  Generated: {datetime.now().strftime('%d %b %Y  %H:%M:%S')}",ln=True)
            self.ln(2)
        def footer(self):
            self.set_y(-12); self.set_font("Helvetica","",8); self.set_text_color(80,90,110)
            self.cell(0,8,f"Page {self.page_no()}  /  SeedSense Quality Report",align="C")

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(12,22,12)
    pdf.add_page()
    pdf.set_font("Helvetica","B",16); pdf.set_text_color(0,0,0)
    pdf.cell(0,10,"Batch Summary",ln=True); pdf.ln(3)

    ts  = sum(r["total"]                 for r in all_results)
    th  = sum(r["counts"]["healthy"]     for r in all_results)
    td  = sum(r["counts"]["defective"]   for r in all_results)
    tb  = sum(r["counts"]["broken"]      for r in all_results)
    tsb = sum(r["counts"]["small_black"] for r in all_results)
    tot = sum(r["counts"]["others"]      for r in all_results)
    tg  = round(sum(r["grams"]["total"]  for r in all_results),1)
    aq  = round(th/ts*100,1) if ts else 0

    rows = [
        ("Images analysed", str(len(all_results)), ""),
        ("Total seeds",      str(ts),  f"{tg} g"),
        ("Healthy",          str(th),  f"{round(th*SEED_WEIGHT_G['healthy'],1)} g"),
        ("Fungus",           str(td),  f"{round(td*SEED_WEIGHT_G['defective'],1)} g"),
        ("Broken",           str(tb),  f"{round(tb*SEED_WEIGHT_G['broken'],1)} g"),
        ("Wrinkled",         str(tsb), f"{round(tsb*SEED_WEIGHT_G['small_black'],1)} g"),
        ("Others",           str(tot), f"{round(tot*SEED_WEIGHT_G['others'],1)} g"),
        ("Average Quality",  f"{aq}%", ""),
    ]
    pdf.set_font("Helvetica","B",8); pdf.set_text_color(0,0,0)
    pdf.cell(70,7,"METRIC",border="B"); pdf.cell(35,7,"COUNT",border="B",align="R"); pdf.cell(35,7,"WEIGHT",border="B",align="R"); pdf.ln()
    for metric, count, weight in rows:
        pdf.set_font("Helvetica","",9);  pdf.set_text_color(0,0,0);   pdf.cell(70,7,metric)
        pdf.set_font("Helvetica","B",9); pdf.cell(35,7,count,align="R")
        pdf.set_font("Helvetica","",9);  pdf.set_text_color(0,128,0); pdf.cell(35,7,weight,align="R"); pdf.ln()

    for r in all_results:
        ap = r.get("annotated_path")
        if ap and os.path.exists(ap):
            img_cv = cv2.imread(ap)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as t:
                cv2.imwrite(t.name, img_cv, [cv2.IMWRITE_JPEG_QUALITY, 88]); ti = t.name
            try: pdf.image(ti, x=12, w=180)
            except Exception: pass
            finally: os.unlink(ti)
            pdf.ln(4)

    pb = bytes(pdf.output(dest="S"))
    return pb.encode("latin-1") if isinstance(pb, str) else pb


# ──────────────────────────────────────────────────────────────────────────────
# REPORT CTA
# ──────────────────────────────────────────────────────────────────────────────

def render_report_section(all_results, pdf_bytes):
    total_seeds   = sum(r["total"]             for r in all_results)
    total_healthy = sum(r["counts"]["healthy"] for r in all_results)
    avg_q         = round(total_healthy/total_seeds*100,1) if total_seeds else 0
    total_g       = round(sum(r["grams"]["total"] for r in all_results),1)

    st.markdown(f"""
    <div class="report-cta">
      <div style="font-size:2.5rem;margin-bottom:12px">📋</div>
      <h2>Download Full Inspection Report</h2>
      <p>Your complete batch analysis is ready — includes annotated images,
         seed counts, weight estimates, and quality grades for all {len(all_results)} image(s).</p>
      <div class="report-meta">
        <div class="report-meta-item">
          <div class="report-meta-val">{len(all_results)}</div>
          <div class="report-meta-label">Images</div>
        </div>
        <div class="report-meta-item">
          <div class="report-meta-val">{total_seeds}</div>
          <div class="report-meta-label">Seeds Analysed</div>
        </div>
        <div class="report-meta-item">
          <div class="report-meta-val">{avg_q}%</div>
          <div class="report-meta-label">Avg Quality</div>
        </div>
        <div class="report-meta-item">
          <div class="report-meta-val">{total_g}g</div>
          <div class="report-meta-label">Total Weight</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if pdf_bytes:
        _, c, _ = st.columns([2,1,2])
        with c:
            st.download_button(
                "📄  Download PDF Report", pdf_bytes,
                file_name=f"SeedSense_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )
    else:
        st.warning("Install fpdf2 to enable PDF export: `pip install fpdf2`")


# ──────────────────────────────────────────────────────────────────────────────
# SETTINGS
# ──────────────────────────────────────────────────────────────────────────────
conf_thresh  = 0.25
iou_thresh   = 0.40
w_healthy    = 0.30
w_defective  = 0.28
w_broken     = 0.18
w_smallblack = 0.20
w_others     = 0.25

import inference as _inf
_inf.SEED_WEIGHT_G["healthy"]     = w_healthy
_inf.SEED_WEIGHT_G["defective"]   = w_defective
_inf.SEED_WEIGHT_G["broken"]      = w_broken
_inf.SEED_WEIGHT_G["small_black"] = w_smallblack
_inf.SEED_WEIGHT_G["others"]      = w_others


# ──────────────────────────────────────────────────────────────────────────────
# TOP BAR
# ──────────────────────────────────────────────────────────────────────────────
logo_b64  = get_base64_image("logo.png")
logo_html = f'<img src="data:image/png;base64,{logo_b64}" class="topbar-logo">' if logo_b64 else ""
st.markdown(f"""
<div class="topbar">
  <div class="topbar-brand">{logo_html}</div>
</div>
<div style="height:70px"></div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# HERO
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-outer">
  <div class="hero-content">
    <div style="display:inline-flex;align-items:center;gap:8px;background:rgba(34,197,94,0.1);
         border:1px solid rgba(34,197,94,0.3);border-radius:999px;padding:5px 16px;
         font-size:0.68rem;font-weight:700;letter-spacing:0.18em;text-transform:uppercase;
         color:#22c55e;margin-bottom:22px;">
      <span style="width:7px;height:7px;border-radius:50%;background:#22c55e;animation:pulse 1.8s infinite"></span>
      Automated Corn Seed Quality Detection
    </div>
    <h1 class="hero-headline">The <em>AI-Powered</em><br>Seed Quality Inspector</h1>
    <p class="hero-sub">
      Upload batch images and instantly get seed counts, weight estimates,
      quality scores, and analytics — powered by a custom-trained computer-vision model.
    </p>
  </div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ──────────────────────────────────────────────────────────────────────────────
if not Path("best.pt").exists():
    st.error("⚠️  `best.pt` not found. Place your trained model weights in the same folder as `app.py`.")
    st.stop()

with st.spinner("Loading model…"):
    model = get_model()


# ──────────────────────────────────────────────────────────────────────────────
# UPLOAD
# ──────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Upload Images</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    label="Drop images", type=["jpg","jpeg","png"],
    accept_multiple_files=True, label_visibility="collapsed",
)

if not uploaded_files:
    st.markdown("""
    <div class="upload-hint">
      <div class="upload-icon">🌽</div>
      <strong style="color:#e8eaf0;font-size:16px">Drop your corn seed images here</strong><br>
      <span style="color:#c8d0e0">JPG · PNG · Batch analysis supported</span><br><br>
      <span style="font-size:12px;color:#8a9ab0">Results, charts, and a downloadable report appear instantly</span>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ──────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ──────────────────────────────────────────────────────────────────────────────
cache_key = f"v2_{[f.name for f in uploaded_files]}_{conf_thresh}_{iou_thresh}"
if st.session_state.get("cache_key") != cache_key:
    st.session_state["img_page"] = 0
    all_results = []
    prog = st.progress(0, text="Analysing images…")
    ph   = st.empty()
    for i, uf in enumerate(uploaded_files, 1):
        with ph: render_scanning_animation(uf.name)
        all_results.append(run_on_upload(uf, model, conf_thresh, iou_thresh))
        prog.progress(i/len(uploaded_files), text=f"Processing {uf.name}…")
    prog.progress(1.0, text="Done!"); time.sleep(0.3)
    ph.empty(); prog.empty()
    st.session_state["all_results"] = all_results
    st.session_state["cache_key"]   = cache_key
else:
    all_results = st.session_state["all_results"]


# ──────────────────────────────────────────────────────────────────────────────
# BATCH METRICS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Batch Overview</div>', unsafe_allow_html=True)

total_seeds   = sum(r["total"]                 for r in all_results)
total_healthy = sum(r["counts"]["healthy"]     for r in all_results)
total_defect  = sum(r["counts"]["defective"]   for r in all_results)
total_broken  = sum(r["counts"]["broken"]      for r in all_results)
total_sb      = sum(r["counts"]["small_black"] for r in all_results)
total_others  = sum(r["counts"]["others"]      for r in all_results)
total_grams   = round(sum(r["grams"]["total"]  for r in all_results),1)
avg_quality   = round(total_healthy/total_seeds*100,1) if total_seeds else 0

batch_items = [
    ("Total Seeds", total_seeds,       f"{total_grams} g",                       ""),
    ("Healthy",     total_healthy,     f"{round(total_healthy*w_healthy,1)} g",  ""),
    ("Fungus",      total_defect,      f"{round(total_defect*w_defective,1)} g", "defective"),
    ("Broken",      total_broken,      f"{round(total_broken*w_broken,1)} g",    "broken"),
    ("Wrinkled",    total_sb,          f"{round(total_sb*w_smallblack,1)} g",    ""),
    ("Others",      total_others,      f"{round(total_others*w_others,1)} g",    ""),
    ("Avg Quality", f"{avg_quality}%", f"{len(all_results)} image(s)",           "quality"),
]
cards_html = "".join(
    f'<div class="metric-card {cls} animate-in">'
    f'<div class="label">{label}</div>'
    f'<div class="value">{val}</div>'
    f'<div class="sub">{sub}</div>'
    f'</div>'
    for label, val, sub, cls in batch_items
)
st.markdown(f'<div class="batch-grid">{cards_html}</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# CHARTS
# ──────────────────────────────────────────────────────────────────────────────
render_charts(all_results)


# ──────────────────────────────────────────────────────────────────────────────
# IMAGE INSPECTOR
# ──────────────────────────────────────────────────────────────────────────────
render_image_section(all_results)


# ──────────────────────────────────────────────────────────────────────────────
# REPORT CTA
# ──────────────────────────────────────────────────────────────────────────────
pdf_bytes = generate_pdf_report(all_results)
render_report_section(all_results, pdf_bytes)