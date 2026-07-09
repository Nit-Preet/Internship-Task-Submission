"""
streamlit_app.py  —  Senior Citizen Detection  |  Web Dashboard
Run:  streamlit run streamlit_app.py
"""

import streamlit as st
import cv2
import numpy as np
import os, sys, tempfile, time
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.detector import SeniorDetector

BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
OUTPUT = os.path.join(BASE, "output")
os.makedirs(OUTPUT, exist_ok=True)


# ──────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Senior Citizen Detection",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Dark base */
    .stApp { background: #1e1e2e; color: #cdd6f4; }
    .block-container { padding-top: 1.5rem; }

    /* Cards */
    .metric-card {
        background: #313244;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        border-left: 4px solid;
        margin-bottom: 0.6rem;
    }
    .card-blue  { border-color: #89b4fa; }
    .card-green { border-color: #a6e3a1; }
    .card-red   { border-color: #f38ba8; }
    .card-yellow{ border-color: #f9e2af; }
    .metric-val { font-size: 2rem; font-weight: 700; }
    .metric-lbl { font-size: 0.78rem; color: #a6adc8; }

    /* Section headers */
    h2, h3 { color: #cba6f7 !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #181825; }

    /* Buttons */
    .stButton > button {
        background: #89b4fa; color: #1e1e2e;
        border: none; border-radius: 8px;
        font-weight: 700; padding: 0.5rem 1.2rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    /* Table */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* Tag badges */
    .badge-senior {
        display: inline-block;
        background: #f38ba8; color: #1e1e2e;
        border-radius: 20px; padding: 2px 10px;
        font-size: 0.75rem; font-weight: 700;
    }
    .badge-normal {
        display: inline-block;
        background: #a6e3a1; color: #1e1e2e;
        border-radius: 20px; padding: 2px 10px;
        font-size: 0.75rem; font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  SESSION STATE
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_detector():
    return SeniorDetector(MODELS, OUTPUT)


def _stat_card(label, value, color_class, icon):
    st.markdown(f"""
    <div class="metric-card {color_class}">
        <div class="metric-lbl">{icon}  {label}</div>
        <div class="metric-val">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Senior Citizen\nDetection System")
    st.markdown("---")

    mode = st.radio("📌 Input Mode",
                    ["🖼️  Image Upload",
                     "🎬  Video Upload",
                     "📷  Webcam (Live)"],
                    index=0)

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    conf_thresh = st.slider("Face Confidence", 0.5, 0.95, 0.70, 0.05)
    show_conf   = st.checkbox("Show confidence scores", value=True)

    st.markdown("---")
    st.markdown("### 📂 About")
    st.caption("Built with OpenCV DNN · Tkinter · Streamlit")
    st.caption("Age & Gender: Levi & Hassner (2015)")


# ──────────────────────────────────────────────────────────────
#  MAIN LAYOUT
# ──────────────────────────────────────────────────────────────
st.markdown("# 🏥 Senior Citizen Detection Dashboard")
st.markdown("Detects **age · gender · senior citizen status** "
            "from images, video files, or live webcam.")
st.markdown("---")

detector = get_detector()

# Columns: video | stats
col_main, col_stats = st.columns([3, 1])


# ══════════════════════════════════════════════════════════════
#  IMAGE UPLOAD
# ══════════════════════════════════════════════════════════════
if "Image" in mode:
    uploaded = st.file_uploader("Upload an image",
                                type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        img_bytes = np.frombuffer(uploaded.read(), np.uint8)
        frame     = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

        result_frame = detector.process_frame(frame)
        result_rgb   = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)

        with col_main:
            st.markdown("### 📸 Detection Result")
            st.image(result_rgb, use_container_width=True)

        with col_stats:
            st.markdown("### 📈 Stats")
            s = detector.stats
            _stat_card("Faces Processed", s["total_faces"],
                       "card-blue",   "👤")
            _stat_card("Seniors Logged", s["seniors_detected"],
                       "card-red",    "🧓")

# ══════════════════════════════════════════════════════════════
#  VIDEO UPLOAD
# ══════════════════════════════════════════════════════════════
elif "Video" in mode:
    uploaded = st.file_uploader("Upload a video file",
                                type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False,
                                        suffix=".mp4") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        with col_main:
            st.markdown("### 🎬 Processing Video…")
            frame_placeholder = st.empty()
            progress          = st.progress(0)

        with col_stats:
            st.markdown("### 📈 Live Stats")
            fps_ph     = st.empty()
            faces_ph   = st.empty()
            seniors_ph = st.empty()

        frame_no = 0
        stop_btn = st.button("⏹  Stop Processing")

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break

            result_frame = detector.process_frame(frame)
            result_rgb   = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)

            frame_placeholder.image(result_rgb, use_container_width=True)

            frame_no += 1
            if total_frames > 0:
                progress.progress(min(frame_no / total_frames, 1.0))

            s = detector.stats
            with col_stats:
                fps_ph.markdown(f"""
                <div class="metric-card card-green">
                    <div class="metric-lbl">⚡ FPS</div>
                    <div class="metric-val">{s['fps']}</div>
                </div>
                """, unsafe_allow_html=True)
                faces_ph.markdown(f"""
                <div class="metric-card card-blue">
                    <div class="metric-lbl">👤 Faces</div>
                    <div class="metric-val">{s['total_faces']}</div>
                </div>
                """, unsafe_allow_html=True)
                seniors_ph.markdown(f"""
                <div class="metric-card card-red">
                    <div class="metric-lbl">🧓 Seniors</div>
                    <div class="metric-val">{s['seniors_detected']}</div>
                </div>
                """, unsafe_allow_html=True)

        cap.release()
        os.unlink(tmp_path)
        st.success("✅ Video processing complete!")

# ══════════════════════════════════════════════════════════════
#  WEBCAM LIVE (note: Streamlit webcam is single-shot)
# ══════════════════════════════════════════════════════════════
elif "Webcam" in mode:
    st.info("📷 Webcam captures one frame at a time in Streamlit. "
            "For continuous webcam feed, use the **Desktop App** (main.py).")
    snap_btn = st.button("📸 Capture Frame")
    if snap_btn:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if ret:
            result  = detector.process_frame(frame)
            result  = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            with col_main:
                st.image(result, caption="Captured frame",
                         use_container_width=True)
        else:
            st.error("Could not access webcam.")


# ══════════════════════════════════════════════════════════════
#  LOG TABLE  (always visible at bottom)
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 📊 Senior Citizen Log")

df = detector.logger.get_dataframe()
if df.empty:
    st.caption("No seniors detected yet.")
else:
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Logged",   len(df))
    col_b.metric("Male Seniors",   len(df[df["Gender"] == "Male"]))
    col_c.metric("Female Seniors", len(df[df["Gender"] == "Female"]))

    st.dataframe(df, use_container_width=True, height=280)

    # Export buttons
    exp_col1, exp_col2 = st.columns([1, 5])
    with exp_col1:
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️  Download CSV",
                           data=csv_data,
                           file_name="senior_log.csv",
                           mime="text/csv")

# ──────────────────────────────────────────────────────────────
#  SNAPSHOT GALLERY
# ──────────────────────────────────────────────────────────────
snap_dir = os.path.join(OUTPUT, "snapshots")
if os.path.isdir(snap_dir):
    snaps = sorted(os.listdir(snap_dir), reverse=True)[:9]
    if snaps:
        st.markdown("---")
        st.markdown("## 📸 Snapshot Gallery")
        cols = st.columns(min(len(snaps), 3))
        for i, fn in enumerate(snaps):
            fp = os.path.join(snap_dir, fn)
            try:
                img = Image.open(fp).resize((160, 160))
                cols[i % 3].image(img, caption=fn, width=160)
            except Exception:
                pass
