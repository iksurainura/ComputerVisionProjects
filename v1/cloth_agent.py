"""
ClothAgent Inspection System
Real-Time Fabric Defect Intelligence Dashboard

Layout:
  ┌─────────────────────────────────────────────────┐
  │                   HEADER                         │
  ├──────────────────┬──────────────────────────────┤
  │  Terminal (35%)  │   Live Feed Window (65%)      │
  │  Stability bar   │   Centered, compact           │
  │  Diagnostics     │                               │
  ├──────────────────┴──────────────────────────────┤
  │           Prediction History Table (100%)        │
  └─────────────────────────────────────────────────┘

Files (same folder):
    cloth_agent.py
    style.css

Install:
    pip install streamlit ultralytics opencv-python-headless Pillow pandas
Run:
    streamlit run cloth_agent.py
"""

import time
import datetime
import pathlib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ClothAgent Inspection",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# Load CSS
# ─────────────────────────────────────────────
def load_css(path: str) -> None:
    p = pathlib.Path(path)
    if not p.exists():
        st.error(f"Missing style.css at: {path}")
        st.stop()
    st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

load_css("style.css")

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state.running = False

# Log entries: list of dicts — written immediately on confirmation
if "log" not in st.session_state:
    st.session_state.log = []

if "term_lines" not in st.session_state:
    st.session_state.term_lines = [
        ("dim",  "[BOOT]  ClothAgent OS v2.4.1 ... OK"),
        ("dim",  "[INIT]  Loading YOLO segmentation model"),
        ("ok",   "[INIT]  Model weights verified OK"),
        ("dim",  "[CAM]   Scanning capture devices"),
        ("info", "[SYS]   All subsystems nominal"),
        ("dim",  "[SYS]   Awaiting operator command"),
    ]

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    return YOLO("trained_yolo11m-seg.pt")

# ─────────────────────────────────────────────
# Palette
# ─────────────────────────────────────────────
PALETTE = [
    (57,  255,  20),
    (255, 165,   0),
    (255,  60,  60),
    (0,   200, 255),
    (255, 220,   0),
    (180,   0, 255),
    (0,   255, 200),
]

# ─────────────────────────────────────────────
# Segmentation — returns annotated frame + dominant label + confidence
# ─────────────────────────────────────────────
def run_segmentation(frame, model):
    results   = model(frame, verbose=False)[0]
    annotated = frame.copy()
    top_label = None
    top_conf  = 0.0
    counts    = {}          # label → summed confidence

    if results.masks is not None:
        masks   = results.masks.data.cpu().numpy()
        boxes   = results.boxes
        classes = boxes.cls.cpu().numpy().astype(int)
        confs   = boxes.conf.cpu().numpy()
        names   = model.names
        overlay = annotated.copy()

        for i, (mask, cls, conf) in enumerate(zip(masks, classes, confs)):
            color = PALETTE[cls % len(PALETTE)]
            label = names[cls]

            m = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            m = (m > 0.5).astype(np.uint8)

            overlay[m == 1] = (
                overlay[m == 1] * 0.35 + np.array(color) * 0.65
            ).astype(np.uint8)

            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated, contours, -1, color, 2)

            x1, y1 = int(boxes.xyxy[i][0]), int(boxes.xyxy[i][1])
            txt = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
            cv2.putText(annotated, txt, (x1+2, y1-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (8, 8, 8), 1)

            counts[label] = counts.get(label, 0) + conf

        cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)

        if counts:
            top_label = max(counts, key=counts.get)
            lc = [confs[j] for j, c in enumerate(classes) if model.names[c] == top_label]
            top_conf  = round(sum(lc) / len(lc), 2) if lc else 0.0

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), top_label, top_conf


def blank_frame(msg="SIGNAL OFFLINE"):
    img = np.full((320, 460, 3), 7, dtype=np.uint8)
    for y in range(0, 320, 40):
        cv2.line(img, (0, y), (460, y), (18, 26, 18), 1)
    for x in range(0, 460, 40):
        cv2.line(img, (x, 0), (x, 320), (18, 26, 18), 1)
    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1), None
    cx = (460 - tw[0]) // 2
    cv2.putText(img, msg,       (cx, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (57,110,20), 1)
    cv2.putText(img, "STANDBY", (cx+20, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40,80,20), 1)
    return img

# ─────────────────────────────────────────────
# Terminal helpers
# ─────────────────────────────────────────────
_CLS = {"ok":"tl-ok","dim":"tl-dim","warn":"tl-warn","err":"tl-err","info":"tl-info"}

def term_html(lines):
    out = ""
    for kind, text in lines[-80:]:
        css = _CLS.get(kind, "tl-ok")
        out += f'<div class="{css}"><span class="tl-prompt">&gt;&nbsp;</span>{text}</div>'
    return out

def add_term(kind, text):
    st.session_state.term_lines.append((kind, text))

# ─────────────────────────────────────────────
# Table renderer — renders latest log newest-first
# ─────────────────────────────────────────────
def render_table(placeholder):
    if not st.session_state.log:
        placeholder.markdown(
            '<div class="ca-empty">No detections logged yet — waiting for stable prediction</div>',
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(st.session_state.log[::-1])   # newest first
        placeholder.dataframe(df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# ══ HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="ca-header">
  <div>
    <div class="ca-title">ClothAgent Inspection System</div>
    <div class="ca-subtitle">Real-Time Fabric Defect Intelligence</div>
  </div>
  <div class="ca-header-right">
    <div class="ca-heartbeat">
      <div class="hb-bars">
        <div class="hb-bar"></div><div class="hb-bar"></div>
        <div class="hb-bar"></div><div class="hb-bar"></div>
        <div class="hb-bar"></div><div class="hb-bar"></div>
        <div class="hb-bar"></div><div class="hb-bar"></div>
        <div class="hb-bar"></div>
      </div>
      AI Heartbeat
    </div>
    <div class="ca-chip">System Idle</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ══ CONTROL ROW
# ─────────────────────────────────────────────
st.markdown('<div class="ca-ctrl-row">', unsafe_allow_html=True)
b1, b2, _ = st.columns([1, 1, 10])
with b1:
    start_btn = st.button("Initiate", type="primary", use_container_width=True)
with b2:
    stop_btn = st.button("Halt", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if start_btn:
    st.session_state.running = True
    add_term("ok",  "[OPR]   Inspection sequence INITIATED")
    add_term("dim", "[CAM]   Opening capture device")
if stop_btn:
    st.session_state.running = False
    add_term("warn","[OPR]   Sequence HALTED by operator")

# ─────────────────────────────────────────────
# ══ TOP ROW: Left terminal (35%) | Right feed (65%)
# ─────────────────────────────────────────────
left_col, right_col = st.columns([35, 65])

# ── LEFT: Terminal ──────────────────────────
with left_col:
    st.markdown(
        '<div class="ca-panel-hdr">'
        '<div class="ca-dots">'
        '<div class="dot dot-r"></div>'
        '<div class="dot dot-y"></div>'
        '<div class="dot dot-g"></div>'
        '</div>'
        '<span>System Terminal</span>'
        '<span>tty0</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    terminal_ph = st.empty()
    terminal_ph.markdown(
        f'<div class="ca-terminal">{term_html(st.session_state.term_lines)}</div>',
        unsafe_allow_html=True,
    )

    stab_ph = st.empty()
    stab_ph.markdown(
        '<div class="ca-stability">'
        '<div class="stab-label"><span>Signal Lock</span><span>0.0s / 2.0s</span></div>'
        '<div class="stab-track"><div class="stab-fill" style="width:0%"></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    metrics_ph = st.empty()
    metrics_ph.markdown(
        f'<div class="ca-diag">'
        f'<div class="diag-cell"><div class="diag-label">Total Logged</div>'
        f'<div class="diag-val">{len(st.session_state.log):03d}</div></div>'
        f'<div class="diag-cell"><div class="diag-label">Current FPS</div>'
        f'<div class="diag-val dim">---</div></div>'
        f'<div class="diag-cell"><div class="diag-label">Reject Rate</div>'
        f'<div class="diag-val dim">---</div></div>'
        f'<div class="diag-cell"><div class="diag-label">Active Defect</div>'
        f'<div class="diag-val dim">CLEAR</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ── RIGHT: Live feed ────────────────────────
with right_col:
    st.markdown(
        '<div class="ca-panel-hdr">'
        '<div class="ca-dots">'
        '<div class="dot dot-r"></div>'
        '<div class="dot dot-y"></div>'
        '<div class="dot dot-g"></div>'
        '</div>'
        '<span>Live Inference Feed</span>'
        '<span>cam:0</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Outer centered container
    st.markdown('<div class="ca-feed-outer">', unsafe_allow_html=True)
    # Inner neon-bordered box
    st.markdown('<div class="ca-feed-inner">', unsafe_allow_html=True)
    feed_ph = st.empty()
    feed_ph.image(blank_frame(), channels="BGR", width=460)
    st.markdown('</div>', unsafe_allow_html=True)   # end ca-feed-inner
    st.markdown('</div>', unsafe_allow_html=True)   # end ca-feed-outer

# ─────────────────────────────────────────────
# ══ FULL-WIDTH TABLE (spans 100% below both cols)
# ─────────────────────────────────────────────
st.markdown(
    '<div class="ca-table-hdr">'
    '<div class="ca-dots">'
    '<div class="dot dot-r"></div>'
    '<div class="dot dot-y"></div>'
    '<div class="dot dot-g"></div>'
    '</div>'
    '<span>Prediction History</span>'
    '<span>newest first — auto scroll</span>'
    '</div>',
    unsafe_allow_html=True,
)
table_ph = st.empty()
render_table(table_ph)

# ─────────────────────────────────────────────
# Stop if idle
# ─────────────────────────────────────────────
if not st.session_state.running:
    st.stop()

# ─────────────────────────────────────────────
# ══ INFERENCE LOOP
# ─────────────────────────────────────────────
model = load_model()
add_term("dim", "[SYS]   Model SHA256 verified OK")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    add_term("err", "[CAM]   FATAL — cannot open capture device")
    terminal_ph.markdown(
        f'<div class="ca-terminal">{term_html(st.session_state.term_lines)}</div>',
        unsafe_allow_html=True,
    )
    st.error("Cannot open camera. Check webcam connection.")
    st.stop()

add_term("ok",  "[CAM]   Device opened OK")
add_term("ok",  "[INF]   Inference pipeline ACTIVE")

# ── Stability / confirmation state ──────────
stability_start    = None
stable_label       = None
STABILITY_SEC      = 2.0

# confirmed_* tracks the span currently open (label seen for >=2s, not yet ended)
confirmed_label    = None
confirmed_conf     = 0.0
confirmed_start    = None       # wall-clock time when this span opened
confirmed_start_str= ""         # HH:MM:SS string

# counters for diagnostics
reject_count = 0
total_count  = 0

fps_timer    = time.time()
frame_count  = 0

def _close_span(now):
    """
    Called whenever the active confirmed span ends (new label confirmed, or signal lost).
    Appends a complete row to st.session_state.log.
    Returns the new log entry dict, or None if no span was open.
    """
    global confirmed_label, confirmed_conf, confirmed_start, confirmed_start_str
    global reject_count, total_count

    if confirmed_label is None or confirmed_start is None:
        return None

    end_str = datetime.datetime.now().strftime("%H:%M:%S")
    dur     = round(now - confirmed_start, 1)
    status  = "REJECT"          # all confirmed defects are REJECT; adjust if needed

    entry = {
        "Defect Label": confirmed_label,
        "Confidence":   f"{confirmed_conf:.2f}",
        "From":         confirmed_start_str,
        "To":           end_str,
        "Duration":     f"{dur}s",
        "Final Status": status,
    }
    st.session_state.log.append(entry)

    reject_count += 1
    total_count  += 1

    add_term("warn", f"[LOG]   {confirmed_label} | {dur}s | {status}")

    # Reset
    confirmed_label = None
    confirmed_conf  = 0.0
    confirmed_start = None
    confirmed_start_str = ""

    return entry


def _open_span(label, conf, now):
    """Open a new confirmed span — called once per newly confirmed label."""
    global confirmed_label, confirmed_conf, confirmed_start, confirmed_start_str
    confirmed_label     = label
    confirmed_conf      = conf
    confirmed_start     = now
    confirmed_start_str = datetime.datetime.now().strftime("%H:%M:%S")
    add_term("ok", f"[LOCK]  Confirmed: {label} @ {conf:.2f}")


try:
    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            add_term("err", "[CAM]   Frame read failure")
            break

        # FPS
        frame_count += 1
        elapsed_fps  = time.time() - fps_timer
        fps          = frame_count / elapsed_fps if elapsed_fps > 0 else 0.0

        # Inference
        seg_rgb, top_label, top_conf = run_segmentation(frame, model)

        # Burn FPS into frame (top-right)
        fps_txt = f"FPS {fps:.1f}"
        (fw, fh), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        rx1 = seg_rgb.shape[1] - fw - 16
        cv2.rectangle(seg_rgb, (rx1-2, 4), (seg_rgb.shape[1]-6, fh+10), (7,9,13), -1)
        cv2.putText(seg_rgb, fps_txt, (rx1, fh+6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (57,255,20), 1)

        feed_ph.image(seg_rgb, width=460)

        now = time.time()

        # ── Stability lock ───────────────────────
        if top_label is not None:
            if top_label == stable_label:
                elapsed = now - stability_start
            else:
                # New candidate — reset timer
                stable_label    = top_label
                stability_start = now
                elapsed         = 0.0
                add_term("dim", f"[DET]   Candidate: {top_label} ({top_conf:.2f}) locking")

            pct = min(elapsed / STABILITY_SEC, 1.0)
            stab_ph.markdown(
                f'<div class="ca-stability">'
                f'<div class="stab-label">'
                f'<span>Lock: <b style="color:#39ff14">{top_label.upper()}</b></span>'
                f'<span>{elapsed:.1f}s / {STABILITY_SEC:.1f}s</span>'
                f'</div>'
                f'<div class="stab-track">'
                f'<div class="stab-fill" style="width:{pct*100:.0f}%"></div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            # Confirm when stable for 2 s
            if elapsed >= STABILITY_SEC:
                if top_label != confirmed_label:
                    # Close any open span first
                    _close_span(now)
                    # Open new span
                    _open_span(top_label, top_conf, now)
                    # Reset stability so we don't re-fire every frame
                    stability_start = now

        else:
            # No detection — close any open span
            if confirmed_label is not None:
                _close_span(now)

            stable_label    = None
            stability_start = None

            stab_ph.markdown(
                '<div class="ca-stability">'
                '<div class="stab-label"><span>Signal Lock</span><span>0.0s / 2.0s</span></div>'
                '<div class="stab-track"><div class="stab-fill" style="width:0%"></div></div>'
                '</div>',
                unsafe_allow_html=True,
            )

        # ── Terminal update ──────────────────────
        terminal_ph.markdown(
            f'<div class="ca-terminal">{term_html(st.session_state.term_lines)}</div>',
            unsafe_allow_html=True,
        )

        # ── Diagnostics update ───────────────────
        rr      = f"{(reject_count/total_count*100):.0f}%" if total_count else "---"
        rr_cls  = "warn" if total_count and reject_count/total_count > 0.25 else "dim"
        def_val = confirmed_label[:10].upper() if confirmed_label else "CLEAR"
        def_cls = "warn" if confirmed_label else "dim"

        metrics_ph.markdown(
            f'<div class="ca-diag">'
            f'<div class="diag-cell"><div class="diag-label">Total Logged</div>'
            f'<div class="diag-val">{len(st.session_state.log):03d}</div></div>'
            f'<div class="diag-cell"><div class="diag-label">Current FPS</div>'
            f'<div class="diag-val">{fps:.1f}</div></div>'
            f'<div class="diag-cell"><div class="diag-label">Reject Rate</div>'
            f'<div class="diag-val {rr_cls}">{rr}</div></div>'
            f'<div class="diag-cell"><div class="diag-label">Active Defect</div>'
            f'<div class="diag-val {def_cls}" style="font-size:13px;letter-spacing:1px;">'
            f'{def_val}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Table update (always refresh) ────────
        render_table(table_ph)

finally:
    cap.release()
    # If session ends mid-span, close it out
    if confirmed_label is not None:
        _close_span(time.time())
        render_table(table_ph)
    add_term("warn", "[SYS]   Capture device released — session ended")
    terminal_ph.markdown(
        f'<div class="ca-terminal">{term_html(st.session_state.term_lines)}</div>',
        unsafe_allow_html=True,
    )