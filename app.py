"""RA-LoRA real-time object detection dashboard."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.detector import DetectorConfig, ObjectDetector
from src.metrics import adaptive_rank, get_system_metrics
from src.ui import inject_css, metric_card, plot_comparison, render_method_card, value_card

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None


st.set_page_config(page_title="RA-LoRA Dashboard", page_icon="◉", layout="wide", initial_sidebar_state="expanded")
inject_css()

if "detector" not in st.session_state:
    st.session_state.detector = None
if "running" not in st.session_state:
    st.session_state.running = False
if "selected_method" not in st.session_state:
    st.session_state.selected_method = "LoRA"

PEFT_METHODS = ["Full Fine-Tuning", "LoRA", "QLoRA", "AdaLoRA"]
if st.session_state.selected_method not in PEFT_METHODS:
    st.session_state.selected_method = "LoRA"

def choose_method(method: str):
    st.session_state.selected_method = method
    for name in PEFT_METHODS:
        st.session_state[f"peft_{name}"] = name == method
    st.session_state.detector = None

def method_checkpoint(method: str, default_model: str) -> tuple[str, bool]:
    slug = method.lower().replace(" ", "_").replace("-", "")
    candidate = Path("models") / f"{slug}.pt"
    return (str(candidate), False) if candidate.exists() else (default_model, True)


def comparison_data() -> pd.DataFrame:
    # Values start at zero so the cards never present stale reference readings.
    # The currently selected method is overwritten with live runtime values below.
    return pd.DataFrame([
        ["Full Fine-Tuning", 0.0, 0.0, 0.0],
        ["LoRA", 0.0, 0.0, 0.0],
        ["QLoRA", 0.0, 0.0, 0.0],
        ["AdaLoRA", 0.0, 0.0, 0.0],
        ["RA-LoRA", 0.0, 0.0, 0.0],
    ], columns=["Method", "FPS", "Latency (ms)", "Memory (GB)"])


@st.cache_resource(show_spinner=False)
def load_detector(model_name: str, confidence: float, method: str, checkpoint_fallback: bool, rank: int = 8):
    return ObjectDetector(DetectorConfig(model_name=model_name, confidence=confidence, method=method, checkpoint_fallback=checkpoint_fallback, rank=rank))


with st.sidebar:
    st.markdown("<div class='brand'><span class='brand-mark'>◉</span><span>RA-<b>LoRA</b></span></div>", unsafe_allow_html=True)
    st.caption("Resource-Aware Adaptive LoRA")
    st.divider()
    page = st.radio("Navigation", ["Live Detection", "Model Comparison"], label_visibility="collapsed")
    st.divider()
    st.subheader("Detection settings")
    model_name = st.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt"], help="The first run downloads weights from Ultralytics.")
    confidence = st.slider("Confidence threshold", 0.10, 0.95, 0.35, 0.05)
    source = st.selectbox("Input source", ["Webcam (WebRTC)", "Image upload"])
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"]) if source == "Image upload" else None
    if st.button("Load / reload model", use_container_width=True, type="primary"):
        with st.spinner("Loading YOLO weights…"):
            try:
                reload_checkpoint, reload_fallback = method_checkpoint(st.session_state.selected_method, model_name)
                reload_rank = adaptive_rank(get_system_metrics())
                st.session_state.detector = load_detector(reload_checkpoint, confidence, st.session_state.selected_method, reload_fallback, reload_rank)
                st.success("Model ready")
            except Exception as exc:
                st.session_state.detector = None
                st.error(f"Model unavailable: {exc}")
    st.caption("Webcam access requires browser permission and a local HTTPS/localhost session.")

if st.session_state.detector is None:
    selected_checkpoint, checkpoint_fallback = method_checkpoint(st.session_state.selected_method, model_name)
    try:
        selected_rank = adaptive_rank(get_system_metrics())
        st.session_state.detector = load_detector(selected_checkpoint, confidence, st.session_state.selected_method, checkpoint_fallback, selected_rank)
    except Exception:
        pass

metrics = get_system_metrics()
rank = adaptive_rank(metrics)

if page == "Model Comparison":
    st.title("Model comparison")
    st.caption("Reference benchmark values — replace with your own validation run for project reporting.")
    data = comparison_data()
    st.dataframe(data, use_container_width=True, hide_index=True)
    plot_comparison(data)
    st.stop()

st.markdown("<div class='topline'><div><h1>Live Object Detection <span>(YOLO + PEFT)</span></h1><p>Real-time resource-aware inference workspace</p></div><div class='live-pill'>● Real-Time Mode</div></div>", unsafe_allow_html=True)
if st_autorefresh:
    st_autorefresh(interval=2000, key="live-metrics-refresh")

left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown("<div class='panel-title'>◉ Detection stream</div>", unsafe_allow_html=True)
    live_stats = {"fps": 0.0, "latency_ms": 0.0}
    if source == "Webcam (WebRTC)":
        from src.webrtc import render_webrtc
        live_stats = render_webrtc(st.session_state.detector, confidence, st.session_state.running)
    elif uploaded:
        import cv2
        import numpy as np
        frame = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
        if st.session_state.detector:
            annotated, result = st.session_state.detector.predict(frame, confidence)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            st.caption(f"{result['count']} detections · {result['latency_ms']:.1f} ms inference")
        else:
            st.warning("Load a YOLO model to run inference.")
    else:
        st.markdown("<div class='empty-video'><div class='empty-icon'>◉</div><b>Camera preview</b><span>Grant webcam access to begin detection</span></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("FPS", f"{live_stats['fps']:.1f}" if live_stats['fps'] else "—", help="Measured inside the WebRTC video processor")
    c2.metric("Latency", f"{live_stats['latency_ms']:.1f} ms" if live_stats['latency_ms'] else "—", help="Measured YOLO inference time")
    c3.metric("Current rank", rank, help="Adaptive rank based on available system resources")

st.markdown("<div class='section-heading'>Live performance metrics <span>(measured from the current run)</span></div>", unsafe_allow_html=True)
st.markdown(f"<div class='selected-method-banner'><span>Current selected PEFT method</span><b>{st.session_state.selected_method}</b></div>", unsafe_allow_html=True)
live_metrics_top = st.columns(4, gap="small")
live_metrics_top[0].metric("Inference FPS", f"{live_stats['fps']:.1f}" if live_stats['fps'] else "Waiting")
live_metrics_top[1].metric("Avg latency", f"{live_stats['latency_ms']:.1f} ms" if live_stats['latency_ms'] else "Waiting")
live_metrics_top[2].metric("Detections/frame", live_stats["detections"] if live_stats["fps"] else "Waiting")
live_metrics_top[3].metric("Detection CPU", f"{metrics.cpu:.1f}%")
live_metrics_bottom = st.columns(4, gap="small")
live_metrics_bottom[0].metric("Detection RAM", f"{metrics.ram:.1f}%")
live_metrics_bottom[1].metric("Process memory", f"{metrics.process_memory_gb:.2f} GB")
live_metrics_bottom[2].metric("Detection GPU", f"{metrics.gpu:.1f}%" if metrics.gpu is not None else "Unavailable")
live_metrics_bottom[3].metric("Detection VRAM", f"{metrics.gpu_memory_gb:.2f} GB" if metrics.gpu_memory_gb is not None else "Unavailable")
if metrics.gpu is not None or metrics.gpu_memory_gb is not None:
    gpu_util = f"{metrics.gpu:.1f}% utilization" if metrics.gpu is not None else "utilization unavailable"
    gpu_mem = f"{metrics.gpu_memory_gb:.2f} GB VRAM used" if metrics.gpu_memory_gb is not None else "VRAM telemetry unavailable"
    st.caption(f"Live per-process NVIDIA telemetry ({metrics.gpu_name}): {gpu_util} · {gpu_mem}")
else:
    st.caption("Per-process NVIDIA telemetry unavailable; GPU values are not simulated and background GPU usage is excluded.")

with right:
    st.markdown("<div class='panel-title'>▣ System resources</div>", unsafe_allow_html=True)
    a, b = st.columns(2, gap="small")
    a.markdown(metric_card("Detection CPU", metrics.cpu, "blue", "YOLO process"), unsafe_allow_html=True)
    b.markdown(metric_card("Detection RAM", metrics.ram, "purple", "YOLO process"), unsafe_allow_html=True)
    c, d = st.columns(2, gap="small")
    c.markdown(metric_card("Detection GPU", metrics.gpu, "green", metrics.gpu_label), unsafe_allow_html=True)
    d.markdown(value_card("Detection VRAM", f"{metrics.gpu_memory_gb:.2f} GB" if metrics.gpu_memory_gb is not None else "Unavailable", "teal", f"{metrics.gpu_memory_pct:.1f}% of GPU" if metrics.gpu_memory_pct is not None else "VRAM telemetry unavailable"), unsafe_allow_html=True)
    st.markdown("<div class='panel-title'>⚙ PEFT control</div>", unsafe_allow_html=True)
    st.write("Select one active technique:")
    for method in PEFT_METHODS:
        st.checkbox(method, value=(st.session_state.selected_method == method), key=f"peft_{method}", on_change=choose_method, args=(method,))
    active_checkpoint, fallback = method_checkpoint(st.session_state.selected_method, model_name)
    st.markdown(f"<div class='control-box'><div><span>Current model</span><b>{Path(active_checkpoint).name}</b></div><div><span>Method</span><b class='tag'>{st.session_state.selected_method}</b></div><div><span>Adaptive rank</span><b class='rank'>{rank}</b></div><div><span>Status</span><b class='status'>{'Ready' if st.session_state.detector else 'Model unavailable'}</b></div></div>", unsafe_allow_html=True)

st.markdown(f"<div class='section-heading'>Performance metrics <span>(selected method: {st.session_state.selected_method}; live runtime values)</span></div>", unsafe_allow_html=True)
data = comparison_data()
selected_row = data["Method"] == st.session_state.selected_method
if live_stats["fps"]:
    data.loc[selected_row, "FPS"] = live_stats["fps"]
    data.loc[selected_row, "Latency (ms)"] = live_stats["latency_ms"]
    data.loc[selected_row, "Memory (GB)"] = metrics.process_memory_gb
cols = st.columns(5)
for col, (_, row) in zip(cols, data.iterrows()):
    with col:
        render_method_card(row)

st.markdown("<div class='section-heading'>Performance comparison <span>(selected method live; other methods reference)</span></div>", unsafe_allow_html=True)
plot_comparison(data)
