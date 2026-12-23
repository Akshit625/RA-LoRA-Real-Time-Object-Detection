import av
import time
from collections import deque
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

class DetectionProcessor(VideoProcessorBase):
    def __init__(self):
        self.detector = None
        self.confidence = 0.35
        self.fps = 0.0
        self.latency_ms = 0.0
        self._last_frame = None
        self._latencies = deque(maxlen=30)
        self.detections = 0
    def recv(self, frame):
        started = time.perf_counter()
        image = frame.to_ndarray(format="bgr24")
        if self.detector:
            image, result = self.detector.predict(image, self.confidence)
            self.latency_ms = result["latency_ms"]
            self._latencies.append(self.latency_ms)
            self.detections = result["count"]
        now = time.perf_counter()
        if self._last_frame is not None:
            interval = now - self._last_frame
            if interval > 0:
                self.fps = 1.0 / interval
        self._last_frame = now
        return av.VideoFrame.from_ndarray(image, format="bgr24")

def render_webrtc(detector, confidence, running=True):
    ctx = webrtc_streamer(key="ra-lora-camera", mode=WebRtcMode.SENDRECV, video_processor_factory=DetectionProcessor, media_stream_constraints={"video": True, "audio": False}, async_processing=True)
    stats = {"fps": 0.0, "latency_ms": 0.0, "detections": 0}
    if ctx.video_processor:
        ctx.video_processor.detector = detector
        ctx.video_processor.confidence = confidence
        average_latency = sum(ctx.video_processor._latencies) / len(ctx.video_processor._latencies) if ctx.video_processor._latencies else 0.0
        stats = {"fps": ctx.video_processor.fps, "latency_ms": average_latency, "detections": ctx.video_processor.detections}
    if not detector:
        st.warning("YOLO weights are unavailable. The camera can still open, but detections are disabled.")
    return stats
