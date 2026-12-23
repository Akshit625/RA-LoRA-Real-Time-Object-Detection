from dataclasses import dataclass
import time
import cv2

from .peft_adapters import configure_model

@dataclass
class DetectorConfig:
    model_name: str = "yolov8n.pt"
    confidence: float = 0.35
    method: str = "RA-LoRA"
    checkpoint_fallback: bool = True
    rank: int = 8

class ObjectDetector:
    def __init__(self, config: DetectorConfig):
        from ultralytics import YOLO
        self.config = config
        self.model = YOLO(config.model_name)
        self.adapter_info = configure_model(self.model.model, config.method, config.rank)
        if self.adapter_info["layers"]:
            # Ultralytics' automatic Conv+BN fusion assumes every conv has a
            # raw `.weight`; keep adapter wrappers intact during inference.
            self.model.model.fuse = lambda verbose=False: self.model.model

    def predict(self, frame, confidence=None):
        start = time.perf_counter()
        results = self.model.predict(frame, conf=confidence or self.config.confidence, verbose=False)
        annotated = results[0].plot() if results else frame
        count = len(results[0].boxes) if results and results[0].boxes is not None else 0
        return annotated, {"count": count, "latency_ms": (time.perf_counter() - start) * 1000}
