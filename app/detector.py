from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO

from app.config import (
    MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    HALF_PRECISION,
    MAX_DETECTIONS,
    CLASS_IDS,
    TARGET_CLASSES,
)


# =====================================================
# DETECTION DATA STRUCTURE
# =====================================================

@dataclass
class Detection:

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    track_id: Optional[int] = None

    @property
    def center(self) -> tuple[int, int]:
        """Return center coordinates of the bounding box."""

        x1, y1, x2, y2 = self.bbox

        return (
            (x1 + x2) // 2,
            (y1 + y2) // 2,
        )

    @property
    def bottom_center(self) -> tuple[int, int]:
        """Return bottom-center coordinates for zone analysis."""

        x1, y1, x2, y2 = self.bbox

        return (
            (x1 + x2) // 2,
            y2,
        )

    @property
    def width(self) -> int:

        x1, _, x2, _ = self.bbox

        return x2 - x1

    @property
    def height(self) -> int:

        _, y1, _, y2 = self.bbox

        return y2 - y1

    @property
    def area(self) -> int:

        return self.width * self.height

    def to_dict(self) -> dict:

        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
            "center": list(self.center),
            "bottom_center": list(self.bottom_center),
            "track_id": self.track_id,
        }


# =====================================================
# YOLO DETECTOR
# =====================================================

class ObjectDetector:

    def __init__(self):

        self.device = DEVICE
        self.image_size = IMAGE_SIZE
        self.confidence = CONFIDENCE_THRESHOLD
        self.iou = IOU_THRESHOLD

        print("[DETECTOR] Loading YOLO model...")

        self.model = YOLO(str(MODEL_PATH))

        print(f"[DETECTOR] Model: {MODEL_PATH.name}")
        print(f"[DETECTOR] Device: {self.device}")
        print(f"[DETECTOR] Image size: {self.image_size}")
        print(f"[DETECTOR] Confidence: {self.confidence}")
        print("[DETECTOR] Model loaded successfully.")

    # -------------------------------------------------
    # MODEL INFERENCE SETTINGS
    # -------------------------------------------------

    def get_inference_options(self) -> dict:

        return {
            "device": self.device,
            "imgsz": self.image_size,
            "conf": self.confidence,
            "iou": self.iou,
            "half": HALF_PRECISION,
            "classes": CLASS_IDS,
            "max_det": MAX_DETECTIONS,
            "verbose": False,
        }

    # -------------------------------------------------
    # OBJECT DETECTION
    # -------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:

        if frame is None or frame.size == 0:
            raise ValueError("Invalid input frame.")

        result = self.model.predict(
            source=frame,
            **self.get_inference_options(),
        )[0]

        return self.parse_result(result, frame.shape)

    # -------------------------------------------------
    # PARSE YOLO RESULTS
    # -------------------------------------------------

    def parse_result(
        self,
        result,
        frame_shape: tuple,
    ) -> list[Detection]:

        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        frame_height, frame_width = frame_shape[:2]

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.int().cpu().numpy()

        if result.boxes.id is not None:
            track_ids = result.boxes.id.int().cpu().numpy()
        else:
            track_ids = [None] * len(boxes)

        for bbox, score, class_id, track_id in zip(
            boxes,
            scores,
            classes,
            track_ids,
        ):

            class_id = int(class_id)

            if class_id not in TARGET_CLASSES:
                continue

            x1, y1, x2, y2 = bbox

            # Keep coordinates inside video frame
            x1 = max(0, min(int(x1), frame_width - 1))
            y1 = max(0, min(int(y1), frame_height - 1))
            x2 = max(0, min(int(x2), frame_width - 1))
            y2 = max(0, min(int(y2), frame_height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            detection = Detection(
                class_id=class_id,
                class_name=TARGET_CLASSES[class_id],
                confidence=float(score),
                bbox=(x1, y1, x2, y2),
                track_id=(
                    int(track_id)
                    if track_id is not None
                    else None
                ),
            )

            detections.append(detection)

        return detections

    # -------------------------------------------------
    # FILTER OBJECTS BY CLASS
    # -------------------------------------------------

    @staticmethod
    def filter_by_class(
        detections: list[Detection],
        class_name: str,
    ) -> list[Detection]:

        return [
            detection
            for detection in detections
            if detection.class_name == class_name
        ]

    # -------------------------------------------------
    # COUNT OBJECTS BY CLASS
    # -------------------------------------------------

    @staticmethod
    def count_by_class(
        detections: list[Detection],
    ) -> dict:

        counts = {}

        for detection in detections:

            name = detection.class_name

            counts[name] = counts.get(name, 0) + 1

        return counts