from __future__ import annotations

import logging
from dataclasses import dataclass

from ultralytics import YOLO


LOGGER = logging.getLogger(__name__)
PERSON_CLASS_ID = 0


@dataclass
class Detection:
    found: bool
    confidence: float
    center_x_norm: float
    center_y_norm: float
    area_norm: float
    box: tuple[int, int, int, int] | None


class PersonTracker:
    def __init__(self, model_path: str, confidence: float) -> None:
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame) -> Detection:
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        if not results:
            return Detection(False, 0.0, 0.0, 0.0, 0.0, None)

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detection(False, 0.0, 0.0, 0.0, 0.0, None)

        frame_h, frame_w = frame.shape[:2]
        best = None
        best_score = -1.0

        for box in boxes:
            cls_id = int(box.cls[0].item())
            if cls_id != PERSON_CLASS_ID:
                continue

            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            area = width * height

            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0

            # Prefer confident detections near the image center.
            center_bias = 1.0 - abs((center_x / frame_w) - 0.5)
            score = conf * 0.8 + center_bias * 0.2 + (area / (frame_w * frame_h)) * 0.1

            if score > best_score:
                best_score = score
                best = Detection(
                    found=True,
                    confidence=conf,
                    center_x_norm=center_x / frame_w,
                    center_y_norm=center_y / frame_h,
                    area_norm=area / float(frame_w * frame_h),
                    box=(x1, y1, x2, y2),
                )

        return best or Detection(False, 0.0, 0.0, 0.0, 0.0, None)
