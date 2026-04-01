from __future__ import annotations

from dataclasses import dataclass

from ai_drone.vision.person_tracker import Detection


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


@dataclass
class FollowCommand:
    forward_ms: float
    right_ms: float
    down_ms: float
    yaw_rate_deg_s: float
    tracking: bool


class FollowController:
    def __init__(
        self,
        target_area: float,
        max_forward_ms: float,
        max_vertical_ms: float,
        max_yaw_rate_deg_s: float,
    ) -> None:
        self.target_area = target_area
        self.max_forward_ms = max_forward_ms
        self.max_vertical_ms = max_vertical_ms
        self.max_yaw_rate_deg_s = max_yaw_rate_deg_s

    def update(self, detection: Detection) -> FollowCommand:
        if not detection.found or detection.confidence < 0.35:
            return FollowCommand(0.0, 0.0, 0.0, 0.0, tracking=False)

        x_error = detection.center_x_norm - 0.5
        y_error = detection.center_y_norm - 0.45
        area_error = self.target_area - detection.area_norm

        yaw_rate = 0.0 if abs(x_error) < 0.06 else _clamp(x_error * 65.0, -self.max_yaw_rate_deg_s, self.max_yaw_rate_deg_s)
        down_ms = 0.0 if abs(y_error) < 0.08 else _clamp(y_error * 1.2, -self.max_vertical_ms, self.max_vertical_ms)
        forward_ms = 0.0 if abs(area_error) < 0.03 else _clamp(area_error * 6.0, -self.max_forward_ms, self.max_forward_ms)

        # Keep lateral motion disabled in the first version to reduce sideways surprises.
        return FollowCommand(
            forward_ms=forward_ms,
            right_ms=0.0,
            down_ms=down_ms,
            yaw_rate_deg_s=yaw_rate,
            tracking=True,
        )
