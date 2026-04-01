from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _get_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _get_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str
    openai_model: str
    openai_tts_model: str
    openai_tts_voice: str
    openai_stt_model: str
    drone_connection_string: str
    drone_baud: int
    drone_ready_timeout: int
    camera_index: int
    camera_width: int
    camera_height: int
    camera_fps: int
    yolo_model_path: str
    yolo_confidence: float
    follow_enabled_on_boot: bool
    follow_target_area: float
    follow_max_forward_ms: float
    follow_max_vertical_ms: float
    follow_max_yaw_rate_deg: float
    follow_loop_hz: float
    voice_enabled: bool
    voice_sample_rate: int
    voice_record_seconds: int
    voice_output_path: str
    voice_input_device: str
    voice_output_device: str

    @classmethod
    def load(cls, env_path: str | Path = ".env") -> "AppConfig":
        load_dotenv(env_path)
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5"),
            openai_tts_model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),
            openai_tts_voice=os.getenv("OPENAI_TTS_VOICE", "coral"),
            openai_stt_model=os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
            drone_connection_string=os.getenv("DRONE_CONNECTION_STRING", "/dev/ttyACM0"),
            drone_baud=_get_int("DRONE_BAUD", 115200),
            drone_ready_timeout=_get_int("DRONE_READY_TIMEOUT", 60),
            camera_index=_get_int("CAMERA_INDEX", 0),
            camera_width=_get_int("CAMERA_WIDTH", 640),
            camera_height=_get_int("CAMERA_HEIGHT", 480),
            camera_fps=_get_int("CAMERA_FPS", 20),
            yolo_model_path=os.getenv("YOLO_MODEL_PATH", "yolov8n.pt"),
            yolo_confidence=_get_float("YOLO_CONFIDENCE", 0.45),
            follow_enabled_on_boot=_get_bool("FOLLOW_ENABLED_ON_BOOT", False),
            follow_target_area=_get_float("FOLLOW_TARGET_AREA", 0.18),
            follow_max_forward_ms=_get_float("FOLLOW_MAX_FORWARD_MS", 1.0),
            follow_max_vertical_ms=_get_float("FOLLOW_MAX_VERTICAL_MS", 0.35),
            follow_max_yaw_rate_deg=_get_float("FOLLOW_MAX_YAW_RATE_DEG", 18.0),
            follow_loop_hz=_get_float("FOLLOW_LOOP_HZ", 8.0),
            voice_enabled=_get_bool("VOICE_ENABLED", False),
            voice_sample_rate=_get_int("VOICE_SAMPLE_RATE", 16000),
            voice_record_seconds=_get_int("VOICE_RECORD_SECONDS", 4),
            voice_output_path=os.getenv("VOICE_OUTPUT_PATH", "/tmp/ai_drone_reply.wav"),
            voice_input_device=os.getenv("VOICE_INPUT_DEVICE", ""),
            voice_output_device=os.getenv("VOICE_OUTPUT_DEVICE", ""),
        )
