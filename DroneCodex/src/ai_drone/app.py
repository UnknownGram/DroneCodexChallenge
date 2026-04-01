from __future__ import annotations

import logging
import signal
import threading
import time

from ai_drone.assistant.openai_assistant import OpenAIAssistant
from ai_drone.config import AppConfig
from ai_drone.control.follow_controller import FollowController
from ai_drone.drone.flight_controller import FlightController
from ai_drone.vision.camera import CameraStream
from ai_drone.vision.person_tracker import PersonTracker


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger("ai_drone")


class DroneApp:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.shutdown_event = threading.Event()
        self.follow_enabled = config.follow_enabled_on_boot

        self.flight = FlightController(
            connection_string=config.drone_connection_string,
            baud=config.drone_baud,
            ready_timeout=config.drone_ready_timeout,
        )
        self.camera = CameraStream(
            camera_index=config.camera_index,
            width=config.camera_width,
            height=config.camera_height,
            fps=config.camera_fps,
        )
        self.tracker = PersonTracker(
            model_path=config.yolo_model_path,
            confidence=config.yolo_confidence,
        )
        self.follow = FollowController(
            target_area=config.follow_target_area,
            max_forward_ms=config.follow_max_forward_ms,
            max_vertical_ms=config.follow_max_vertical_ms,
            max_yaw_rate_deg_s=config.follow_max_yaw_rate_deg,
        )
        self.assistant = OpenAIAssistant(
            api_key=config.openai_api_key,
            model=config.openai_model,
            tts_model=config.openai_tts_model,
            tts_voice=config.openai_tts_voice,
            stt_model=config.openai_stt_model,
            output_path=config.voice_output_path,
            input_device=config.voice_input_device,
            output_device=config.voice_output_device,
        )

    def start(self) -> None:
        self.flight.connect()
        self.camera.start()

        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

        follow_thread = threading.Thread(target=self._follow_loop, daemon=True)
        follow_thread.start()

        LOGGER.info("Drone app started. Type commands in the console.")
        self._command_loop()

    def stop(self) -> None:
        if self.shutdown_event.is_set():
            return

        LOGGER.info("Stopping drone app")
        self.shutdown_event.set()
        try:
            self.follow_enabled = False
            self.flight.stop_motion()
        except Exception:
            LOGGER.exception("Failed to stop motion cleanly")
        self.camera.stop()
        self.flight.close()

    def _handle_signal(self, signum, frame) -> None:
        LOGGER.info("Received signal %s", signum)
        self.stop()

    def _follow_loop(self) -> None:
        interval = 1.0 / max(self.config.follow_loop_hz, 1.0)
        while not self.shutdown_event.is_set():
            if not self.follow_enabled:
                time.sleep(interval)
                continue

            frame = self.camera.read()
            if frame is None:
                time.sleep(interval)
                continue

            detection = self.tracker.detect(frame)
            command = self.follow.update(detection)

            try:
                if command.tracking:
                    self.flight.send_body_velocity(
                        forward_ms=command.forward_ms,
                        right_ms=command.right_ms,
                        down_ms=command.down_ms,
                        yaw_rate_deg_s=command.yaw_rate_deg_s,
                    )
                else:
                    self.flight.stop_motion()
            except Exception:
                LOGGER.exception("Failed to send follow command")

            time.sleep(interval)

    def _command_loop(self) -> None:
        while not self.shutdown_event.is_set():
            try:
                raw = input("ai-drone> ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not raw:
                continue

            lowered = raw.lower()
            if lowered == "quit":
                break
            if lowered == "guided":
                self.flight.set_guided()
                print("Vehicle is in GUIDED mode.")
                continue
            if lowered.startswith("takeoff "):
                altitude_text = raw.split(maxsplit=1)[1]
                altitude_m = float(altitude_text)
                self.flight.arm_and_takeoff(altitude_m)
                print(f"Takeoff complete at {altitude_m:.1f} meters.")
                continue
            if lowered == "follow":
                self.flight.set_guided()
                self.follow_enabled = True
                self._say_if_enabled("Follow mode enabled.")
                continue
            if lowered in {"stop", "hold"}:
                self.follow_enabled = False
                self.flight.stop_motion()
                self.flight.set_loiter()
                self._say_if_enabled("Holding position.")
                continue
            if lowered == "land":
                self.follow_enabled = False
                self.flight.land()
                self._say_if_enabled("Landing now.")
                continue
            if lowered == "rtl":
                self.follow_enabled = False
                self.flight.rtl()
                self._say_if_enabled("Returning home.")
                continue
            if lowered == "status":
                print(self._status_summary())
                continue
            if lowered == "audio-devices":
                for line in self.assistant.list_audio_devices():
                    print(line)
                continue
            if lowered.startswith("say "):
                self._handle_assistant_text(raw[4:].strip())
                continue
            if lowered == "listen":
                self._handle_voice_command()
                continue

            print("Commands: guided, takeoff <m>, follow, stop, hold, land, rtl, status, audio-devices, say <text>, listen, quit")

        self.stop()

    def _handle_assistant_text(self, text: str) -> None:
        decision = self.assistant.decide(text, self._status_summary())
        print(f"assistant: {decision.spoken_reply} [{decision.action}]")
        self._execute_decision(decision.action)
        self._say_if_enabled(decision.spoken_reply)

    def _handle_voice_command(self) -> None:
        if not self.assistant.available():
            print("Assistant is unavailable. Set OPENAI_API_KEY first.")
            return
        try:
            transcript = self.assistant.record_and_transcribe(
                seconds=self.config.voice_record_seconds,
                sample_rate=self.config.voice_sample_rate,
            )
            print(f"heard: {transcript}")
            self._handle_assistant_text(transcript)
        except Exception as exc:
            LOGGER.exception("Voice command failed")
            print(f"voice error: {exc}")

    def _execute_decision(self, action: str) -> None:
        action = action.upper()
        if action == "FOLLOW_START":
            self.follow_enabled = True
        elif action == "FOLLOW_STOP":
            self.follow_enabled = False
            self.flight.stop_motion()
        elif action == "HOLD":
            self.follow_enabled = False
            self.flight.stop_motion()
            self.flight.set_loiter()
        elif action == "LAND":
            self.follow_enabled = False
            self.flight.land()
        elif action == "RTL":
            self.follow_enabled = False
            self.flight.rtl()

    def _status_summary(self) -> str:
        status = self.flight.get_status()
        return (
            f"mode={status.mode}, armed={status.armed}, armable={status.is_armable}, "
            f"altitude_m={status.altitude_m:.1f}, groundspeed_ms={status.groundspeed_ms:.1f}, "
            f"battery_voltage={status.battery_voltage}, gps_fix_type={status.gps_fix_type}, "
            f"sats_visible={status.sats_visible}, follow_enabled={self.follow_enabled}"
        )

    def _say_if_enabled(self, text: str) -> None:
        if not self.config.voice_enabled or not self.assistant.available():
            return
        try:
            self.assistant.speak(text)
        except Exception:
            LOGGER.exception("Assistant speech failed")


def main() -> None:
    config = AppConfig.load()
    app = DroneApp(config)
    app.start()


if __name__ == "__main__":
    main()
