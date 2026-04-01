from __future__ import annotations

import logging
import threading
import time

import cv2


LOGGER = logging.getLogger(__name__)


class CameraStream:
    def __init__(self, camera_index: int, width: int, height: int, fps: int) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.capture = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._thread = None

    def start(self) -> None:
        self.capture = cv2.VideoCapture(self.camera_index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture.set(cv2.CAP_PROP_FPS, self.fps)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")

        self._running.set()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        LOGGER.info("Camera stream started")

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        LOGGER.info("Camera stream stopped")

    def _reader_loop(self) -> None:
        sleep_s = 1.0 / max(self.fps, 1)
        while self._running.is_set():
            ok, frame = self.capture.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                LOGGER.warning("Camera frame read failed")
                time.sleep(0.2)
                continue
            time.sleep(sleep_s * 0.25)
