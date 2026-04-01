from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass

from dronekit import VehicleMode, connect
from pymavlink import mavutil


LOGGER = logging.getLogger(__name__)


@dataclass
class DroneStatus:
    mode: str
    armed: bool
    is_armable: bool
    altitude_m: float
    groundspeed_ms: float
    battery_voltage: float | None
    gps_fix_type: int | None
    sats_visible: int | None


class FlightController:
    def __init__(self, connection_string: str, baud: int, ready_timeout: int) -> None:
        self.connection_string = connection_string
        self.baud = baud
        self.ready_timeout = ready_timeout
        self.vehicle = None
        self._lock = threading.RLock()

    def connect(self) -> None:
        LOGGER.info("Connecting to vehicle on %s", self.connection_string)
        self.vehicle = connect(
            self.connection_string,
            baud=self.baud,
            wait_ready=True,
            timeout=self.ready_timeout,
        )
        LOGGER.info("Vehicle connected")

    def ensure_connected(self) -> None:
        if self.vehicle is None:
            raise RuntimeError("Vehicle is not connected")

    def set_guided(self) -> None:
        self.ensure_connected()
        with self._lock:
            self.vehicle.mode = VehicleMode("GUIDED")
        self._wait_for_mode("GUIDED")

    def set_loiter(self) -> None:
        self.ensure_connected()
        with self._lock:
            self.vehicle.mode = VehicleMode("LOITER")
        self._wait_for_mode("LOITER")

    def rtl(self) -> None:
        self.ensure_connected()
        with self._lock:
            self.vehicle.mode = VehicleMode("RTL")

    def land(self) -> None:
        self.ensure_connected()
        with self._lock:
            self.vehicle.mode = VehicleMode("LAND")

    def arm_and_takeoff(self, target_altitude_m: float) -> None:
        self.ensure_connected()
        if target_altitude_m <= 0:
            raise ValueError("target_altitude_m must be positive")

        LOGGER.info("Waiting for vehicle to become armable")
        while not self.vehicle.is_armable:
            time.sleep(1.0)

        self.set_guided()

        LOGGER.info("Arming motors")
        with self._lock:
            self.vehicle.armed = True

        while not self.vehicle.armed:
            time.sleep(0.5)

        LOGGER.info("Taking off to %.1f meters", target_altitude_m)
        with self._lock:
            self.vehicle.simple_takeoff(target_altitude_m)

        while True:
            altitude = self.altitude_m
            if altitude >= target_altitude_m * 0.95:
                LOGGER.info("Reached takeoff altitude %.2f", altitude)
                break
            time.sleep(0.5)

    @property
    def altitude_m(self) -> float:
        self.ensure_connected()
        frame = self.vehicle.location.global_relative_frame
        return float(frame.alt or 0.0)

    def stop_motion(self) -> None:
        self.send_body_velocity(0.0, 0.0, 0.0, 0.0)

    def send_body_velocity(
        self,
        forward_ms: float,
        right_ms: float,
        down_ms: float,
        yaw_rate_deg_s: float = 0.0,
    ) -> None:
        self.ensure_connected()
        with self._lock:
            msg = self.vehicle.message_factory.set_position_target_local_ned_encode(
                0,
                0,
                0,
                mavutil.mavlink.MAV_FRAME_BODY_NED,
                0b0000011111000111,
                0,
                0,
                0,
                forward_ms,
                right_ms,
                down_ms,
                0,
                0,
                0,
                0,
                math.radians(yaw_rate_deg_s),
            )
            self.vehicle.send_mavlink(msg)
            self.vehicle.flush()

    def get_status(self) -> DroneStatus:
        self.ensure_connected()
        battery = getattr(self.vehicle, "battery", None)
        gps = getattr(self.vehicle, "gps_0", None)
        return DroneStatus(
            mode=self.vehicle.mode.name,
            armed=bool(self.vehicle.armed),
            is_armable=bool(self.vehicle.is_armable),
            altitude_m=self.altitude_m,
            groundspeed_ms=float(self.vehicle.groundspeed or 0.0),
            battery_voltage=getattr(battery, "voltage", None),
            gps_fix_type=getattr(gps, "fix_type", None),
            sats_visible=getattr(gps, "satellites_visible", None),
        )

    def close(self) -> None:
        if self.vehicle is not None:
            try:
                self.stop_motion()
            except Exception:
                LOGGER.exception("Failed to send stop before close")
            self.vehicle.close()
            self.vehicle = None

    def _wait_for_mode(self, mode_name: str, timeout_s: float = 10.0) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.vehicle.mode.name == mode_name:
                return
            time.sleep(0.2)
        raise TimeoutError(f"Vehicle did not enter {mode_name} mode")
