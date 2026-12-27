"""Versioned simulation configuration.

The simulation reads one configuration object. Renderers consume replay data
and must not duplicate or reinterpret these values.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any


def _reject_json_constant(value: str) -> None:
    """Reject the non-standard ``NaN``/``Infinity`` literals that json accepts."""

    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _positive_number(name: str, value: object) -> float:
    number = _finite_number(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _non_negative_number(name: str, value: object) -> float:
    number = _finite_number(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return number


@dataclass(frozen=True)
class CarConfig:
    length_m: float = 4.8
    width_m: float = 2.0
    wheelbase_m: float = 2.8
    max_speed_mps: float = 80.0
    max_steering_rad: float = 0.55
    steering_rate_rad_s: float = 2.5
    max_accel_mps2: float = 12.0
    max_brake_mps2: float = 18.0
    drag_mps2_per_mps2: float = 0.0008
    peak_lateral_accel_mps2: float = 18.0
    downforce_mps2_per_mps2: float = 0.006
    peak_slip_rad: float = 0.12
    slide_grip_factor: float = 0.8
    runoff_grip_factor: float = 0.55
    runoff_drag_per_s: float = 0.35


@dataclass(frozen=True)
class EpisodeConfig:
    max_steps: int = 7200
    stuck_steps: int = 90
    backward_limit_m: float = 25.0
    standing_start_probability: float = 0.25


@dataclass(frozen=True)
class SensorConfig:
    ray_angles_deg: tuple[float, ...] = (0.0, -15.0, 15.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0)
    ray_max_range_m: float = 100.0
    lookahead_distances_m: tuple[float, ...] = (15.0, 40.0, 80.0, 140.0)

    MAX_RAY_COUNT = 16
    MIN_RAY_ANGLE_DEG = -90.0
    MAX_RAY_ANGLE_DEG = 90.0

    def __post_init__(self) -> None:
        angles = tuple(0.0 if float(value) == 0.0 else float(value) for value in self.ray_angles_deg)
        object.__setattr__(self, "ray_angles_deg", angles)
        if not 1 <= len(angles) <= self.MAX_RAY_COUNT:
            raise ValueError(f"ray_angles_deg must contain 1..{self.MAX_RAY_COUNT} angles")
        if any(not math.isfinite(value) for value in angles):
            raise ValueError("ray_angles_deg must contain only finite values")
        if any(value < self.MIN_RAY_ANGLE_DEG or value > self.MAX_RAY_ANGLE_DEG for value in angles):
            raise ValueError("ray_angles_deg must stay within [-90, 90] degrees")
        if len(set(angles)) != len(angles):
            raise ValueError("ray_angles_deg must not contain duplicates")
        if 0.0 not in angles:
            raise ValueError("ray_angles_deg must include one forward center ray at 0 degrees")
        ray_range = float(self.ray_max_range_m)
        object.__setattr__(self, "ray_max_range_m", ray_range)
        if not math.isfinite(ray_range) or not 1.0 <= ray_range <= 500.0:
            raise ValueError("ray_max_range_m must be finite and in [1, 500] metres")
        lookaheads = tuple(float(value) for value in self.lookahead_distances_m)
        object.__setattr__(self, "lookahead_distances_m", lookaheads)
        if not lookaheads or any(not math.isfinite(value) or value <= 0.0 for value in lookaheads):
            raise ValueError("lookahead_distances_m must contain positive finite values")

    @property
    def ray_count(self) -> int:
        return len(self.ray_angles_deg)


@dataclass(frozen=True)
class SimulationConfig:
    tick_hz: int = 30
    car: CarConfig = CarConfig()
    episode: EpisodeConfig = EpisodeConfig()
    sensors: SensorConfig = SensorConfig()

    @property
    def dt(self) -> float:
        return 1.0 / self.tick_hz

    @classmethod
    def from_file(cls, path: str | Path) -> "SimulationConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_json_constant))

    @classmethod
    def from_dict(cls, data: Any) -> "SimulationConfig":
        if not isinstance(data, dict):
            raise ValueError("simulation config must be a JSON object")
        car = CarConfig(**data.get("car", {}))
        episode = EpisodeConfig(**data.get("episode", {}))
        sensors_data = data.get("sensors", {})
        sensors = SensorConfig(
            ray_angles_deg=tuple(float(v) for v in sensors_data.get("ray_angles_deg", SensorConfig.ray_angles_deg)),
            ray_max_range_m=float(sensors_data.get("ray_max_range_m", SensorConfig.ray_max_range_m)),
            lookahead_distances_m=tuple(float(v) for v in sensors_data.get("lookahead_distances_m", SensorConfig.lookahead_distances_m)),
        )
        config = cls(tick_hz=int(data.get("tick_hz", 30)), car=car, episode=episode, sensors=sensors)
        config.validate()
        return config

    def validate(self) -> None:
        if isinstance(self.tick_hz, bool) or not isinstance(self.tick_hz, Integral) or self.tick_hz <= 0:
            raise ValueError("tick_hz must be a positive integer")

        car = self.car
        _positive_number("car.length_m", car.length_m)
        _positive_number("car.width_m", car.width_m)
        _positive_number("car.wheelbase_m", car.wheelbase_m)
        _positive_number("car.max_speed_mps", car.max_speed_mps)
        _positive_number("car.max_steering_rad", car.max_steering_rad)
        _positive_number("car.steering_rate_rad_s", car.steering_rate_rad_s)
        _positive_number("car.max_accel_mps2", car.max_accel_mps2)
        _positive_number("car.max_brake_mps2", car.max_brake_mps2)
        _non_negative_number("car.drag_mps2_per_mps2", car.drag_mps2_per_mps2)
        _positive_number("car.peak_lateral_accel_mps2", car.peak_lateral_accel_mps2)
        _non_negative_number("car.downforce_mps2_per_mps2", car.downforce_mps2_per_mps2)
        _positive_number("car.peak_slip_rad", car.peak_slip_rad)
        _non_negative_number("car.runoff_drag_per_s", car.runoff_drag_per_s)
        for name in ("slide_grip_factor", "runoff_grip_factor"):
            if _positive_number(f"car.{name}", getattr(car, name)) > 1.0:
                raise ValueError(f"{name} must be in (0, 1]")

        episode = self.episode
        for name, value in (
            ("episode.max_steps", episode.max_steps),
            ("episode.stuck_steps", episode.stuck_steps),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        _non_negative_number("episode.backward_limit_m", episode.backward_limit_m)
        standing_start_probability = _finite_number(
            "episode.standing_start_probability", episode.standing_start_probability
        )
        if not 0.0 <= standing_start_probability <= 1.0:
            raise ValueError("standing_start_probability must be in [0, 1]")

        if not self.sensors.ray_angles_deg or not self.sensors.lookahead_distances_m:
            raise ValueError("at least one sensor ray and lookahead are required")
