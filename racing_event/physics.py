"""Deterministic car model shared by every environment, race and driver.

``renderer/physics.js`` is a copy for cars driven in the browser. Change both
together: ``tests/physics.test.cjs`` checks that they agree.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any

import numpy as np

from .config import CarConfig


@dataclass
class CarState:
    x: float
    y: float
    heading: float
    speed: float = 0.0
    lateral_velocity: float = 0.0
    yaw_rate: float = 0.0
    steering_angle: float = 0.0
    previous_steering_command: float = 0.0
    previous_longitudinal_command: float = 0.0

    @property
    def longitudinal_velocity(self) -> float:
        """Forward velocity exposed by the non-reversing v1 model.

        ``speed`` is retained as the public state name used by the first
        slice.  The current model has no reverse gear or independent body-
        frame longitudinal state, so the signed forward velocity is equal to
        speed.  Giving it an explicit name keeps the observation contract
        honest without inventing an unmodelled quantity.
        """

        return self.speed

    def copy(self) -> "CarState":
        return CarState(**self.__dict__)

    @property
    def fields(self) -> tuple[float, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))


@dataclass
class CarStateBatch:
    """Structure-of-arrays vehicle state for in-process vector stepping."""

    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    lateral_velocity: np.ndarray
    yaw_rate: np.ndarray
    steering_angle: np.ndarray
    previous_steering_command: np.ndarray
    previous_longitudinal_command: np.ndarray

    def __post_init__(self) -> None:
        arrays = (
            self.x,
            self.y,
            self.heading,
            self.speed,
            self.lateral_velocity,
            self.yaw_rate,
            self.steering_angle,
            self.previous_steering_command,
            self.previous_longitudinal_command,
        )
        if not arrays or any(np.asarray(value).ndim != 1 for value in arrays):
            raise ValueError("batched car state fields must be one-dimensional arrays")
        if any(len(value) != len(self.x) for value in arrays):
            raise ValueError("batched car state fields must have equal length")
        if any(not np.all(np.isfinite(value)) for value in arrays):
            raise ValueError("batched car state fields must be finite")

    def copy(self) -> "CarStateBatch":
        return CarStateBatch(*(np.asarray(value, dtype=np.float64).copy() for value in self.fields))

    @property
    def fields(self) -> tuple[np.ndarray, ...]:
        return (
            self.x,
            self.y,
            self.heading,
            self.speed,
            self.lateral_velocity,
            self.yaw_rate,
            self.steering_angle,
            self.previous_steering_command,
            self.previous_longitudinal_command,
        )

    @property
    def size(self) -> int:
        return len(self.x)

    @property
    def longitudinal_velocity(self) -> np.ndarray:
        return self.speed

    def item(self, index: int) -> CarState:
        return CarState(*(float(value[index]) for value in self.fields))


MAX_SUBSTEP_S = 1.0 / 240.0  # Tyres react too fast to integrate at the tick rate.
MIN_SLIP_SPEED_MPS = 3.0  # Slip angles are undefined at rest, so measure them against at least this.
TRACTION_SHARE = 0.8  # Share of an axle's grip that drive or brakes may use; the rest still steers.
FRONT_GRIP_SHARE = 0.47  # Slightly under half, so the car runs wide before it spins.
FRONT_BRAKE_SHARE = 0.55
GRAVITY_MPS2 = 9.81
YAW_DAMPING_PER_S = 1.3  # Makes slides build slowly enough to catch, and lets a spin die out.


def peak_grip(config: CarConfig, speed: Any) -> Any:
    """Return the most acceleration the tyres can give, which downforce raises with speed."""

    return config.peak_lateral_accel_mps2 + config.downforce_mps2_per_mps2 * np.square(speed)


def cornering_speed(config: CarConfig, curvature: Any, margin: float = 1.0) -> Any:
    """Return the fastest speed that holds ``curvature`` on ``margin`` of the grip."""

    needed = np.abs(curvature) - margin * config.downforce_mps2_per_mps2
    unlimited = margin * config.peak_lateral_accel_mps2 / config.max_speed_mps**2
    return np.sqrt(margin * config.peak_lateral_accel_mps2 / np.maximum(needed, unlimited))


def step_car(
    state: CarState | CarStateBatch,
    action: Any,
    config: CarConfig,
    dt: float,
    off_track: Any = False,
    slope: Any = (0.0, 0.0),
) -> CarState | CarStateBatch:
    """Advance one car, or a batch with one action row per car, by one tick.

    A two-axle car: each axle's tyres push sideways in proportion to how far
    they slip, up to a peak, and give less beyond it. Drive goes to the rear
    axle, so power can swing the tail out. Forward speed never reverses.
    ``slope`` is the climb of the ground per metre along x and y; gravity pulls
    the car down it.
    """

    action = np.asarray(action, dtype=np.float64)
    if action.shape != (*np.shape(state.x), 2):
        raise ValueError("action must contain steering and throttle/brake for each car")
    if not np.all(np.isfinite(action)):
        raise ValueError("action must contain only finite values")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")

    x, y, heading, forward, sideways, yaw_rate, steering, _, _ = state.fields
    steering_command, pedal = np.clip(action[..., 0], -1.0, 1.0), np.clip(action[..., 1], -1.0, 1.0)
    throttle, brake = np.maximum(0.0, pedal), np.maximum(0.0, -pedal)
    surface_grip = np.where(off_track, config.runoff_grip_factor, 1.0)
    surface_drag = np.where(off_track, config.runoff_drag_per_s, 0.0)
    slope = np.asarray(slope, dtype=np.float64)
    pull = -GRAVITY_MPS2 / np.sqrt(1.0 + np.sum(slope**2, axis=-1))
    pull_x, pull_y = pull * slope[..., 0], pull * slope[..., 1]
    axle = 0.5 * config.wheelbase_m
    # This curve peaks at peak_slip_rad and settles at slide_grip_factor.
    curve = 2.0 - 2.0 / math.pi * math.asin(config.slide_grip_factor)
    stiffness = math.tan(0.5 * math.pi / curve) / config.peak_slip_rad

    steps = math.ceil(dt / MAX_SUBSTEP_S - 1.0e-9)
    h = dt / steps
    for _ in range(steps):
        turn = config.steering_rate_rad_s * h
        steering = steering + np.clip(steering_command * config.max_steering_rad - steering, -turn, turn)

        grip = surface_grip * peak_grip(config, forward)
        front_grip, rear_grip = FRONT_GRIP_SHARE * grip, (1.0 - FRONT_GRIP_SHARE) * grip
        rolling = np.minimum(1.0, forward)  # Brakes hold a stopped car instead of pushing it.
        drive = throttle * config.max_accel_mps2 * np.maximum(0.0, 1.0 - forward / config.max_speed_mps)
        braking = brake * config.max_brake_mps2 * rolling
        front_push = -np.minimum(FRONT_BRAKE_SHARE * braking, TRACTION_SHARE * front_grip)
        rear_push = np.clip(
            drive - (1.0 - FRONT_BRAKE_SHARE) * braking, -TRACTION_SHARE * rear_grip, TRACTION_SHARE * rear_grip
        )

        slip_speed = np.maximum(forward, MIN_SLIP_SPEED_MPS)
        front_slip = np.arctan((sideways + axle * yaw_rate - forward * np.tan(steering)) / slip_speed)
        rear_slip = np.arctan((sideways - axle * yaw_rate) / slip_speed)
        front_side = -np.sqrt(front_grip**2 - front_push**2) * np.sin(curve * np.arctan(stiffness * front_slip))
        rear_side = -np.sqrt(rear_grip**2 - rear_push**2) * np.sin(curve * np.arctan(stiffness * rear_slip))

        cos, sin = np.cos(steering), np.sin(steering)
        pull_forward = pull_x * np.cos(heading) + pull_y * np.sin(heading)
        pull_sideways = pull_y * np.cos(heading) - pull_x * np.sin(heading)
        resistance = config.drag_mps2_per_mps2 * forward + surface_drag
        forward_accel = (
            front_push * cos - front_side * sin + rear_push - resistance * forward + sideways * yaw_rate + pull_forward
        )
        front_across = front_push * sin + front_side * cos
        sideways_accel = front_across + rear_side - surface_drag * sideways - forward * yaw_rate + pull_sideways
        yaw_accel = (front_across - rear_side) / axle - YAW_DAMPING_PER_S * yaw_rate

        forward = np.clip(forward + forward_accel * h, 0.0, config.max_speed_mps)
        sideways = sideways + sideways_accel * h
        yaw_rate = yaw_rate + yaw_accel * h
        heading = heading + yaw_rate * h
        x = x + (forward * np.cos(heading) - sideways * np.sin(heading)) * h
        y = y + (forward * np.sin(heading) + sideways * np.cos(heading)) * h

    updated = (x, y, heading, forward, sideways, yaw_rate, steering, steering_command, pedal)
    if isinstance(state, CarState):
        return CarState(*map(float, updated))
    return CarStateBatch(*updated)
