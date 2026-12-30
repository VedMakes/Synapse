"""Raw reward signals. The environment exposes these before weighting."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import CarConfig
from .physics import cornering_speed


def compute_signals(
    *,
    track_length: Any,
    car: CarConfig,
    dt: float,
    delta_s: Any,
    speed: Any,
    previous_steering_command: Any,
    steering_command: Any,
    curvature_ahead: Any,
    off_track: Any,
    crash: Any,
    stuck: Any,
    lap_complete: Any,
    checkpoint: Any,
) -> dict[str, Any]:
    """Compute the signals of one transition, or of a batch given as arrays."""

    v_lo = 5.0
    v_hi = min(car.max_speed_mps, 55.0)
    signals = {
        "progress": delta_s / track_length,
        "speed": np.clip((speed - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0) * dt,
        "curvature_matched_speed": -np.abs(speed - cornering_speed(car, curvature_ahead)) / car.max_speed_mps * dt,
        "off_track": np.multiply(off_track, dt),
        "crash": crash,
        "stuck": stuck,
        "lap_complete": lap_complete,
        "checkpoint": checkpoint,
        "time": np.full(np.shape(speed), dt),
        "steer_smoothness": np.abs(steering_command - previous_steering_command) * (speed / car.max_speed_mps),
    }
    return {name: np.asarray(value, dtype=np.float64)[()] for name, value in signals.items()}
