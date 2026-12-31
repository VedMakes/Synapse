"""Run a deterministic baseline controller and write a trajectory exchange file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from racing_event.config import CarConfig, SimulationConfig
from racing_event.driven_laps import DrivenLap, slide_angle
from racing_event.env import RacingEnv
from racing_event.physics import GRAVITY_MPS2, CarState, CarStateBatch, cornering_speed, peak_grip
from racing_event.track import TrackGeometry


def environment_hash(track: TrackGeometry, config_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(track.content_hash.encode("ascii"))
    digest.update(config_path.read_bytes())
    return digest.hexdigest()


def safe_speed(track: TrackGeometry, car: CarConfig, s: Any, margin: float) -> Any:
    """Return the fastest speed that can still slow down for every corner ahead."""

    spacing = 5.0
    ahead = np.arange(0.0, car.max_speed_mps**2 / (margin * car.max_brake_mps2), spacing)
    places = np.asarray(s)[..., None] + ahead
    corner_speed = cornering_speed(car, track.curvature_at_s(places), margin)
    # Climbs help the brakes and descents work against them.
    braking = margin * car.max_brake_mps2 + GRAVITY_MPS2 * track.grade_at_s(places)
    shed = 2.0 * spacing * (np.cumsum(braking, axis=-1) - braking)
    return np.sqrt(np.min(corner_speed**2 + shed, axis=-1))


def scripted_action(
    track: TrackGeometry, car: CarConfig, state: CarState | CarStateBatch, margin: float = 0.7
) -> np.ndarray:
    """Follow the centerline, braking in time for the corners ahead.

    ``state`` is one car or a batch, giving one action or one row per car.
    ``margin`` is the share of the car's grip and brakes to use: higher is faster.
    """

    projection = track.project(np.stack((state.x, state.y), axis=-1))
    curvature = track.curvature_at_s(projection.s + np.maximum(5.0, state.speed * 0.3))
    steering = (np.arctan(car.wheelbase_m * curvature) + slide_angle(state)) / car.max_steering_rad
    steering -= 0.9 * np.clip(projection.lateral_offset / 8.0, -1.0, 1.0)
    steering -= 0.8 * track.observation_heading_error(state.heading, projection)
    pedal = 0.5 * (safe_speed(track, car, projection.s, margin) - state.speed)
    limit = _pedal_limit(car, state)
    return np.clip(np.stack((steering, np.clip(pedal, -limit, limit)), axis=-1), -1.0, 1.0)


def _pedal_limit(car: CarConfig, state: CarState | CarStateBatch) -> Any:
    """Tyres share their grip between turning and pushing, so ease off the pedals in corners."""

    turning = np.minimum(1.0, np.abs(state.speed * state.yaw_rate) / peak_grip(car, state.speed))
    return np.sqrt(1.0 - turning**2)


def follow_lap(
    track: TrackGeometry, car: CarConfig, state: CarState | CarStateBatch, lap: DrivenLap, margin: float = 0.7
) -> np.ndarray:
    """Do what the player did here in ``lap``, steering back to their line and speed when away from it."""

    projection = track.project(np.stack((state.x, state.y), axis=-1))
    driven = lap.at(projection.s)
    steering = driven.steering + (slide_angle(state) - driven.slide_angle) / car.max_steering_rad
    steering -= 0.9 * np.clip((projection.lateral_offset - driven.lateral_offset) / 8.0, -1.0, 1.0)
    steering -= 0.8 * (track.observation_heading_error(state.heading, projection) - driven.heading_error)
    # The lap began from a standstill, but a car on its next lap arrives there at full speed.
    flying = np.minimum(lap.speed[-1], safe_speed(track, car, projection.s, margin))
    launch = (projection.s < lap.s[np.argmax(lap.speed)]) & (driven.speed < flying)
    pedal = np.where(launch, 0.5 * (flying - state.speed), driven.pedal + 0.5 * (driven.speed - state.speed))
    # On the player's own line and speed their pedal is right; elsewhere the tyres need grip to turn back.
    limit = np.maximum(_pedal_limit(car, state), np.abs(driven.pedal))
    return np.clip(np.stack((steering, np.clip(pedal, -limit, limit)), axis=-1), -1.0, 1.0)


def run(track_path: Path, config_path: Path, steps: int, participant_id: str) -> dict[str, object]:
    track = TrackGeometry.from_file(track_path)
    config = SimulationConfig.from_file(config_path)
    env = RacingEnv(track, config)
    env.reset(seed=0, spawn_s=track.start_line_s, lateral_offset=0.0, initial_speed=0.0, heading_error=0.0)
    frames: list[dict[str, object]] = []
    status = "dnf_timeout"
    lap_time_s: float | None = None
    for tick in range(steps):
        action = scripted_action(track, config.car, env.state)
        _, _, terminated, truncated, info = env.step(action)
        state = info["state"]
        assert isinstance(state, dict)
        frames.append(
            {
                "tick": tick,
                "x": state["x"],
                "y": state["y"],
                "heading": state["heading"],
                "speed": state["speed"],
                "steer": state["steer"],
                "throttle_brake": float(action[1]),
                "yaw_rate": state["yaw_rate"],
                "off_track": bool(info["off_track"]),
                "events": list(info["events"]),
            }
        )
        if terminated or truncated:
            if info["lap_complete"]:
                status = "finished"
                lap_time_s = (tick + 1) * config.dt
            elif info["crash"]:
                status = "dnf_crash"
            elif env.stuck_ticks >= config.episode.stuck_steps:
                status = "dnf_stuck"
            break
    return {
        "schema_version": "1.0",
        "env_hash": environment_hash(track, config_path),
        "track_id": track.track_id,
        "track_hash": track.content_hash,
        "tick_hz": config.tick_hz,
        "participant_id": participant_id,
        "result": {"status": status, "lap_time_s": lap_time_s},
        "frames": frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=Path("tracks/train/monaco.json"))
    parser.add_argument("--config", type=Path, default=Path("config/simulation.json"))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--participant-id", default="scripted_smoke_test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    result = run(args.track, args.config, args.steps, args.participant_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(result['frames'])} frames, {result['result']['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
