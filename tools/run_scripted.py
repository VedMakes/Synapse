"""Run a deterministic baseline controller and write a trajectory exchange file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.env import RacingEnv
from racing_event.physics import cornering_speed, peak_grip
from racing_event.track import TrackGeometry


def environment_hash(track: TrackGeometry, config_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(track.content_hash.encode("ascii"))
    digest.update(config_path.read_bytes())
    return digest.hexdigest()


def safe_speed(env: RacingEnv, s: float, margin: float) -> float:
    """Return the fastest speed that can still slow down for every corner ahead."""

    car = env.config.car
    braking = margin * car.max_brake_mps2
    ahead = np.arange(0.0, env.state.speed**2 / (2.0 * braking) + 10.0, 5.0)
    corner_speed = cornering_speed(car, env.track.curvature_at_s(s + ahead), margin)
    return float(np.sqrt(np.min(corner_speed**2 + 2.0 * braking * ahead)))


def scripted_action(env: RacingEnv, margin: float = 0.7) -> np.ndarray:
    """Follow the centerline, braking in time for the corners ahead.

    ``margin`` is the share of the car's grip and brakes to use: higher is faster.
    """

    car, state = env.config.car, env.state
    projection = env.track.project(np.array([state.x, state.y], dtype=np.float64))
    curvature = env.track.curvature_at_s(projection.s + max(5.0, state.speed * 0.3))
    slide_angle = np.arctan2(state.lateral_velocity, max(state.speed, 1.0))
    steering = (np.arctan(car.wheelbase_m * curvature) + slide_angle) / car.max_steering_rad
    steering -= 0.9 * np.clip(projection.lateral_offset / 8.0, -1.0, 1.0)
    steering -= 0.8 * env.track.observation_heading_error(state.heading, projection)
    # Tyres share their grip between turning and pushing, so ease off the pedals in corners.
    turning = min(1.0, abs(state.speed * state.yaw_rate) / peak_grip(car, state.speed))
    pedal_limit = np.sqrt(1.0 - turning**2)
    pedal = np.clip(0.5 * (safe_speed(env, projection.s, margin) - state.speed), -pedal_limit, pedal_limit)
    return np.clip(np.asarray([steering, pedal], dtype=np.float64), -1.0, 1.0)


def run(track_path: Path, config_path: Path, steps: int, participant_id: str) -> dict[str, object]:
    track = TrackGeometry.from_file(track_path)
    config = SimulationConfig.from_file(config_path)
    env = RacingEnv(track, config)
    env.reset(seed=0, spawn_s=track.start_line_s, lateral_offset=0.0, initial_speed=0.0, heading_error=0.0)
    frames: list[dict[str, object]] = []
    status = "dnf_timeout"
    lap_time_s: float | None = None
    for tick in range(steps):
        action = scripted_action(env)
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
