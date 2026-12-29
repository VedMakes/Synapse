"""Record one lap per house driver and circuit for the game pages to replay as ghosts.

Run it again after changing the physics, a circuit or a house driver.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_event.config import SimulationConfig
from racing_event.evaluation import evaluate_policy
from racing_event.observation import TrainingContract
from racing_event.onnx_export import write_onnx_package
from racing_event.submission import load_submission
from racing_event.track import TrackGeometry
from racing_event.vector_env import VectorizedRacingEnv
from tools.arena import CONFIG, TRACKS


ROOT = Path(__file__).resolve().parents[1]
HOUSE_DRIVERS = ROOT / "config" / "house_drivers"
LAPS = ROOT / "renderer" / "laps"
FIELDS = ("x", "y", "heading", "speed", "steer")


def record_laps(track: TrackGeometry, config: SimulationConfig, max_steps: int | None = None) -> dict[str, Any]:
    """Drive every house driver from the start line and return their paths, one frame per tick."""

    contract = TrainingContract.for_config(config, track_ids=(track.track_id,), track_hashes=(track.content_hash,))
    drivers = []
    with tempfile.TemporaryDirectory(prefix="synapse-laps-") as temporary:
        for path in sorted(HOUSE_DRIVERS.glob("*.onnx")):
            policy = load_submission(write_onnx_package(path.read_bytes(), contract, Path(temporary) / path.stem))
            frames: list[list[float]] = []
            result = evaluate_policy(
                VectorizedRacingEnv(track, config, reward=None, n_envs=1), policy, max_steps=max_steps,
                frame_sink=lambda frame: frames.append([round(frame[name], 3) for name in FIELDS]),
            )
            drivers.append({"name": path.stem, "lap_time_s": result.lap_time_s, "frames": frames})
    return {"track_hash": track.content_hash, "tick_hz": config.tick_hz, "fields": FIELDS, "drivers": drivers}


def main() -> None:
    config = SimulationConfig.from_file(CONFIG)
    LAPS.mkdir(exist_ok=True)
    for path in sorted(TRACKS.glob("*.json")):
        laps = record_laps(TrackGeometry.from_file(path), config)
        for driver in laps["drivers"]:
            if driver["lap_time_s"] is None:
                raise SystemExit(f"{driver['name']} does not finish a lap of {path.stem}")
            print(f"{path.stem} {driver['name']} {driver['lap_time_s']:.2f} s")
        (LAPS / path.name).write_text(json.dumps(laps, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
