"""Record the drives that keep the Python and browser copies of the car identical.

Run this after an intended change to the car physics, then update
``renderer/physics.js`` until ``tests/physics.test.cjs`` passes.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from racing_event.config import CarConfig
from racing_event.physics import CarState, step_car
from racing_event.track import TrackGeometry


ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = ROOT / "tests/fixtures/physics_trace.json"
TRACK_PATH = ROOT / "tests/fixtures/tracks/synthetic_oval.json"
DT = 1.0 / 30.0


def drive(start: dict[str, float], segments: list[dict[str, Any]], car: CarConfig) -> list[dict[str, float]]:
    """Return the state after each segment of constant input."""

    state, states = CarState(**start), []
    for segment in segments:
        for _ in range(segment["ticks"]):
            state = step_car(state, segment["action"], car, DT, segment["on_grass"], segment["slope"])
        states.append(asdict(state))
    return states


def record() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    car = CarConfig()
    drives = []
    for speed in (0.0, 0.5, 8.0, 20.0, 35.0, 60.0):
        start = {"x": 3.0, "y": -2.0, "heading": 0.4, "speed": speed}
        segments = [
            {
                "ticks": int(rng.integers(3, 20)),
                "action": rng.uniform(-1.2, 1.2, 2).round(3).tolist(),
                "on_grass": bool(rng.random() < 0.25),
                "slope": rng.uniform(-0.2, 0.2, 2).round(3).tolist(),
            }
            for _ in range(12)
        ]
        drives.append({"start": start, "segments": segments, "states": drive(start, segments, car)})

    track = TrackGeometry.from_file(TRACK_PATH)
    points = track.centerline[rng.integers(0, len(track.centerline), 80)] + rng.uniform(-14.0, 14.0, (80, 2))
    headings = rng.uniform(-np.pi, np.pi, 80)
    status = track.edge_status(points, headings, car.length_m, car.width_m)
    edges = [
        {"x": float(x), "y": float(y), "heading": float(heading), "on_grass": bool(grass), "off_track": bool(off), "barrier": bool(hit)}
        for (x, y), heading, grass, off, hit in zip(points, headings, *status[:3])
    ]
    hills = np.round(8.0 * np.sin(np.linspace(0.0, 4.0 * np.pi, len(track.s), endpoint=False)), 3)
    hilly = replace(track, height=hills)
    places = [
        {"x": float(x), "y": float(y), "s": float(s), "height": float(np.interp(s, [*track.s, track.length], [*hills, hills[0]])), "slope": slope.tolist()}
        for (x, y) in points
        for s, slope in [(hilly.project((x, y)).s, hilly.project((x, y)).slope)]
    ]
    return {"car": asdict(car), "dt": DT, "drives": drives, "edges": edges, "hills": hills.tolist(), "places": places}


if __name__ == "__main__":
    TRACE_PATH.write_text(json.dumps(record(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {TRACE_PATH.relative_to(ROOT)}")
