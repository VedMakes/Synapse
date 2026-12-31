"""Laps a player drove and saved, checked and turned into teachers for a model."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from .config import SimulationConfig
from .physics import CarState, CarStateBatch, step_car
from .track import TrackGeometry

FIELDS = ("x", "y", "heading", "speed", "lateral_velocity", "yaw_rate", "steering_angle", "steering", "pedal")
MAX_LAP_BYTES = 4 * 1024 * 1024
MAX_LAP_S = 600.0
_NAME = re.compile(r"(?P<track>[\w-]+)_(?P<ms>\d+)_(?P<driven>\d{8}T\d{6})\.json", re.ASCII)
# The browser and Python work out each tick alike, up to rounding.
_TOLERANCE = 1.0e-6


class LapError(ValueError):
    """A recording that cannot teach, with the reason to show the player."""


def slide_angle(state: CarState | CarStateBatch) -> Any:
    """Return the angle between where the car points and where it goes."""

    return np.arctan2(state.lateral_velocity, np.maximum(state.speed, 1.0))


@dataclass(frozen=True)
class DrivenLap:
    """What the player did at every point ``s`` along one clean lap."""

    track_id: str
    seconds: float
    s: np.ndarray
    lateral_offset: np.ndarray
    heading_error: np.ndarray
    slide_angle: np.ndarray
    speed: np.ndarray
    steering: np.ndarray
    pedal: np.ndarray

    @classmethod
    def from_recording(cls, data: Any, config: SimulationConfig, tracks: Iterable[TrackGeometry]) -> "DrivenLap":
        """Check a recording by driving it again, and return its lap."""

        track, samples = _read(data, config, tracks)
        car = config.car
        states = CarStateBatch(*samples[:, :7].T, *np.zeros((2, len(samples))))
        actions = samples[:, 7:]
        position = samples[:, :2]
        projection = track.project(position)
        edges = track.edge_status(position, states.heading, car.length_m, car.width_m)
        after = step_car(states, actions, car, config.dt, edges.on_grass, projection.slope)
        driven = np.stack(after.fields[:7], axis=-1)
        end = driven[-1:]
        if edges.barrier_contact.any() or track.edge_status(end[:, :2], end[:, 2], car.length_m, car.width_m).barrier_contact.any():
            raise LapError("the car hit a wall, and only laps without a crash can teach")
        if np.max(np.abs(driven[:-1] - samples[1:, :7]), initial=0.0) > _TOLERANCE:
            raise LapError("the recording does not match how the car drives")

        half = 0.5 * track.length
        s = np.append(projection.s, track.project(end[:, :2]).s)
        start = (s[0] + half) % track.length - half
        progress = start + np.append(0.0, np.cumsum((np.diff(s) + half) % track.length - half))
        # A car that passes the line at speed is first seen up to a tick later.
        if abs(start) > 1.0 + states.speed[0] * config.dt or progress[-1] < track.length - 1.0:
            raise LapError("the recording is not a full lap from the start line")
        # Keep the places where the car got further than ever before, so each has one answer.
        best = np.maximum.accumulate(progress[:-1])
        ahead = np.flatnonzero(np.append(True, best[1:] > best[:-1]))
        columns = (
            projection.lateral_offset, track.observation_heading_error(states.heading, projection),
            slide_angle(states), states.speed, actions[:, 0], actions[:, 1],
        )
        return cls(track.track_id, len(samples) * config.dt, progress[ahead], *(column[ahead] for column in columns))

    def at(self, s: Any) -> "DrivenLap":
        """Return what the player did at the places ``s``."""

        answers = (np.interp(s, self.s, values) for values in (
            self.lateral_offset, self.heading_error, self.slide_angle, self.speed, self.steering, self.pedal
        ))
        return DrivenLap(self.track_id, self.seconds, s, *answers)


def _read(data: Any, config: SimulationConfig, tracks: Iterable[TrackGeometry]) -> tuple[TrackGeometry, np.ndarray]:
    """Return the track and the samples of a recording from outside."""

    if not isinstance(data, Mapping) or data.get("fields") != list(FIELDS):
        raise LapError("this is not a lap recording")
    if data.get("tick_hz") != config.tick_hz or data.get("car") != asdict(config.car):
        raise LapError("the lap was driven with other car settings")
    runs = data.get("runs")
    if not isinstance(runs, list) or len(runs) != 1 or not isinstance(runs[0], Mapping):
        raise LapError("a recording must hold exactly one lap")
    if runs[0].get("crashed") is not False:
        raise LapError("the car hit a wall, and only laps without a crash can teach")
    track = next((track for track in tracks if track.content_hash == runs[0].get("track_hash")), None)
    if track is None:
        raise LapError("the lap was driven on a track, or a version of one, that is not here")
    try:
        samples = np.array(runs[0].get("samples"), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise LapError("the lap holds something other than numbers") from None
    if samples.ndim != 2 or samples.shape[1] != len(FIELDS) or not 2 <= len(samples) <= MAX_LAP_S * config.tick_hz:
        raise LapError("the lap is empty, too long or incomplete")
    if not np.all(np.isfinite(samples)) or np.max(np.abs(samples)) > 1.0e6 or np.max(np.abs(samples[:, 7:])) > 1.0:
        raise LapError("the lap holds impossible numbers")
    return track, samples


def load_lap(path: Path, config: SimulationConfig, tracks: Iterable[TrackGeometry]) -> DrivenLap:
    """Read and check a saved lap."""

    if path.stat().st_size > MAX_LAP_BYTES:
        raise LapError("the lap file is too large")
    return _parse(path.read_bytes(), config, tracks)


def _parse(recording: bytes, config: SimulationConfig, tracks: Iterable[TrackGeometry]) -> DrivenLap:
    try:
        data = json.loads(recording)
    except (ValueError, RecursionError):
        raise LapError("this is not a lap recording") from None
    return DrivenLap.from_recording(data, config, tracks)


def save_lap(recording: bytes, directory: Path, config: SimulationConfig, tracks: Iterable[TrackGeometry]) -> Path:
    """Check a recording and keep it, named by its track, time and date."""

    lap = _parse(recording, config, tracks)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{lap.track_id}_{round(lap.seconds * 1000)}_{datetime.now():%Y%m%dT%H%M%S}.json"
    partial = path.with_suffix(".part")
    partial.write_bytes(recording)
    partial.replace(path)
    return path


def saved_laps(directory: Path) -> list[dict[str, Any]]:
    """List the saved laps, the fastest of each track first."""

    names = (_NAME.fullmatch(path.name) for path in directory.glob("*.json") if path.is_file())
    laps = [
        {"name": name.string, "track": name["track"], "lap_time_s": int(name["ms"]) / 1000, "driven": name["driven"]}
        for name in names if name
    ]
    return sorted(laps, key=lambda lap: (lap["track"], lap["lap_time_s"]))
