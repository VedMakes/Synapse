"""Offer this computer to an arena server as the simulator for its races."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from .arena import MAX_MESSAGE_BYTES, write_package
from .config import SimulationConfig
from .live_protocol import encode_live_message
from .live_race import LiveRaceOptions, run_live_onnx_race
from .race import MAX_ENTRANTS, RaceEntrant
from .track import TrackGeometry
from .trajectory import engine_code_hash
from .vector_env import VectorizedRacingEnv


# Viewers play the stream a few seconds late, so a slow decision delays the
# stream slightly instead of costing a car its race.
HOST_OPTIONS = LiveRaceOptions(policy_budget_ms=500, late_policy="trusted_live")


def measure_step_ms(track: TrackGeometry, config: SimulationConfig, seconds: float = 1.0) -> float:
    """Return the 95th-percentile time of a full-grid simulation step."""

    env = VectorizedRacingEnv(track, config, reward=None, n_envs=MAX_ENTRANTS)
    env.reset(evaluation=True)
    actions = np.zeros((MAX_ENTRANTS, 2))
    samples: list[float] = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        started = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(actions)
        samples.append((time.perf_counter() - started) * 1000.0)
        if np.any(terminated | truncated):
            env.reset(evaluation=True)
    return float(np.percentile(samples, 95))


class _SocketPublisher:
    """Send a live race over an existing connection."""

    def __init__(self, socket: Any):
        self.socket = socket

    def start(self, hello: dict[str, Any]) -> str:
        self.publish_state(hello)
        return "arena"

    def publish_state(self, message: dict[str, Any]) -> None:
        self.socket.send(encode_live_message(message))

    publish_end = publish_state


def run_race(socket: Any, job: dict[str, Any], *, isolate: bool) -> None:
    with tempfile.TemporaryDirectory(prefix="synapse-arena-") as directory:
        root = Path(directory)
        (root / "track.json").write_text(json.dumps(job["track"]), encoding="utf-8")
        entrants = []
        for index, entrant in enumerate(job["entrants"]):
            artifact = root / f"entrant-{index}"
            write_package(entrant["package"], artifact)
            entrants.append(RaceEntrant(entrant["id"], artifact, entrant["name"]))
        run_live_onnx_race(
            entrants,
            TrackGeometry.from_file(root / "track.json"),
            SimulationConfig.from_dict(job["config"]),
            publisher=_SocketPublisher(socket),
            options=HOST_OPTIONS,
            isolate=isolate,
        )


def host_races(url: str, *, step_ms: float, room: str | None = None, isolate: bool = True, log: Any = print) -> None:
    """Serve races for ``url`` until the connection closes."""

    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    try:
        with connect(url, max_size=MAX_ENTRANTS * MAX_MESSAGE_BYTES) as socket:
            socket.send(json.dumps({"type": "host", "engine": engine_code_hash(), "step_ms": step_ms, "room": room}))
            for raw in socket:
                message = json.loads(raw)
                if message["type"] == "error":
                    raise RuntimeError(message["message"])
                if message["type"] == "hosting":
                    log(f"Hosting for {'room ' + room if room else 'any room'} at {url} ({step_ms:.1f} ms per step)")
                elif message["type"] == "race":
                    log("Racing " + ", ".join(entrant["name"] for entrant in message["entrants"]))
                    try:
                        run_race(socket, message, isolate=isolate)
                    except ConnectionClosed:
                        raise
                    except Exception as exc:  # One bad model or worker must not end hosting.
                        log(f"Race failed: {exc}")
                        socket.send(json.dumps({"type": "failed", "message": str(exc)}))
    except ConnectionClosed as exc:
        raise ConnectionError("the arena server closed the connection") from exc


__all__ = ["host_races", "measure_step_ms", "run_race"]
