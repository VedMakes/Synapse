"""Run the online arena: ``serve`` the rooms and game page, or ``host`` races."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from racing_event.arena import ARENA_PATH, Arena, Package, read_package, serve_arena
from racing_event.arena_host import host_races, measure_step_ms
from racing_event.config import SimulationConfig
from racing_event.observation import TrainingContract, build_observation_schema
from racing_event.track import TrackGeometry
from tools.export_onnx import export_layers


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "simulation.json"
TRACKS = ROOT / "tracks" / "train"
HOUSE_DRIVERS = ROOT / "config" / "house_drivers.json"
WORKER_IMAGE = "synapse-evaluator:v1"


def house_layers(driver: dict[str, dict[str, float]], fields: tuple[str, ...]) -> list[tuple]:
    """Turn a driver's named gains into dense layers.

    Each action is ``tanh(bias + sum(gain * input))``, where an input is an
    observation field or its magnitude, written ``|field|``.
    """

    size = len(fields)
    linear, magnitude = np.zeros((2, size)), np.zeros((2, size))
    bias = np.zeros(2)
    for row, action in enumerate(("steering", "throttle_brake")):
        for name, gain in driver[action].items():
            if name == "bias":
                bias[row] = gain
            elif name.startswith("|"):
                magnitude[row, fields.index(name.strip("|"))] = gain
            else:
                linear[row, fields.index(name)] = gain
    # relu(x) - relu(-x) is x and relu(x) + relu(-x) is |x|.
    split = np.concatenate((np.eye(size), -np.eye(size)))
    mix = np.concatenate((linear + magnitude, magnitude - linear), axis=1)
    return [
        (split.astype(np.float32), np.zeros(2 * size, dtype=np.float32), "relu"),
        (mix.astype(np.float32), bias.astype(np.float32), "tanh"),
    ]


def build_house_packages(path: Path, config: SimulationConfig, tracks: list[TrackGeometry]) -> dict[str, Package]:
    """Export the house drivers for the current engine, so they never go stale."""

    contract = TrainingContract.for_config(
        config,
        track_ids=tuple(track.track_id for track in tracks),
        track_hashes=tuple(track.content_hash for track in tracks),
    )
    fields = build_observation_schema(config).names
    packages = {}
    with tempfile.TemporaryDirectory(prefix="synapse-house-") as directory:
        for index, (name, driver) in enumerate(json.loads(path.read_text(encoding="utf-8")).items()):
            packages[name] = read_package(
                export_layers(house_layers(driver, fields), contract, Path(directory) / str(index))
            )
    return packages


def serve(args: argparse.Namespace) -> None:
    config = SimulationConfig.from_file(args.config)
    paths = sorted(args.tracks.glob("*.json"))
    house = build_house_packages(args.house, config, [TrackGeometry.from_file(path) for path in paths])
    arena = Arena(
        {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths},
        json.loads(args.config.read_text(encoding="utf-8")),
        house,
    )

    def ready(port: int) -> None:
        print(f"Arena open at http://localhost:{port}", flush=True)
        print(f"Offer a race computer with: python tools/arena.py host --url ws://<address>:{port}{ARENA_PATH}", flush=True)

    asyncio.run(serve_arena(
        arena, web_root=ROOT / "renderer", index="arena.html", host=args.bind, port=args.port, ready=ready,
    ))


def host(args: argparse.Namespace) -> None:
    if not args.trust_models:
        found = shutil.which("docker") and subprocess.run(
            ["docker", "image", "inspect", WORKER_IMAGE], capture_output=True, check=False,
        ).returncode == 0
        if not found:
            raise ValueError(
                f"players' models run inside the Docker image {WORKER_IMAGE}, which is not available. Build it with\n"
                f"  docker build -t {WORKER_IMAGE} .\n"
                "or pass --trust-models if you know everyone who can join"
            )
    config = SimulationConfig.from_file(args.config)
    track = TrackGeometry.from_file(next(iter(sorted(args.tracks.glob("*.json")))))
    host_races(args.url, step_ms=measure_step_ms(track, config), room=args.room, isolate=not args.trust_models)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--tracks", type=Path, default=TRACKS, help="directory of track JSON files")
    commands = parser.add_subparsers(required=True)

    server = commands.add_parser("serve", help="run rooms, matchmaking and the game page")
    server.add_argument("--bind", default="127.0.0.1", help="address to listen on; 0.0.0.0 accepts other computers")
    server.add_argument("--port", type=int, default=8770)
    server.add_argument("--house", type=Path, default=HOUSE_DRIVERS, help="house driver gains")
    server.set_defaults(run=serve)

    runner = commands.add_parser("host", help="simulate races on this computer")
    runner.add_argument("--url", default=f"ws://localhost:8770{ARENA_PATH}")
    runner.add_argument("--room", type=str.upper, help="only host for this room code")
    runner.add_argument("--trust-models", action="store_true", help="run players' models without Docker isolation")
    runner.set_defaults(run=host)

    args = parser.parse_args()
    try:
        args.run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Arena stopped: {exc}\n")


if __name__ == "__main__":
    main()
