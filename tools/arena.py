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

from racing_event.arena import ARENA_PATH, Arena, Package, read_package, serve_arena
from racing_event.arena_host import host_races, measure_step_ms
from racing_event.config import SimulationConfig
from racing_event.observation import TrainingContract
from racing_event.onnx_export import write_onnx_package
from racing_event.track import TrackGeometry


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "simulation.json"
TRACKS = ROOT / "tracks" / "train"
HOUSE_DRIVERS = ROOT / "config" / "house_drivers"
WORKER_IMAGE = "synapse-evaluator:v1"


def build_house_packages(directory: Path, config: SimulationConfig, tracks: list[TrackGeometry]) -> dict[str, Package]:
    """Package every ``<name>.onnx`` model for the current engine, so house drivers never go stale."""

    contract = TrainingContract.for_config(
        config,
        track_ids=tuple(track.track_id for track in tracks),
        track_hashes=tuple(track.content_hash for track in tracks),
    )
    with tempfile.TemporaryDirectory(prefix="synapse-house-") as temporary:
        return {
            path.stem: read_package(write_onnx_package(path.read_bytes(), contract, Path(temporary) / path.stem))
            for path in sorted(directory.glob("*.onnx"))
        }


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
    server.add_argument("--house", type=Path, default=HOUSE_DRIVERS, help="folder of <name>.onnx house drivers")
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
