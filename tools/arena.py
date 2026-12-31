"""Run the game: ``serve`` its pages and the online rooms."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from functools import partial
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_event.arena import Arena, serve_arena
from racing_event.config import SimulationConfig
from racing_event.driven_laps import save_lap
from racing_event.track import TrackGeometry
from tools.drivers import RUNS, SUBMISSION_FILES, export_driver, racing_drivers
from tools.play import GAME_PORT, WORKSHOP_PORT, answers


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "simulation.json"
TRACKS = ROOT / "tracks" / "train"
LAPS = ROOT / "artifacts" / "driven-laps"


def driver_documents(runs: Path) -> dict[str, Callable[[dict[str, list[str]]], bytes]]:
    """Return the pages' ``drivers.json``, and the files of each driver as ``driver/<file>?name=<driver>``."""

    def read(file: str, query: dict[str, list[str]]) -> bytes:
        directory = racing_drivers(runs).get(query.get("name", [""])[0])
        if directory is None:
            raise ValueError("there is no such driver")
        return (export_driver(directory) / file).read_bytes()

    return {
        "drivers.json": lambda _query: json.dumps(list(racing_drivers(runs))).encode("utf-8"),
        **{f"driver/{file}": partial(read, file) for file in SUBMISSION_FILES},
    }


def serve(args: argparse.Namespace) -> None:
    tracks = sorted(args.tracks.glob("*.json"))
    arena = Arena(
        {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in tracks},
        json.loads(args.config.read_text(encoding="utf-8")),
    )
    asyncio.run(serve_arena(
        arena, web_root=ROOT / "renderer", index="menu.html", host=args.bind, port=args.port,
        save_lap=partial(
            save_lap, directory=LAPS, config=SimulationConfig.from_file(args.config),
            tracks=[TrackGeometry.from_file(path) for path in tracks],
        ),
        private={
            **driver_documents(RUNS),
            "workshop.json": lambda _query: json.dumps({"open": answers(WORKSHOP_PORT)}).encode("utf-8"),
        },
        ready=lambda port: print(f"Arena open at http://localhost:{port}", flush=True),
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--tracks", type=Path, default=TRACKS, help="directory of track JSON files")
    commands = parser.add_subparsers(required=True)

    server = commands.add_parser("serve", help="run rooms, matchmaking and the game pages")
    server.add_argument("--bind", default="127.0.0.1", help="address to listen on; 0.0.0.0 accepts other computers")
    server.add_argument("--port", type=int, default=GAME_PORT)
    server.set_defaults(run=serve)

    args = parser.parse_args()
    try:
        args.run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Arena stopped: {exc}\n")


if __name__ == "__main__":
    main()
