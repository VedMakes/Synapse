"""Rooms, matchmaking and a complete online race over real sockets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
from websockets.sync.client import connect

from racing_event.arena import ARENA_PATH, Arena, ArenaError, Room, check_package, serve_arena
from racing_event.arena_host import host_races, measure_step_ms
from racing_event.config import SimulationConfig
from racing_event.live_protocol import parse_live_message
from racing_event.observation import TrainingContract
from racing_event.track import TrackGeometry
from racing_event.trajectory import engine_code_hash
from tools.arena import build_house_packages
from tools.export_onnx import export_layers


ROOT = Path(__file__).resolve().parents[1]
TRACK_PATH = ROOT / "tests/fixtures/tracks/synthetic_oval.json"
RAW_CONFIG = json.loads((ROOT / "config/simulation.json").read_text(encoding="utf-8"))
RAW_CONFIG["episode"]["max_steps"] = 45


def write_driver(directory: Path, name: str, throttle: float, config: SimulationConfig, track: TrackGeometry) -> None:
    """Write a small lane-keeping model that drives with a fixed throttle."""

    contract = TrainingContract.for_config(config, track_ids=(track.track_id,), track_hashes=(track.content_hash,))
    fields = contract.observation.names
    weights = np.zeros((2, len(fields)), dtype=np.float32)
    weights[0, fields.index("lateral_offset")] = -0.5
    weights[0, fields.index("heading_error")] = -3.0
    layers = [(weights, np.array([0.0, throttle], dtype=np.float32), "tanh")]
    package = export_layers(layers, contract, directory / name)
    (package / "model.onnx").rename(directory / f"{name}.onnx")


class ArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, track = SimulationConfig.from_dict(RAW_CONFIG), TrackGeometry.from_file(TRACK_PATH)
            for name, throttle in (("Slow", 0.2), ("Fast", 1.0)):
                write_driver(Path(directory), name, throttle, config, track)
            cls.house = build_house_packages(Path(directory), config, [track])

    def setUp(self) -> None:
        self.arena = Arena({"oval": json.loads(TRACK_PATH.read_text(encoding="utf-8"))}, RAW_CONFIG, self.house)
        started = threading.Event()
        self.loop = asyncio.new_event_loop()

        def ready(port: int) -> None:
            self.port = port
            started.set()

        async def run() -> None:
            self.task = asyncio.current_task()
            await serve_arena(
                self.arena, web_root=ROOT / "renderer", index="menu.html", host="127.0.0.1", port=0, ready=ready,
            )

        def main() -> None:
            try:
                self.loop.run_until_complete(run())
            except asyncio.CancelledError:
                pass

        self.thread = threading.Thread(target=main)
        self.thread.start()
        self.addCleanup(self.stop)
        self.assertTrue(started.wait(10))
        self.url = f"ws://127.0.0.1:{self.port}{ARENA_PATH}"

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.task.cancel)
        self.thread.join(10)
        self.loop.close()

    def client(self, **first: object):
        socket = connect(self.url, max_size=None)
        self.addCleanup(socket.close)
        socket.send(json.dumps(first))
        return socket

    def until(self, socket, accept) -> dict:
        for _ in range(500):
            message = json.loads(socket.recv(timeout=10))
            if accept(message):
                return message
        self.fail("expected message never arrived")

    def player(self, name: str, **join: object):
        socket = self.client(type="join", name=name, **(join or {"mode": "quick"}))
        return socket, self.until(socket, lambda m: m.get("type") == "room")

    def error(self, socket) -> str:
        return self.until(socket, lambda m: m.get("type") == "error")["message"]

    def host(self, step_ms: float, **extra: object):
        socket = self.client(type="host", engine=engine_code_hash(), step_ms=step_ms, room=None, **extra)
        self.until(socket, lambda m: m.get("type") == "hosting")
        return socket

    def test_quick_play_shares_public_rooms_and_codes_reach_private_ones(self) -> None:
        _, first = self.player("Ann")
        _, second = self.player("Ben")
        self.assertEqual(first["code"], second["code"])
        self.assertEqual([p["name"] for p in second["players"]], ["Ann", "Ben"])
        _, private = self.player("Cat", mode="private")
        self.assertNotEqual(private["code"], first["code"])
        _, joined = self.player("Dee", mode="code", room=private["code"].lower())
        self.assertEqual([p["name"] for p in joined["players"]], ["Cat", "Dee"])
        self.assertIn("no room", self.error(self.client(type="join", name="Eve", mode="code", room="ZZZZZ")))

    def test_only_the_leader_starts_and_only_with_a_host(self) -> None:
        leader, _ = self.player("Ann")
        guest, _ = self.player("Ben")
        guest.send(json.dumps({"type": "start"}))
        self.assertIn("leader", self.error(guest))
        leader.send(json.dumps({"type": "start"}))
        self.assertIn("No computer", self.error(leader))

    def test_fastest_host_runs_the_race_and_its_loss_returns_the_room(self) -> None:
        leader, _ = self.player("Ann")
        self.host(9.0)
        fast = self.host(2.0)
        leader.send(json.dumps({"type": "start"}))
        job = self.until(fast, lambda m: m.get("type") == "race")
        self.assertEqual([entrant["name"] for entrant in job["entrants"]], ["Ann", "Slow", "Fast", "Slow"])
        fast.close()
        self.until(leader, lambda m: m.get("type") == "aborted")
        room = self.until(leader, lambda m: m.get("type") == "room" and not m["racing"])
        self.assertEqual(room["host_step_ms"], 9.0)

    def test_complete_race_streams_to_everyone_and_scores(self) -> None:
        leader, _ = self.player("Ann")
        guest, _ = self.player("Ben")
        threading.Thread(
            target=self.quietly_host, daemon=True,
        ).start()
        self.until(leader, lambda m: m.get("host_step_ms") is not None)
        guest.send(json.dumps({"type": "model", "package": self.house["Slow"]}))
        self.until(leader, lambda m: m.get("type") == "room" and m["players"][1]["own_model"])
        leader.send(json.dumps({"type": "model", "package": self.house["Fast"]}))
        leader.send(json.dumps({"type": "start"}))
        for socket in (leader, guest):
            previous: dict = {}
            kinds = []
            while "synapse.live.end" not in kinds:
                raw = socket.recv(timeout=20)
                if "kind" not in json.loads(raw):
                    continue
                live = parse_live_message(raw, previous)
                previous = {"run_id": live["run_id"], "seq": live.get("seq", -1)}
                kinds.append(live["kind"])
            self.assertEqual(kinds[0], "synapse.live.hello")
            self.assertGreaterEqual(kinds.count("synapse.live.state"), 45)
            room = self.until(socket, lambda m: m.get("type") == "room" and m["results"])
            distances = [result["distance_m"] for result in room["results"]]
            self.assertEqual(distances, sorted(distances, reverse=True))
            # House cars add one fast and one slow model, so each pair ties.
            self.assertEqual([result["points"] for result in room["results"]], [2, 2, 0, 0])
            points = {player["name"]: player["points"] for player in room["players"]}
            self.assertGreater(points["Ann"], points["Ben"])

    def quietly_host(self) -> None:
        try:
            host_races(self.url, step_ms=1.0, isolate=False, log=lambda _text: None)
        except Exception:  # The server stops while the host is still connected.
            pass

    def test_step_time_is_measured_across_episodes(self) -> None:
        config = SimulationConfig.from_file(ROOT / "config/simulation.json")
        self.assertGreater(measure_step_ms(TrackGeometry.from_file(TRACK_PATH), config, seconds=1.0), 0.0)

    def test_packages_must_be_complete_intact_and_current(self) -> None:
        package, current = self.house["Slow"], self.arena.config_hash
        self.assertIs(check_package(package, current), package)
        for broken, reason in (
            ({"model.onnx": package["model.onnx"]}, "exactly these files"),
            ({**package, "model.onnx": self.house["Fast"]["model.onnx"]}, "does not match"),
            ({**package, "model.onnx": "%"}, "base64"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ArenaError, reason):
                check_package(broken, current)
        with self.assertRaisesRegex(ArenaError, "different simulation settings"):
            check_package(package, "0" * 64)

    def test_points_count_only_cars_that_were_beaten(self) -> None:
        room = Room("ABCDE", True, "straight")
        self.arena.score(room, [
            {"participant_id": key, "label": key, "status": "done", "lap_time_s": lap, "distance_m": distance}
            for key, lap, distance in (("far", None, 90.0), ("tied", None, 90.0), ("slow", 41.0, 100.0), ("fast", 40.0, 100.0))
        ])
        self.assertEqual({result["id"]: result["points"] for result in room.results},
                         {"fast": 3, "slow": 2, "far": 0, "tied": 0})

    def test_every_page_uses_the_import_map_the_policy_allows(self) -> None:
        def import_map(name: str) -> str:
            page = (ROOT / "renderer" / name).read_text(encoding="utf-8")
            return page.split('<script type="importmap">')[1].split("</script>")[0]

        for name in ("arena.html", "drive.html", "solo.html"):
            self.assertEqual(import_map(name), import_map("menu.html"))

    def test_page_is_served_and_nothing_outside_it(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        with urllib.request.urlopen(base + "/?room=ABCDE", timeout=5) as page:
            self.assertIn("text/html", page.headers["Content-Type"])
            self.assertIn("script-src 'self' 'sha256-", page.headers["Content-Security-Policy"])
        with urllib.request.urlopen(base + "/arena.js", timeout=5) as module:
            self.assertIn("javascript", module.headers["Content-Type"])
        with urllib.request.urlopen(base + "/game.json", timeout=5) as document:
            game = json.load(document)
            self.assertEqual((game["config"], list(game["tracks"])), (RAW_CONFIG, ["oval"]))
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(base + "/..%2fpyproject.toml", timeout=5)
        self.assertEqual(caught.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
