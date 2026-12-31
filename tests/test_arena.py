"""Rooms, matchmaking and online races over real sockets."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from functools import partial
import gzip
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from racing_event.arena import ARENA_PATH, LAPS_PATH, MESSAGE_BURST, Allowance, Arena, serve_arena
from racing_event.config import SimulationConfig
from racing_event.driven_laps import save_lap
from racing_event.observation import TrainingContract
from racing_event.trajectory import engine_code_hash
from tests.test_driven_laps import CONFIG, TRACK, record_lap


ROOT = Path(__file__).resolve().parents[1]
TRACK_PATH = ROOT / "tests/fixtures/tracks/synthetic_oval.json"
RAW_CONFIG = json.loads((ROOT / "config/simulation.json").read_text(encoding="utf-8"))


class ArenaTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.laps = Path(folder.name)
        self.arena = Arena({"oval": json.loads(TRACK_PATH.read_text(encoding="utf-8"))}, RAW_CONFIG)
        started = threading.Event()
        self.loop = asyncio.new_event_loop()

        def ready(port: int) -> None:
            self.port = port
            started.set()

        async def run() -> None:
            self.task = asyncio.current_task()
            await serve_arena(
                self.arena, web_root=ROOT / "renderer", index="menu.html", host="127.0.0.1", port=0, ready=ready,
                save_lap=partial(save_lap, directory=self.laps, config=CONFIG, tracks=[TRACK]),
                private={"drivers.json": lambda _query: b'["mine"]'},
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

    def send_lap(self, text: str, origin: str | None = None) -> dict[str, object]:
        origin = origin or f"http://127.0.0.1:{self.port}"
        with connect(f"ws://127.0.0.1:{self.port}{LAPS_PATH}", origin=origin) as peer:
            with suppress(ConnectionClosed):  # The server may refuse before the whole lap arrived.
                for start in range(0, len(text), 4000):
                    peer.send(text[start:start + 4000])
                peer.send("")
            return json.loads(peer.recv(timeout=10))

    def test_a_clean_lap_is_kept_for_the_workshop(self) -> None:
        self.assertEqual(self.send_lap(json.dumps(record_lap())), {"saved": True})
        self.assertEqual(len(list(self.laps.glob("*.json"))), 1)

    def test_a_crashed_lap_is_refused(self) -> None:
        lap = record_lap()
        lap["runs"][0]["crashed"] = True
        self.assertIn("without a crash", self.send_lap(json.dumps(lap))["error"])
        self.assertEqual(list(self.laps.iterdir()), [])

    def test_only_our_own_pages_on_this_computer_may_save_laps(self) -> None:
        for origin in ("https://elsewhere.example", "https://game.trycloudflare.com"):
            self.assertIn("computer that runs the game", self.send_lap("", origin=origin)["error"])
        # A tunnel connects from this computer, under its public name.
        with socket.create_connection(("127.0.0.1", self.port)) as tunnel:
            address = "ws://game.trycloudflare.com" + LAPS_PATH
            with connect(address, sock=tunnel, origin="http://game.trycloudflare.com") as peer:
                self.assertIn("computer that runs the game", json.loads(peer.recv(timeout=10))["error"])

    def test_only_this_computer_is_told_about_the_drivers_on_it(self) -> None:
        url = f"http://127.0.0.1:{self.port}/drivers.json"
        with urllib.request.urlopen(url, timeout=5) as answer:
            self.assertEqual(json.load(answer), ["mine"])
        # A visitor through a tunnel may claim any Host, but the tunnel adds whom it speaks for.
        for headers in ({"Host": "game.trycloudflare.com"}, {"Cf-Connecting-Ip": "203.0.113.5"}, {"X-Forwarded-For": "::1"}):
            with self.subTest(headers=headers), self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5)
            self.assertEqual(caught.exception.code, 403)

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

    def test_only_the_leader_starts(self) -> None:
        self.player("Ann")
        guest, _ = self.player("Ben")
        guest.send(json.dumps({"type": "start"}))
        self.assertIn("leader", self.error(guest))

    def test_players_race_each_other(self) -> None:
        leader, _ = self.player("Ann")
        guest, _ = self.player("Ben")
        leader.send(json.dumps({"type": "start"}))
        starts = [self.until(socket, lambda m: m.get("type") == "drive") for socket in (leader, guest)]
        self.assertEqual(starts[0], starts[1])
        self.assertEqual([entrant["name"] for entrant in starts[0]["entrants"]], ["Ann", "Ben"])
        ann, ben = (entrant["id"] for entrant in starts[0]["entrants"])
        late, room = self.player("Cat")
        self.assertTrue(room["racing"])

        car = [1.5, -2, 0.1, 30, 0]
        leader.send(json.dumps({"type": "cars", "cars": [car]}))
        self.assertEqual(self.until(guest, lambda m: m.get("type") == "cars"), {"type": "cars", "cars": {ann: [car]}})
        late.send(json.dumps({"type": "finish", "time": 1.0}))
        leader.send(json.dumps({"type": "track", "track": "oval"}))
        self.assertIn("Wait", self.error(leader))

        guest.send(json.dumps({"type": "finish", "time": 80.5}))
        self.assertEqual(self.until(leader, lambda m: m.get("type") == "finished")["time"], 80.5)
        leader.send(json.dumps({"type": "finish", "time": None}))
        room = self.until(late, lambda m: m.get("type") == "room" and m["results"])
        self.assertFalse(room["racing"])
        self.assertEqual([(r["id"], r["lap_time_s"], r["points"]) for r in room["results"]], [(ben, 80.5, 1), (ann, None, 0)])

    def test_the_others_states_travel_together_and_none_is_lost(self) -> None:
        sockets = [self.player(name)[0] for name in ("Ann", "Ben", "Cat")]
        with mock.patch("racing_event.arena.CARS_WAIT_S", 0.2):
            sockets[0].send(json.dumps({"type": "start"}))
            entrants = [self.until(socket, lambda m: m.get("type") == "drive")["entrants"] for socket in sockets][0]
            ann, ben, cat = (entrant["id"] for entrant in entrants)
            for tick in range(3):
                for driver, socket in enumerate(sockets[:2]):
                    socket.send(json.dumps({"type": "cars", "cars": [[tick, driver, 0, 0, 0]]}))
            sent = {key: [[tick, driver, 0, 0, 0] for tick in range(3)] for driver, key in enumerate((ann, ben))}
            self.assertEqual(self.until(sockets[2], lambda m: m.get("type") == "cars")["cars"], sent)
            self.assertEqual(self.until(sockets[0], lambda m: m.get("type") == "cars")["cars"], {ben: sent[ben]})
            # What a driver sent before finishing arrives before the news of the finish.
            sockets[0].send(json.dumps({"type": "cars", "cars": [[3, 0, 0, 0, 0]]}))
            sockets[0].send(json.dumps({"type": "finish", "time": 70}))
            news = [self.until(sockets[2], lambda m: m.get("type") in ("cars", "finished"))["type"] for _ in range(2)]
            self.assertEqual(news, ["cars", "finished"])

    def test_a_model_may_drive_a_players_car(self) -> None:
        leader, _ = self.player("Ann")
        self.player("Ben")
        leader.send(json.dumps({"type": "driver", "automatic": True}))
        room = self.until(leader, lambda m: m.get("type") == "room" and m["players"][0]["automatic"])
        self.assertFalse(room["players"][1]["automatic"])
        leader.send(json.dumps({"type": "start"}))
        race = self.until(leader, lambda m: m.get("type") == "drive")
        self.assertEqual([entrant["name"] for entrant in race["entrants"]], ["Ann (model)", "Ben"])

    def test_a_driver_who_leaves_is_out_and_the_last_one_ends_the_race(self) -> None:
        leader, _ = self.player("Ann")
        guest, _ = self.player("Ben")
        leader.send(json.dumps({"type": "start"}))
        self.until(leader, lambda m: m.get("type") == "drive")
        guest.close()
        self.assertIsNone(self.until(leader, lambda m: m.get("type") == "finished")["time"])
        leader.send(json.dumps({"type": "finish", "time": 70}))
        room = self.until(leader, lambda m: m.get("type") == "room" and m["results"])
        self.assertEqual([result["name"] for result in room["results"]], ["Ann", "Ben"])

    def test_the_others_get_limited_time_after_the_first_finisher(self) -> None:
        leader, _ = self.player("Ann")
        self.player("Ben")
        with mock.patch("racing_event.arena.DRIVE_GRACE_S", 0.1):
            leader.send(json.dumps({"type": "start"}))
            leader.send(json.dumps({"type": "finish", "time": 70}))
            room = self.until(leader, lambda m: m.get("type") == "room" and m["results"])
        self.assertEqual([result["lap_time_s"] for result in room["results"]], [70, None])

    def test_a_time_much_faster_than_the_clock_is_corrected(self) -> None:
        leader, _ = self.player("Ann")
        with mock.patch.multiple("racing_event.arena", DRIVE_START_S=0.0, DRIVE_SLACK_S=0.0):
            leader.send(json.dumps({"type": "start"}))
            self.until(leader, lambda m: m.get("type") == "drive")
            time.sleep(0.2)
            leader.send(json.dumps({"type": "finish", "time": 0.01}))
            room = self.until(leader, lambda m: m.get("type") == "room" and m["results"])
        self.assertGreater(room["results"][0]["lap_time_s"], 0.15)

    def test_broken_car_states_are_refused(self) -> None:
        for car in (None, [1, 2, 3], [1, 2, 3, 4, "5"], [1, 2, 3, 4, float("nan")], [1, 2, 3, 4, 1e9], [True, 2, 3, 4, 5]):
            with self.subTest(car=car):
                leader, _ = self.player("Ann", mode="private")
                leader.send(json.dumps({"type": "cars", "cars": [car]}))
                with self.assertRaises(ConnectionClosed):
                    self.until(leader, lambda m: False)

    def start_race(self, *names: str) -> tuple[list, list[str], dict]:
        """Return the players' sockets, the messages that welcomed them and the start of their race."""

        sockets, welcomes = [], []
        for name in names:
            sockets.append(self.client(type="join", name=name, mode="quick"))
            welcomes.append(self.until(sockets[-1], lambda m: m.get("type") == "welcome"))
        sockets[0].send(json.dumps({"type": "start"}))
        return sockets, welcomes, [self.until(socket, lambda m: m.get("type") == "drive") for socket in sockets][0]

    def test_a_dropped_player_returns_to_the_same_race(self) -> None:
        (ann, ben), (_, welcome), race = self.start_race("Ann", "Ben")
        ann_id, ben_id = (entrant["id"] for entrant in race["entrants"])
        cars = [[tick, 0, 0, 0, 0] for tick in range(4)]
        ben.send(json.dumps({"type": "cars", "cars": cars[:3]}))
        ann.send(json.dumps({"type": "cars", "cars": cars[:2]}))
        self.until(ben, lambda m: m.get("type") == "cars")
        ben.close(code=4000)
        self.until(ann, lambda m: m.get("type") == "room" and m["players"][1]["away"])
        ann.send(json.dumps({"type": "cars", "cars": cars[2:]}))

        # A page that knows the race gets only what it missed.
        again = self.client(type="return", key=welcome["key"], run_id=race["run_id"], cars={ann_id: 2})
        self.assertEqual(json.loads(again.recv(timeout=10)), {"type": "returned", "run_id": race["run_id"], "states": 3})
        self.assertEqual(self.until(again, lambda m: m.get("type") == "cars")["cars"], {ann_id: cars[2:]})
        self.until(ann, lambda m: m.get("type") == "room" and not m["players"][1]["away"])

        # One that does not is told everything, even while the old connection still seems alive.
        ann.send(json.dumps({"type": "finish", "time": 70}))
        self.until(again, lambda m: m.get("type") == "finished")
        newest = self.client(type="return", key=welcome["key"], run_id=None, cars={})
        self.assertEqual(self.until(newest, lambda m: m.get("type") == "drive")["entrants"], race["entrants"])
        self.assertEqual(self.until(newest, lambda m: m.get("type") == "cars")["cars"], {ann_id: cars})
        self.assertEqual(self.until(newest, lambda m: m.get("type") == "finished")["id"], ann_id)
        again.close()
        newest.send(json.dumps({"type": "finish", "time": 71}))
        room = self.until(ann, lambda m: m.get("type") == "room" and m["results"])
        self.assertEqual([(r["id"], r["lap_time_s"]) for r in room["results"]], [(ann_id, 70), (ben_id, 71)])

    def test_a_dropped_players_seat_is_kept_only_for_a_while(self) -> None:
        with mock.patch("racing_event.arena.RETURN_S", 0.2):
            (ann, ben), (_, welcome), _ = self.start_race("Ann", "Ben")
            ben.close(code=4000)
            self.assertIsNone(self.until(ann, lambda m: m.get("type") == "finished")["time"])
            self.assertEqual(len(self.until(ann, lambda m: m.get("type") == "room" and len(m["players"]) == 1)["players"]), 1)
        for key in (welcome["key"], None, "guess"):
            with self.subTest(key=key), self.assertRaises(ConnectionClosed):
                self.until(self.client(type="return", key=key, run_id=None, cars={}), lambda m: False)

    def test_time_without_a_connection_does_not_count_against_a_lap(self) -> None:
        with mock.patch.multiple("racing_event.arena", DRIVE_START_S=0.0, DRIVE_SLACK_S=0.0):
            (ann,), (welcome,), race = self.start_race("Ann")
            ann.close(code=4000)
            time.sleep(0.3)
            again = self.client(type="return", key=welcome["key"], run_id=race["run_id"], cars={})
            again.send(json.dumps({"type": "finish", "time": 0.25}))
            room = self.until(again, lambda m: m.get("type") == "room" and m["results"])
        self.assertEqual(room["results"][0]["lap_time_s"], 0.25)

    def test_a_flood_of_messages_ends_the_connection(self) -> None:
        flooder, _ = self.player("Ann", mode="private")
        with self.assertRaises(ConnectionClosed) as caught:
            for _ in range(1000):
                flooder.send(json.dumps({"type": "driver", "automatic": False}))
            self.until(flooder, lambda m: False)
        self.assertEqual(caught.exception.rcvd.reason, "too many messages")

    def test_an_allowance_refills_but_never_beyond_its_burst(self) -> None:
        allowance = Allowance(0.0)
        self.assertEqual(sum(allowance.take(100.0) for _ in range(2 * MESSAGE_BURST)), MESSAGE_BURST)
        self.assertTrue(allowance.take(200.0))

    def test_no_car_has_more_states_than_a_race_can_last(self) -> None:
        with mock.patch("racing_event.arena.MAX_STATES", 3):
            (ann,), _, _ = self.start_race("Ann")
            for _ in range(2):
                ann.send(json.dumps({"type": "cars", "cars": [[0, 0, 0, 0, 0]] * 2}))
            with self.assertRaises(ConnectionClosed):
                self.until(ann, lambda m: False)

    def test_points_count_only_cars_that_were_beaten(self) -> None:
        names = ("Ann", "Ben", "Cat", "Dee")
        sockets = {name: self.player(name)[0] for name in names}
        sockets["Ann"].send(json.dumps({"type": "start"}))
        for name, lap in zip(names, (None, 41.0, 40.0, None)):
            self.until(sockets[name], lambda m: m.get("type") == "drive")
            sockets[name].send(json.dumps({"type": "finish", "time": lap}))
        room = self.until(sockets["Ann"], lambda m: m.get("type") == "room" and m["results"])
        self.assertEqual({r["name"]: r["points"] for r in room["results"]}, {"Cat": 3, "Ben": 2, "Ann": 0, "Dee": 0})

    def test_a_models_own_sensors_change_nothing_else(self) -> None:
        base = f"http://127.0.0.1:{self.port}/rules.json?rays="
        angles = [-90.0, -45.0, 0.0, 12.5]
        with urllib.request.urlopen(base + ",".join(map(str, angles)), timeout=5) as document:
            rules = json.load(document)
        expected = json.loads(json.dumps(RAW_CONFIG))
        expected["sensors"]["ray_angles_deg"] = angles
        self.assertEqual(rules["config"], expected)
        self.assertEqual(rules["config_hash"], TrainingContract.config_hash_for(SimulationConfig.from_dict(expected)))
        for refused in ("", "undefined", "45", "0,0", "0,91", "0,nan", ",".join(map(str, range(17)))):
            with self.subTest(rays=refused), self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + refused, timeout=5)
            self.assertEqual(caught.exception.code, 400)

    def test_every_page_uses_the_import_map_the_policy_allows(self) -> None:
        def import_map(name: str) -> str:
            page = (ROOT / "renderer" / name).read_text(encoding="utf-8")
            return page.split('<script type="importmap">')[1].split("</script>")[0]

        for name in ("arena.html", "drive.html", "solo.html"):
            self.assertEqual(import_map(name), import_map("menu.html"))

    def test_pages_are_sent_small_and_only_when_they_changed(self) -> None:
        def get(name: str, **headers: str):
            address = f"http://127.0.0.1:{self.port}/{name}"
            request = urllib.request.Request(address, headers={key.replace("_", "-"): value for key, value in headers.items()})
            return urllib.request.urlopen(request, timeout=5)

        for name in ("game.json", "arena.js", "arena.css", ""):
            with self.subTest(name=name):
                with get(name) as plain, get(name, Accept_Encoding="gzip, br") as small:
                    body, packed = plain.read(), small.read()
                    self.assertIsNone(plain.headers["Content-Encoding"])
                    self.assertEqual(small.headers["Content-Encoding"], "gzip")
                    self.assertEqual(gzip.decompress(packed), body)
                    self.assertLess(len(packed), len(body) / 2)
                    tag = small.headers["ETag"]
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    get(name, If_None_Match=tag)
                self.assertEqual((caught.exception.code, caught.exception.read()), (304, b""))
                with get(name, If_None_Match='W/"older"') as changed:
                    self.assertEqual(changed.read(), body)

    def test_page_is_served_and_nothing_outside_it(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        with urllib.request.urlopen(base + "/?room=ABCDE", timeout=5) as page:
            self.assertIn("text/html", page.headers["Content-Type"])
            self.assertIn("script-src 'self' 'sha256-", page.headers["Content-Security-Policy"])
        with urllib.request.urlopen(base + "/game.json", timeout=5) as document:
            game = json.loads(document.read())
            self.assertEqual(game["engine"], engine_code_hash())
        with urllib.request.urlopen(base + "/arena.js", timeout=5) as module:
            self.assertIn("javascript", module.headers["Content-Type"])
        with urllib.request.urlopen(base + "/game.json", timeout=5) as document:
            game = json.load(document)
            self.assertEqual((game["config"], list(game["tracks"])), (RAW_CONFIG, ["oval"]))
        for name in ("..%2fpyproject.toml", "/etc/passwd", "/[", "build_replay.py"):
            with self.subTest(name=name), self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(f"{base}/{name}", timeout=5)
            self.assertEqual(caught.exception.code, 404)

    def test_only_so_many_connections_are_open_at_once(self) -> None:
        with mock.patch("racing_event.arena.MAX_CONNECTIONS", 2):
            self.player("Ada")
            second, _ = self.player("Bo")
            with self.assertRaises(InvalidStatus) as caught:
                connect(self.url)
            self.assertEqual(caught.exception.response.status_code, 503)
            second.close()
            self.player("Cy")


if __name__ == "__main__":
    unittest.main()
