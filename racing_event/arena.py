"""Room server for online ghost races.

Players join rooms from a browser. A room either drives, where every browser
simulates its own car and the server passes the cars' states around, or races
the players' models, where the server matches a full grid with the fastest idle
host and relays that host's live stream. It never runs physics or a model.

Every message is a JSON object with a ``type``, except the host's stream, which
is the unmodified live protocol and is recognised by its ``kind``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
import mimetypes
from pathlib import Path
import secrets
from typing import Any
from urllib.parse import unquote, urlsplit

from .config import SimulationConfig
from .live_protocol import parse_live_message
from .model_artifact import _load_json_bytes
from .observation import TrainingContract
from .onnx_artifact import FILES, FORMAT, MAX_JSON_BYTES, MAX_MODEL_BYTES
from .race import MAX_ENTRANTS
from .trajectory import engine_code_hash


ARENA_PATH = "/arena/v1"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # No look-alike characters.
CODE_LENGTH = 5
MAX_NAME = 20
MAX_ROOMS = 200
MODES = ("drive", "models")
DRIVE_START_S = 8.0  # Time to load the track before the lights go out.
DRIVE_LIMIT_S = 600.0
DRIVE_GRACE_S = 90.0  # What the others get once the first driver has finished.
DRIVE_SLACK_S = 5.0  # How much faster than our clock a reported time may be.
CAR_FIELDS = 5  # x, y, heading, speed and steering angle, as in recorded laps.
MAX_CAR_VALUE = 1e6
MAX_MESSAGE_BYTES = 4 * (MAX_MODEL_BYTES + 2 * MAX_JSON_BYTES) // 3 + 4096

Package = dict[str, str]
"""One ONNX submission: file name to base64 content."""


class ArenaError(ValueError):
    """A request the sender can correct; its text is shown to them."""


def read_package(root: Path) -> Package:
    return {name: base64.b64encode((root / name).read_bytes()).decode("ascii") for name in sorted(FILES)}


def write_package(package: Package, root: Path) -> None:
    root.mkdir(parents=True)
    for name in FILES:
        (root / name).write_bytes(base64.b64decode(package[name], validate=True))


def check_package(package: Any, config_hash: str) -> Package:
    """Check that a package is complete, intact and built for this engine and configuration.

    The model graph is left to the host, which validates it before running it.
    """

    if not isinstance(package, dict) or set(package) != FILES:
        raise ArenaError(f"A model needs exactly these files: {', '.join(sorted(FILES))}")
    raw = {}
    for name, encoded in package.items():
        try:
            raw[name] = base64.b64decode(encoded, validate=True)
        except (TypeError, ValueError, binascii.Error) as exc:
            raise ArenaError(f"{name} is not valid base64") from exc
        if len(raw[name]) > (MAX_MODEL_BYTES if name == "model.onnx" else MAX_JSON_BYTES):
            raise ArenaError(f"{name} is too large")
    try:
        manifest = _load_json_bytes(raw["manifest.json"], "manifest.json")
    except ValueError as exc:
        raise ArenaError("manifest.json is not valid JSON") from exc
    if manifest.get("format") != FORMAT:
        raise ArenaError("This is not a SYNAPSE ONNX model package")
    if manifest.get("environment_code_hash") != engine_code_hash():
        raise ArenaError("This model was exported for a different engine version; export it again")
    for name, key in (("model.onnx", "model_sha256"), ("training_contract.json", "training_contract_sha256")):
        if manifest.get(key) != hashlib.sha256(raw[name]).hexdigest():
            raise ArenaError(f"{name} does not match its manifest")
    try:
        contract = _load_json_bytes(raw["training_contract.json"], "training_contract.json")
    except ValueError as exc:
        raise ArenaError("training_contract.json is not valid JSON") from exc
    if contract.get("config_hash") != config_hash:
        raise ArenaError("This model was trained with different simulation settings than this arena uses")
    return package


@dataclass(eq=False)
class Peer:
    """One connection. It becomes a player or a host with its first message."""

    socket: Any

    def send(self, message: dict[str, Any]) -> None:
        self.send_raw(json.dumps(message, separators=(",", ":")))

    def send_raw(self, text: str) -> None:
        # Unlike ``send``, broadcast never waits for a slow reader; the
        # keepalive ping drops readers that stop responding.
        from websockets.asyncio.server import broadcast

        broadcast([self.socket], text)


@dataclass(eq=False)
class Host:
    peer: Peer
    step_ms: float
    room_code: str | None
    racing: "Room | None" = None


@dataclass(eq=False)
class Player:
    peer: Peer
    player_id: str
    name: str
    package: Package | None = None
    automatic: bool = False
    """Whether a model drives this player's car, in the player's own browser."""

    points: int = 0


@dataclass(eq=False)
class Drive:
    """A race that players drive themselves."""

    names: dict[str, str]
    starts_at: float
    timer: asyncio.TimerHandle
    times: dict[str, float | None] = field(default_factory=dict)
    """Lap times of those who are done; None for a driver who gave up."""


@dataclass(eq=False)
class Room:
    code: str
    public: bool
    track_id: str
    mode: str = MODES[0]
    players: list[Player] = field(default_factory=list)
    drive: Drive | None = None
    host: Host | None = None
    hello: str | None = None
    run: dict[str, Any] = field(default_factory=dict)
    results: list[dict[str, Any]] = field(default_factory=list)


class Arena:
    """Rooms, players and hosts. All methods run on one event loop."""

    def __init__(self, tracks: dict[str, dict[str, Any]], config: dict[str, Any], house: dict[str, Package]):
        if not tracks or not house:
            raise ValueError("an arena needs at least one track and one house driver")
        self.tracks = tracks
        self.config = config
        self.config_hash = TrainingContract.config_hash_for(SimulationConfig.from_dict(config))
        self.house = house
        self.rooms: dict[str, Room] = {}
        self.hosts: list[Host] = []

    # Connections -----------------------------------------------------------

    async def serve_peer(self, socket: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        peer = Peer(socket)
        member: Player | Host | None = None
        try:
            async for raw in socket:
                try:
                    message = json.loads(raw)
                    if not isinstance(message, dict):
                        raise ArenaError("Messages must be JSON objects")
                    if member is None:
                        member = self.admit(peer, message)
                    elif isinstance(member, Host):
                        self.host_message(member, message, raw)
                    else:
                        self.player_message(member, message)
                except ArenaError as exc:
                    peer.send({"type": "error", "message": str(exc)})
                except (ValueError, TypeError, LookupError, RecursionError):
                    await socket.close(code=1008, reason="invalid message")
        except ConnectionClosed:
            pass  # A dropped connection leaves the same way as a closed one.
        finally:
            if isinstance(member, Host):
                self.remove_host(member)
            elif member is not None:
                self.leave(member)

    def admit(self, peer: Peer, message: dict[str, Any]) -> Player | Host:
        if message.get("type") == "host":
            return self.add_host(peer, message)
        if message.get("type") == "join":
            return self.join(peer, message)
        raise ArenaError("Join a room first")

    # Hosts -----------------------------------------------------------------

    def add_host(self, peer: Peer, message: dict[str, Any]) -> Host:
        step_ms, code = message.get("step_ms"), message.get("room")
        if isinstance(step_ms, bool) or not isinstance(step_ms, (int, float)) or not math.isfinite(step_ms) or step_ms <= 0:
            raise ArenaError("A host must report its measured step time")
        if message.get("engine") != engine_code_hash():
            raise ArenaError("This host runs a different engine version than the server")
        if code is not None and code not in self.rooms:
            raise ArenaError(f"There is no room {code}")
        host = Host(peer, float(step_ms), code)
        self.hosts.append(host)
        peer.send({"type": "hosting", "room": code})
        self.announce_all()
        return host

    def remove_host(self, host: Host) -> None:
        self.hosts.remove(host)
        if host.racing is not None:
            self.finish(host.racing, error="The host disconnected, so the race was stopped")
        self.announce_all()

    def best_host(self, room: Room) -> Host | None:
        """Prefer hosts offered to this room, then the fastest."""

        idle = [host for host in self.hosts if host.racing is None and host.room_code in (None, room.code)]
        return min(idle, key=lambda host: (host.room_code is None, host.step_ms), default=None)

    def host_message(self, host: Host, message: dict[str, Any], raw: str) -> None:
        room = host.racing
        if room is None:
            raise ValueError("this host was not asked to race")
        if message.get("type") == "failed":
            self.finish(room, error=f"The race could not run: {str(message.get('message'))[:300]}")
            return
        live = parse_live_message(raw, room.run)
        if live["kind"] == "synapse.live.hello":
            room.hello = raw
        elif room.hello is None:
            raise ValueError("a stream must start with hello")
        room.run = {"run_id": live["run_id"], "seq": live.get("seq", -1)}
        for player in room.players:
            player.peer.send_raw(raw)
        if live["kind"] == "synapse.live.end":
            self.score(room, live["results"])
            self.finish(room)

    # Players ---------------------------------------------------------------

    def join(self, peer: Peer, message: dict[str, Any]) -> Player:
        name = " ".join(str(message.get("name") or "").split())[:MAX_NAME]
        if not name or not name.isprintable():
            raise ArenaError("Choose a name")
        mode = message.get("mode")
        if mode == "code":
            code = str(message.get("room") or "").strip().upper()
            room = self.rooms.get(code)
            if room is None:
                raise ArenaError(f"There is no room {code[:CODE_LENGTH]}")
            if len(room.players) >= MAX_ENTRANTS:
                raise ArenaError(f"Room {code} is full")
        elif mode in ("quick", "private"):
            # Quick play fills the fullest public room that still has a seat.
            seats = [r for r in self.rooms.values() if r.public and len(r.players) < MAX_ENTRANTS]
            room = max(seats, key=lambda r: len(r.players), default=None) if mode == "quick" else None
            room = room or self.open_room(public=mode == "quick")
        else:
            raise ArenaError("Unknown way to join")
        player = Player(peer, secrets.token_hex(8), name)
        room.players.append(player)
        peer.send({
            "type": "welcome",
            "player_id": player.player_id,
            "tracks": {key: track["meta"].get("display_name", key) for key, track in self.tracks.items()},
        })
        if room.hello is not None:
            peer.send_raw(room.hello)
        self.announce(room)
        return player

    def open_room(self, *, public: bool) -> Room:
        if len(self.rooms) >= MAX_ROOMS:
            raise ArenaError("The arena is full; try again soon")
        while (code := "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))) in self.rooms:
            pass
        room = self.rooms[code] = Room(code, public, next(iter(self.tracks)))
        return room

    def room_of(self, player: Player) -> Room:
        return next(room for room in self.rooms.values() if player in room.players)

    def leave(self, player: Player) -> None:
        room = self.room_of(player)
        room.players.remove(player)
        if room.players:
            self.finish_driver(room, player, None)
            self.announce(room)
            return
        if room.drive is not None:
            room.drive.timer.cancel()
        # A host still racing for an empty room stays busy until it finishes.
        del self.rooms[room.code]

    def player_message(self, player: Player, message: dict[str, Any]) -> None:
        room, kind = self.room_of(player), message.get("type")
        if kind == "car":
            self.relay_car(room, player, message.get("car"))
            return
        if kind == "finish":
            self.finish_driver(room, player, message.get("time"))
        elif kind == "model":
            package = message.get("package")
            player.package = None if package is None else check_package(package, self.config_hash)
        elif kind == "driver":
            player.automatic = message.get("automatic") is True
        elif kind not in ("track", "mode", "start"):
            raise ArenaError("Unknown request")
        elif player is not room.players[0]:
            raise ArenaError("Only the room leader can do that")
        elif room.host is not None or room.drive is not None:
            raise ArenaError("Wait for the current race to finish")
        elif kind == "track":
            if message.get("track") not in self.tracks:
                raise ArenaError("Unknown track")
            room.track_id = message["track"]
        elif kind == "mode":
            if message.get("mode") not in MODES:
                raise ArenaError("Unknown kind of race")
            room.mode = message["mode"]
        elif room.mode == "drive":
            self.start_drive(room)
        else:
            self.start(room)
        self.announce(room)

    # Races that players drive ------------------------------------------------

    def start_drive(self, room: Room) -> None:
        loop = asyncio.get_running_loop()
        room.results = []
        room.drive = Drive(
            names={p.player_id: f"{p.name} (model)" if p.automatic else p.name for p in room.players},
            starts_at=loop.time() + DRIVE_START_S,
            timer=loop.call_later(DRIVE_START_S + DRIVE_LIMIT_S, self.end_drive, room),
        )
        message = {
            "type": "drive", "run_id": secrets.token_hex(8), "track": room.track_id, "starts_in_s": DRIVE_START_S,
            "entrants": [{"id": key, "name": name} for key, name in room.drive.names.items()],
        }
        for player in room.players:
            player.peer.send(message)

    def relay_car(self, room: Room, player: Player, car: Any) -> None:
        """Pass a car's state for one tick on to everybody else in the race."""

        if not isinstance(car, list) or len(car) != CAR_FIELDS or not all(
            type(value) in (int, float) and -MAX_CAR_VALUE <= value <= MAX_CAR_VALUE for value in car
        ):
            raise ValueError("invalid car state")
        if room.drive is None or player.player_id not in room.drive.names or player.player_id in room.drive.times:
            return  # It was on its way when the race ended.
        for other in room.players:
            if other is not player and other.player_id in room.drive.names:
                other.peer.send({"type": "car", "id": player.player_id, "car": car})

    def finish_driver(self, room: Room, player: Player, seconds: Any) -> None:
        """Record a driver's lap time, or None for giving up."""

        drive, key = room.drive, player.player_id
        if seconds is not None and (type(seconds) not in (int, float) or not 0 < seconds <= MAX_CAR_VALUE):
            raise ValueError("invalid lap time")
        if drive is None or key not in drive.names or key in drive.times:
            return
        loop = asyncio.get_running_loop()
        if seconds is not None:
            seconds = max(seconds, loop.time() - drive.starts_at - DRIVE_SLACK_S)
            if not any(time is not None for time in drive.times.values()):
                drive.timer.cancel()
                drive.timer = loop.call_later(DRIVE_GRACE_S, self.end_drive, room)
        drive.times[key] = seconds
        for other in room.players:
            other.peer.send({"type": "finished", "id": key, "time": seconds})
        if len(drive.times) == len(drive.names):
            self.end_drive(room)

    def end_drive(self, room: Room) -> None:
        drive, room.drive = room.drive, None
        drive.timer.cancel()
        self.score(room, [
            {
                "participant_id": key, "label": name, "lap_time_s": drive.times.get(key), "distance_m": 0.0,
                "status": "dnf" if drive.times.get(key) is None else "finished",
            }
            for key, name in drive.names.items()
        ])
        self.announce(room)

    # Races between models ----------------------------------------------------

    def start(self, room: Room) -> None:
        host = self.best_host(room)
        if host is None:
            raise ArenaError("No computer is free to run this race; start a host or wait for one")
        drivers = list(self.house.items())
        grid = [
            {"id": player.player_id, "name": player.name, "package": player.package or drivers[seat % len(drivers)][1]}
            for seat, player in enumerate(room.players)
        ]
        for seat in range(len(grid), MAX_ENTRANTS):
            name, package = drivers[seat % len(drivers)]
            grid.append({"id": f"house-{seat}", "name": name, "package": package})
        room.host, host.racing = host, room
        room.results = []
        host.peer.send({
            "type": "race", "track": self.tracks[room.track_id], "config": self.config, "entrants": grid,
        })

    def score(self, room: Room, results: list[dict[str, Any]]) -> None:
        """Rank finishers by time and the rest by distance; a point per car beaten."""

        def order(result: dict[str, Any]) -> tuple[bool, float]:
            lap = result.get("lap_time_s")
            return (lap is None, -float(result["distance_m"]) if lap is None else float(lap))

        room.results = [
            {
                "id": result["participant_id"], "name": result["label"], "status": result["status"],
                "lap_time_s": result.get("lap_time_s"), "distance_m": result["distance_m"],
                "points": sum(order(other) > order(result) for other in results),
            }
            for result in sorted(results, key=order)
        ]
        points = {result["id"]: result["points"] for result in room.results}
        for player in room.players:
            player.points += points.get(player.player_id, 0)

    def finish(self, room: Room, *, error: str | None = None) -> None:
        if room.host is not None:
            room.host.racing = None
        room.host, room.hello, room.run = None, None, {}
        if error is not None:
            for player in room.players:
                player.peer.send({"type": "aborted", "message": error})
        self.announce_all()

    # Room state --------------------------------------------------------------

    def announce(self, room: Room) -> None:
        host = room.host or self.best_host(room)
        state = {
            "type": "room",
            "code": room.code,
            "public": room.public,
            "track": room.track_id,
            "mode": room.mode,
            "racing": room.host is not None or room.drive is not None,
            "host_step_ms": None if host is None else host.step_ms,
            "seats": MAX_ENTRANTS,
            "players": [
                {
                    "id": p.player_id, "name": p.name, "own_model": p.package is not None,
                    "automatic": p.automatic, "points": p.points,
                }
                for p in room.players
            ],
            "results": room.results,
        }
        for player in room.players:
            player.peer.send(state)

    def announce_all(self) -> None:
        """Host availability is shared, so a change to it concerns every room."""

        for room in self.rooms.values():
            self.announce(room)


CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self' 'sha256-{importmap}'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self' ws: wss:; frame-ancestors 'none'"
)


def static_responder(root: Path, index: str, documents: Mapping[str, bytes]):
    """Serve the game pages from ``root``, and ``documents`` by name, on the same port."""

    from websockets.datastructures import Headers
    from websockets.http11 import Response

    root = root.resolve()
    page = (root / index).read_text(encoding="utf-8")
    importmap = page.split('<script type="importmap">', 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(importmap.encode("utf-8")).digest()).decode("ascii")
    policy = CONTENT_SECURITY_POLICY.format(importmap=digest)

    def respond(_connection: Any, request: Any) -> Response | None:
        path = unquote(urlsplit(request.path).path)
        if path == ARENA_PATH:
            return None
        name = path.lstrip("/") or index
        file = (root / name).resolve()
        body = documents.get(name)
        if body is None and file.is_relative_to(root) and file.is_file():
            body = file.read_bytes()
        found = body is not None
        body = body if found else b"Not found\n"
        kind = (mimetypes.guess_type(name)[0] if found else None) or "text/plain"
        return Response(200 if found else 404, "OK" if found else "Not Found", Headers({
            "Content-Type": kind + ("; charset=utf-8" if kind.startswith("text/") else ""),
            "Content-Length": str(len(body)),
            "Content-Security-Policy": policy,
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-cache",
        }), body)

    return respond


async def serve_arena(arena: Arena, *, web_root: Path, index: str, host: str, port: int, ready: Any = None) -> None:
    from websockets.asyncio.server import serve

    game = json.dumps({
        "config": arena.config, "config_hash": arena.config_hash, "engine": engine_code_hash(), "tracks": arena.tracks,
    }).encode("utf-8")
    async with serve(
        arena.serve_peer,
        host,
        port,
        process_request=static_responder(web_root, index, {"game.json": game}),
        max_size=MAX_MESSAGE_BYTES,
        max_queue=4,
        server_header="synapse-arena",
    ) as server:
        if ready is not None:
            ready(server.sockets[0].getsockname()[1])
        await asyncio.Future()


__all__ = [
    "ARENA_PATH", "Arena", "ArenaError", "MAX_MESSAGE_BYTES", "check_package", "read_package", "serve_arena",
    "write_package",
]
