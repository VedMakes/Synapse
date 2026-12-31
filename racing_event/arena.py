"""Room server for online ghost races.

Players join rooms from a browser. Every browser simulates its own car, driven
by hand or by the player's own model, and the server passes the cars' states
around and keeps the results. It never runs physics or sees a model.

Every message is a JSON object with a ``type``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from ipaddress import ip_address
from itertools import count
import json
import math
from pathlib import Path
import secrets
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .config import SimulationConfig
from .driven_laps import MAX_LAP_BYTES
from .observation import TrainingContract
from .race import MAX_ENTRANTS
from .trajectory import engine_code_hash
from .webpages import (
    compress, compresses_well, content_security_policy, content_type, read_page_file, version_tag,
)


ARENA_PATH = "/arena/v1"
LAPS_PATH = "/laps/v1"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # No look-alike characters.
CODE_LENGTH = 5
MAX_NAME = 20
MAX_ROOMS = 200
DRIVE_START_S = 8.0  # Time to load the track before the lights go out.
DRIVE_LIMIT_S = 600.0
DRIVE_GRACE_S = 90.0  # What the others get once the first driver has finished.
DRIVE_SLACK_S = 5.0  # How much faster than our clock a reported time may be.
CAR_FIELDS = 5  # x, y, heading, speed and steering angle, as in recorded laps.
MAX_CAR_VALUE = 1e6
CARS_WAIT_S = 1 / 30  # How long a car's state waits for the others', to travel in one message.
LAP_WAIT_S = 10.0  # How long the next part of a lap may take to arrive.
MAX_MESSAGE_BYTES = 4096


class ArenaError(ValueError):
    """A request the sender can correct; its text is shown to them."""


@dataclass(eq=False)
class Peer:
    """One connection. It becomes a player once it joins a room."""

    socket: Any

    def send(self, message: dict[str, Any]) -> None:
        # Unlike the socket's own ``send``, broadcast never waits for a slow reader; the
        # keepalive ping drops readers that stop responding.
        from websockets.asyncio.server import broadcast

        broadcast([self.socket], json.dumps(message, separators=(",", ":")))


@dataclass(eq=False)
class Player:
    peer: Peer
    player_id: str
    name: str
    automatic: bool = False
    """Whether a model drives this player's car, in the player's own browser."""

    points: int = 0


@dataclass(eq=False)
class Drive:
    """A race in progress."""

    names: dict[str, str]
    starts_at: float
    timer: asyncio.TimerHandle
    times: dict[str, float | None] = field(default_factory=dict)
    """Lap times of those who are done; None for a driver who gave up."""

    cars: dict[str, list[list[float]]] = field(default_factory=dict)
    """States of the cars that the other drivers have not been sent yet."""


@dataclass(eq=False)
class Room:
    code: str
    public: bool
    track_id: str
    players: list[Player] = field(default_factory=list)
    drive: Drive | None = None
    results: list[dict[str, Any]] = field(default_factory=list)


class Arena:
    """Rooms and their players. All methods run on one event loop."""

    def __init__(self, tracks: dict[str, dict[str, Any]], config: dict[str, Any]):
        if not tracks:
            raise ValueError("an arena needs at least one track")
        self.tracks = tracks
        self.config = config
        self.rooms: dict[str, Room] = {}
        self.ids = count(1)

    def rules(self, ray_angles_deg: list[float] | None = None) -> dict[str, Any]:
        """Return the settings and their hash, for a driver with its own choice of distance sensors."""

        config = self.config
        if ray_angles_deg is not None:
            config = {**config, "sensors": {**config["sensors"], "ray_angles_deg": ray_angles_deg}}
        return {"config": config, "config_hash": TrainingContract.config_hash_for(SimulationConfig.from_dict(config))}

    # Connections -----------------------------------------------------------

    async def serve_peer(self, socket: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        peer = Peer(socket)
        member: Player | None = None
        try:
            async for raw in socket:
                try:
                    message = json.loads(raw)
                    if not isinstance(message, dict):
                        raise ArenaError("Messages must be JSON objects")
                    if member is not None:
                        self.player_message(member, message)
                    elif message.get("type") == "join":
                        member = self.join(peer, message)
                    else:
                        raise ArenaError("Join a room first")
                except ArenaError as exc:
                    peer.send({"type": "error", "message": str(exc)})
                except (ValueError, TypeError, LookupError, RecursionError):
                    await socket.close(code=1008, reason="invalid message")
        except ConnectionClosed:
            pass  # A dropped connection leaves the same way as a closed one.
        finally:
            if member is not None:
                self.leave(member)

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
        player = Player(peer, str(next(self.ids)), name)
        room.players.append(player)
        peer.send({
            "type": "welcome",
            "player_id": player.player_id,
            "tracks": {key: track["meta"].get("display_name", key) for key, track in self.tracks.items()},
        })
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
        del self.rooms[room.code]

    def player_message(self, player: Player, message: dict[str, Any]) -> None:
        room, kind = self.room_of(player), message.get("type")
        if kind == "car":
            self.relay_car(room, player, message.get("car"))
            return
        if kind == "finish":
            self.finish_driver(room, player, message.get("time"))
        elif kind == "driver":
            player.automatic = message.get("automatic") is True
        elif kind not in ("track", "start"):
            raise ArenaError("Unknown request")
        elif player is not room.players[0]:
            raise ArenaError("Only the room leader can do that")
        elif room.drive is not None:
            raise ArenaError("Wait for the current race to finish")
        elif kind == "track":
            if message.get("track") not in self.tracks:
                raise ArenaError("Unknown track")
            room.track_id = message["track"]
        else:
            self.start_drive(room)
        self.announce(room)

    # Races -------------------------------------------------------------------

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
        """Take a car's next state, for everybody else in the race."""

        if not isinstance(car, list) or len(car) != CAR_FIELDS or not all(
            type(value) in (int, float) and -MAX_CAR_VALUE <= value <= MAX_CAR_VALUE for value in car
        ):
            raise ValueError("invalid car state")
        if room.drive is None or player.player_id not in room.drive.names or player.player_id in room.drive.times:
            return  # It was on its way when the race ended.
        if not room.drive.cars:
            asyncio.get_running_loop().call_later(CARS_WAIT_S, self.send_cars, room)
        room.drive.cars.setdefault(player.player_id, []).append(car)

    def send_cars(self, room: Room) -> None:
        """Send every driver the new states of the others, in order: each one stands for a moment of the race."""

        if room.drive is None:
            return
        cars, room.drive.cars = room.drive.cars, {}
        for player in room.players:
            others = {key: states for key, states in cars.items() if key != player.player_id}
            if others and player.player_id in room.drive.names:
                player.peer.send({"type": "cars", "cars": others})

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
        self.send_cars(room)
        for other in room.players:
            other.peer.send({"type": "finished", "id": key, "time": seconds})
        if len(drive.times) == len(drive.names):
            self.end_drive(room)

    def end_drive(self, room: Room) -> None:
        """Rank the finishers by time, with a point for every car beaten."""

        drive, room.drive = room.drive, None
        drive.timer.cancel()
        laps = {key: math.inf if drive.times.get(key) is None else drive.times[key] for key in drive.names}
        points = {key: sum(other > lap for other in laps.values()) for key, lap in laps.items()}
        room.results = [
            {"id": key, "name": drive.names[key], "lap_time_s": drive.times.get(key), "points": points[key]}
            for key in sorted(laps, key=laps.get)
        ]
        for player in room.players:
            player.points += points.get(player.player_id, 0)
        self.announce(room)

    # Room state --------------------------------------------------------------

    def announce(self, room: Room) -> None:
        state = {
            "type": "room",
            "code": room.code,
            "public": room.public,
            "track": room.track_id,
            "racing": room.drive is not None,
            "seats": MAX_ENTRANTS,
            "players": [
                {"id": p.player_id, "name": p.name, "automatic": p.automatic, "points": p.points}
                for p in room.players
            ],
            "results": room.results,
        }
        for player in room.players:
            player.peer.send(state)


Documents = Mapping[str, Callable[[dict[str, list[str]]], bytes]]


def static_responder(root: Path, index: str, documents: Documents, private: Documents):
    """Serve the game pages from ``root``, and documents by name, on the same port.

    A document is made from the request's query; a ValueError means the query was
    wrong. Only this computer gets the ``private`` ones.
    """

    from websockets.datastructures import Headers
    from websockets.http11 import Response

    policy = content_security_policy(root / index)

    def answer(connection: Any, request: Any, url: Any, path: str) -> Response:
        name = path.lstrip("/") or index
        kind = content_type(name)
        status, reason = 200, "OK"
        try:
            if name in private and not _on_this_computer(connection, request):
                status, reason, kind, body = 403, "Forbidden", content_type(""), b"Only for the computer that runs the game\n"
            elif make := documents.get(name) or private.get(name):
                body = make(parse_qs(url.query))
            else:
                body = read_page_file(root, name)
            if body is None:
                status, reason, kind, body = 404, "Not Found", content_type(""), b"Not found\n"
        except ValueError as exc:
            status, reason, kind, body = 400, "Bad Request", content_type(""), f"{exc}\n".encode("utf-8")
        headers = Headers({
            "Content-Type": kind,
            "Content-Security-Policy": policy,
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-cache",  # Keep a copy, but ask every time whether it is still right.
            "Vary": "Accept-Encoding",
        })
        if status == 200:
            headers["ETag"] = tag = version_tag(body)
            if tag in ",".join(request.headers.get_all("If-None-Match")):
                return Response(304, "Not Modified", headers, b"")
        if compresses_well(kind) and "gzip" in ",".join(request.headers.get_all("Accept-Encoding")):
            headers["Content-Encoding"] = "gzip"
            body = compress(body)
        headers["Content-Length"] = str(len(body))
        return Response(status, reason, headers, body)

    async def respond(connection: Any, request: Any) -> Response | None:
        url = urlsplit(request.path)
        path = unquote(url.path)
        if path in (ARENA_PATH, LAPS_PATH):
            return None
        return await asyncio.to_thread(answer, connection, request, url, path)  # Races go on meanwhile.

    return respond


def _on_this_computer(connection: Any, request: Any) -> bool:
    """Tell whether a request was made on this computer.

    A public tunnel also connects from this computer, but keeps the public name in Host.
    """

    host = urlsplit(f"//{request.headers.get('Host', '')}").hostname
    return ip_address(connection.remote_address[0]).is_loopback and host in ("localhost", "127.0.0.1", "::1")


def _from_our_page(peer: Any) -> bool:
    """Tell whether one of our own pages, opened on this computer, is calling; Origin keeps other websites out."""

    headers = peer.request.headers
    return _on_this_computer(peer, peer.request) and headers.get("Origin") == f"http://{headers.get('Host')}"


async def _receive_lap(peer: Any, save: Callable[[bytes], Any]) -> None:
    """Keep a lap that arrives as text in parts, ended by an empty one, and answer how it went."""

    try:
        if not _from_our_page(peer):
            raise ValueError("laps can only be saved on the computer that runs the game")
        recording = bytearray()
        while part := await asyncio.wait_for(peer.recv(decode=False), LAP_WAIT_S):
            recording += part
            if len(recording) > MAX_LAP_BYTES:
                raise ValueError("the lap is too long to save")
        await asyncio.to_thread(save, bytes(recording))
        answer = {"saved": True}
    except (ValueError, OSError) as exc:  # Also the time running out.
        answer = {"error": str(exc) or "the lap did not arrive"}
    await peer.send(json.dumps(answer))


async def serve_arena(
    arena: Arena, *, web_root: Path, index: str, host: str, port: int, save_lap: Callable[[bytes], Any],
    private: Documents = {}, ready: Any = None,
) -> None:
    from websockets.asyncio.server import serve

    game = json.dumps({"config": arena.config, "engine": engine_code_hash(), "tracks": arena.tracks}).encode("utf-8")

    def rules(query: dict[str, list[str]]) -> bytes:
        """Answer ``rules.json?rays=-45,0,45`` for a model with those distance sensors."""

        return json.dumps(arena.rules([float(angle) for angle in query.get("rays", [""])[0].split(",")])).encode("utf-8")

    async def connect(peer: Any) -> None:
        if urlsplit(peer.request.path).path == LAPS_PATH:
            await _receive_lap(peer, save_lap)
        else:
            await arena.serve_peer(peer)

    async with serve(
        connect,
        host,
        port,
        process_request=static_responder(web_root, index, {"game.json": lambda _query: game, "rules.json": rules}, private),
        max_size=MAX_MESSAGE_BYTES,
        max_queue=4,
        server_header="synapse-arena",
    ) as server:
        if ready is not None:
            ready(server.sockets[0].getsockname()[1])
        await asyncio.Future()


__all__ = ["ARENA_PATH", "Arena", "ArenaError", "LAPS_PATH", "MAX_MESSAGE_BYTES", "serve_arena"]
