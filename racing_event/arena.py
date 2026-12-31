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
FORWARDED = ("Cf-Connecting-Ip", "X-Forwarded-For", "Forwarded")  # What tunnels and proxies add to a request.
LAPS_PATH = "/laps/v1"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # No look-alike characters.
CODE_LENGTH = 5
MAX_NAME = 20
MAX_ROOMS = 25
MAX_CONNECTIONS = MAX_ROOMS * MAX_ENTRANTS
DRIVE_START_S = 8.0  # Time to load the track before the lights go out.
DRIVE_LIMIT_S = 600.0
DRIVE_GRACE_S = 90.0  # What the others get once the first driver has finished.
DRIVE_SLACK_S = 5.0  # How much faster than our clock a reported time may be.
CAR_FIELDS = 5  # x, y, heading, speed and steering angle, as in recorded laps.
MAX_CAR_VALUE = 1e6
CARS_WAIT_S = 1 / 30  # How long a car's state waits for the others', to travel in one message.
LAP_WAIT_S = 10.0  # How long the next part of a lap may take to arrive.
MAX_MESSAGE_BYTES = 4096
MESSAGES_PER_S = 40  # More than twice what a race needs...
MESSAGE_BURST = 120  # ...and room for what piles up on an uneven connection.
MAX_STATES = 10_000  # Of one car in one race, which is more than its time limit allows.
RETURN_S = 30.0  # How long the seat of a player whose connection dropped stays free.
CLOSE_S = 1.0  # How long a connection that we close may take to agree; a flooding one never does.
PING_S = 10.0  # How often, and for how long, a silent connection is checked.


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


class Allowance:
    """How many messages a connection may still send. It refills with time."""

    def __init__(self, now: float):
        self.left, self.at = float(MESSAGE_BURST), now

    def take(self, now: float) -> bool:
        self.left = min(MESSAGE_BURST, self.left + (now - self.at) * MESSAGES_PER_S) - 1
        self.at = now
        return self.left >= 0


@dataclass(eq=False)
class Player:
    peer: Peer
    player_id: str
    name: str
    automatic: bool = False
    """Whether a model drives this player's car, in the player's own browser."""

    points: int = 0
    key: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    """The player's secret, to return with after the connection dropped."""

    heard_at: float = 0.0
    away_s: float = 0.0
    """Time without a connection in this race: a finish may be reported that much later."""

    removal: asyncio.TimerHandle | None = None
    """Set while the player's connection is lost."""


@dataclass(eq=False)
class Drive:
    """A race in progress."""

    run_id: str
    track_id: str
    names: dict[str, str]
    starts_at: float
    timer: asyncio.TimerHandle
    times: dict[str, float | None] = field(default_factory=dict)
    """Lap times of those who are done; None for a driver who gave up."""

    cars: dict[str, list[list[float]]] = field(default_factory=dict)
    """Every state of each car so far."""

    seen: dict[str, dict[str, int]] = field(default_factory=dict)
    """How many of each car's states a driver has been sent."""

    sending: bool = False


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
        dropped = False
        clock = asyncio.get_running_loop().time
        allowance = Allowance(clock())
        try:
            async for raw in socket:
                if member is not None and member.peer is not peer:
                    return  # The player is back on a newer connection.
                if not allowance.take(clock()):
                    await socket.close(code=1008, reason="too many messages")
                    return
                try:
                    message = json.loads(raw)
                    if not isinstance(message, dict):
                        raise ArenaError("Messages must be JSON objects")
                    if member is not None:
                        member.heard_at = clock()
                        self.player_message(member, message)
                    elif message.get("type") == "join":
                        member = self.join(peer, message)
                    elif message.get("type") == "return":
                        member = self.come_back(peer, message)
                    else:
                        raise ArenaError("Join a room first")
                except ArenaError as exc:
                    peer.send({"type": "error", "message": str(exc)})
                except (ValueError, TypeError, LookupError, RecursionError):
                    await socket.close(code=1008, reason="invalid message")
                    return
        except ConnectionClosed:
            dropped = True  # Closing the page ends the loop without an error.
        finally:
            if member is not None and member.peer is peer:
                if dropped:
                    self.keep_seat(member)
                else:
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
        player = Player(peer, str(next(self.ids)), name, heard_at=asyncio.get_running_loop().time())
        room.players.append(player)
        peer.send({
            "type": "welcome",
            "player_id": player.player_id,
            "key": player.key,
            "return_s": RETURN_S,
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
        if player.removal is not None:
            player.removal.cancel()
        room.players.remove(player)
        if room.players:
            self.finish_driver(room, player, None)
            self.announce(room)
            return
        if room.drive is not None:
            room.drive.timer.cancel()
        del self.rooms[room.code]

    def keep_seat(self, player: Player) -> None:
        """Give a player whose connection dropped some time to return."""

        player.removal = asyncio.get_running_loop().call_later(RETURN_S, self.leave, player)
        self.announce(self.room_of(player))

    def come_back(self, peer: Peer, message: dict[str, Any]) -> Player:
        """Give a player's seat to a new connection, and tell it what it missed.

        The message has the ``run_id`` of the race it knows, and how many states it has of each car.
        """

        player = next((p for room in self.rooms.values() for p in room.players if p.key == message.get("key")), None)
        if player is None:
            raise ValueError("no such player")
        had = message.get("cars")
        if not isinstance(had, dict) or not all(type(n) is int and n >= 0 for n in had.values()):
            raise ValueError("invalid count of states")
        now = asyncio.get_running_loop().time()
        if player.removal is not None:
            player.removal.cancel()
        player.away_s += now - player.heard_at
        player.peer, player.removal, player.heard_at = peer, None, now
        room = self.room_of(player)
        drive = room.drive if room.drive is not None and player.player_id in room.drive.names else None
        peer.send({
            "type": "returned",
            "run_id": drive and drive.run_id,
            "states": len(drive.cars.get(player.player_id, ())) if drive else 0,
        })
        if drive is not None:
            known = message.get("run_id") == drive.run_id
            if not known:
                self.send_drive(drive, player)
            drive.seen[player.player_id] = had if known else {}
            self.send_new_cars(drive, player)
            for key, seconds in drive.times.items():
                peer.send({"type": "finished", "id": key, "time": seconds})
        self.announce(room)
        return player

    def player_message(self, player: Player, message: dict[str, Any]) -> None:
        room, kind = self.room_of(player), message.get("type")
        if kind == "cars":
            self.relay_cars(room, player, message.get("cars"))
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
        room.drive = drive = Drive(
            run_id=secrets.token_hex(8),
            track_id=room.track_id,
            names={p.player_id: f"{p.name} (model)" if p.automatic else p.name for p in room.players},
            starts_at=loop.time() + DRIVE_START_S,
            timer=loop.call_later(DRIVE_START_S + DRIVE_LIMIT_S, self.end_drive, room),
        )
        for player in room.players:
            player.away_s = 0.0
            self.send_drive(drive, player)

    def send_drive(self, drive: Drive, player: Player) -> None:
        """Tell a driver about the race. For one who returns, it may have started already."""

        player.peer.send({
            "type": "drive", "run_id": drive.run_id, "track": drive.track_id,
            "starts_in_s": round(drive.starts_at - asyncio.get_running_loop().time(), 3),
            "entrants": [{"id": key, "name": name} for key, name in drive.names.items()],
        })

    def relay_cars(self, room: Room, player: Player, states: Any) -> None:
        """Take the next states of a player's car, for everybody else in the race."""

        if not isinstance(states, list) or not all(
            isinstance(car, list) and len(car) == CAR_FIELDS
            and all(type(value) in (int, float) and -MAX_CAR_VALUE <= value <= MAX_CAR_VALUE for value in car)
            for car in states
        ):
            raise ValueError("invalid car states")
        drive = room.drive
        if drive is None or player.player_id not in drive.names or player.player_id in drive.times:
            return  # They were on their way when the race ended.
        known = drive.cars.setdefault(player.player_id, [])
        if len(known) + len(states) > MAX_STATES:
            raise ValueError("too many car states")
        known.extend(states)
        if not drive.sending:
            drive.sending = True
            asyncio.get_running_loop().call_later(CARS_WAIT_S, self.send_cars, room)

    def send_cars(self, room: Room) -> None:
        """Send every driver the new states of the others."""

        if room.drive is None:
            return
        room.drive.sending = False
        for player in room.players:
            if player.player_id in room.drive.names:
                self.send_new_cars(room.drive, player)

    def send_new_cars(self, drive: Drive, player: Player) -> None:
        """Send a driver the others' states it has not had, in order: each one stands for a moment of the race."""

        seen = drive.seen.setdefault(player.player_id, {})
        cars = {
            key: states[seen.get(key, 0):] for key, states in drive.cars.items()
            if key != player.player_id and len(states) > seen.get(key, 0)
        }
        if cars:
            player.peer.send({"type": "cars", "cars": cars})
            seen.update({key: len(drive.cars[key]) for key in cars})

    def finish_driver(self, room: Room, player: Player, seconds: Any) -> None:
        """Record a driver's lap time, or None for giving up."""

        drive, key = room.drive, player.player_id
        if seconds is not None and (type(seconds) not in (int, float) or not 0 < seconds <= MAX_CAR_VALUE):
            raise ValueError("invalid lap time")
        if drive is None or key not in drive.names or key in drive.times:
            return
        loop = asyncio.get_running_loop()
        if seconds is not None:
            seconds = max(seconds, loop.time() - drive.starts_at - player.away_s - DRIVE_SLACK_S)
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
                {
                    "id": p.player_id, "name": p.name, "automatic": p.automatic, "points": p.points,
                    "away": p.removal is not None,
                }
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

    def answer(connection: Any, request: Any, query: str, path: str) -> Response:
        name = path.lstrip("/") or index
        kind = content_type(name)
        status, reason = 200, "OK"
        try:
            if name in private and not _on_this_computer(connection, request):
                status, reason, kind, body = 403, "Forbidden", content_type(""), b"Only for the computer that runs the game\n"
            elif make := documents.get(name) or private.get(name):
                body = make(parse_qs(query))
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
        address, _, query = request.path.partition("?")
        path = unquote(address)
        if path in (ARENA_PATH, LAPS_PATH):
            if len(connection.server.connections) < MAX_CONNECTIONS:
                return None
            return connection.respond(503, "The arena is full; try again soon\n")
        return await asyncio.to_thread(answer, connection, request, query, path)  # Races go on meanwhile.

    return respond


def _on_this_computer(connection: Any, request: Any) -> bool:
    """Tell whether a request was made on this computer.

    A public tunnel also connects from this computer, but keeps the public name in Host and says whom it speaks for.
    """

    if any(name in request.headers for name in FORWARDED):
        return False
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
        ping_interval=PING_S,
        ping_timeout=PING_S,
        close_timeout=CLOSE_S,
        server_header="synapse-arena",
    ) as server:
        if ready is not None:
            ready(server.sockets[0].getsockname()[1])
        await asyncio.Future()


__all__ = ["ARENA_PATH", "Arena", "ArenaError", "LAPS_PATH", "MAX_MESSAGE_BYTES", "serve_arena"]
