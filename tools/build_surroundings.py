"""Build ``renderer/surroundings.js``: the buildings, towers, shore, piers, tunnels, pools and hills around each circuit.

``tracks/sources/*_map.json`` holds building and round tower outlines, coastlines, piers, pools and tunnels over the road from OpenStreetMap,
and ``*_land.json`` ground heights from NASA SRTM. Our roads are wider than the real ones, so
outlines move back behind the barriers. Buildings step up with their distance from the road, and
none hides the road ahead from a driver. This is scenery only; the simulator never reads it.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.build_reference_tracks import SOURCE_DIR, OUTPUT_DIR, project

OUTPUT = Path(__file__).resolve().parents[1] / "renderer" / "surroundings.js"
RANGE_M = 280.0  # Buildings further from the road are left out.
GAP_M = 2.5  # Between a barrier and a building.
MAX_SHIFT_M = 9.0
EDGE_M = 4.0
MIN_AREA_M2 = 40.0
MIN_HEIGHT_M = 4.0
ROADSIDE_HEIGHT_M, HEIGHT_PER_M, INFIELD_HEIGHT_M = 9.0, 0.4, 12.0
UNKNOWN_HEIGHT_M = (8.0, 20.0)
EYE_BACK_M, EYE_UP_M = 9.0, 3.6  # The chase camera.
LOOK_AHEAD_M = (40.0, 80.0, 120.0)
HILL_FROM_M = 90.0  # Nearer land follows the road's own height.
OFFSHORE_M = 9000.0
YACHT_SPACING_M = 9.0
YACHT_RANGE_M = 320.0
POOL_RANGE_M = 60.0


def inside(ring: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return which points lie inside a closed ring."""

    a, b = ring[:, None], np.roll(ring, -1, axis=0)[:, None]
    crosses = (a[..., 1] > points[:, 1]) != (b[..., 1] > points[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[..., 0] + (b[..., 0] - a[..., 0]) * (points[:, 1] - a[..., 1]) / (b[..., 1] - a[..., 1])
    return np.sum(crosses & (points[:, 0] < at), axis=0) % 2 == 1


def area(ring: np.ndarray) -> float:
    x, y = ring.T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def densify(ring: np.ndarray) -> np.ndarray:
    parts = []
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        steps = max(1, int(np.ceil(np.linalg.norm(b - a) / EDGE_M)))
        parts.append(a + (b - a) * (np.arange(steps) / steps)[:, None])
    return np.vstack(parts)


def simplify(line: np.ndarray, tolerance: float) -> np.ndarray:
    """Drop the points of an open line that lie within ``tolerance`` of it anyway (Douglas-Peucker)."""

    if len(line) < 3:
        return line
    along = line[-1] - line[0]
    length = np.linalg.norm(along)
    offset = line - line[0]
    away = np.abs(along[0] * offset[:, 1] - along[1] * offset[:, 0]) / length if length > 1e-6 else np.linalg.norm(offset, axis=1)
    far = int(np.argmax(away))
    if away[far] <= tolerance:
        return line[[0, -1]]
    return np.vstack((simplify(line[: far + 1], tolerance)[:-1], simplify(line[far:], tolerance)))


class Corridor:
    """The road and its barriers."""

    def __init__(self, track: dict) -> None:
        self.points = np.asarray(track["centerline"])
        self.height = np.asarray(track["height"])
        sides = [np.linalg.norm(np.asarray(track[side]) - self.points, axis=1) for side in ("barrier_left", "barrier_right")]
        self.verge = np.max(sides, axis=0)

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each point's distance outside the barriers, and the index of the road point there."""

        room = np.linalg.norm(points[:, None] - self.points, axis=2) - self.verge
        index = np.argmin(room, axis=1)
        return room[np.arange(len(points)), index], index

    def set_back(self, ring: np.ndarray) -> np.ndarray | None:
        """Move an outline behind the barriers, or return None where it stands on the road."""

        start = ring = densify(ring)
        for _ in range(4):
            room, index = self.nearest(ring)
            away = ring - self.points[index]
            away /= np.maximum(np.linalg.norm(away, axis=1), 1e-6)[:, None]
            ring = ring + away * np.maximum(GAP_M - room, 0.0)[:, None]
        if np.max(np.linalg.norm(ring - start, axis=1)) > MAX_SHIFT_M or np.min(self.nearest(ring)[0]) < 0.8 * GAP_M:
            return None
        if np.any(inside(ring, self.points)):
            return None
        ring = simplify(np.vstack((ring, ring[0])), 0.4)[:-1]
        return ring if len(ring) >= 3 and abs(area(ring)) >= MIN_AREA_M2 else None


def sight_lines(road: Corridor, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Return points on the lines from the chase camera to the road ahead, all around the lap, and their heights."""

    ahead = np.roll(road.points, -1, axis=0) - np.roll(road.points, 1, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    eye = np.column_stack((road.points - EYE_BACK_M * ahead, road.height + EYE_UP_M))
    lines = []
    for distance in LOOK_AHEAD_M:
        shift = round(distance / spacing)
        target = np.roll(np.column_stack((road.points, road.height)), -shift, axis=0)
        for t in np.arange(0.0, 1.0, 3.0 / distance):
            lines.append((eye + (target - eye) * t)[::2])
    points = np.vstack(lines)
    return points[:, :2], points[:, 2]


def place_buildings(entries: list, to_metres, road: Corridor, spacing: float) -> list[tuple[float, np.ndarray]]:
    rng = np.random.default_rng(5)
    sight, sight_height = sight_lines(road, spacing)
    buildings = []
    for height, outline in entries:
        usual = rng.uniform(*UNKNOWN_HEIGHT_M)
        ring = to_metres(outline)
        if np.min(road.nearest(ring)[0]) > RANGE_M or (ring := road.set_back(ring)) is None:
            continue
        room, index = road.nearest(ring)
        ground = float(road.height[index[np.argmin(room)]])
        limit = ROADSIDE_HEIGHT_M + HEIGHT_PER_M * float(np.min(room))
        if inside(road.points, ring.mean(axis=0)[None])[0]:
            limit = min(limit, INFIELD_HEIGHT_M)
        height = min(height or usual, limit)
        box = np.all((sight > ring.min(axis=0)) & (sight < ring.max(axis=0)), axis=1)
        hidden = inside(ring, sight[box])
        if np.any(hidden):
            height = min(height, float(np.min(sight_height[box][hidden])) - ground - 0.5)
        if height >= MIN_HEIGHT_M:
            buildings.append((height, ring if area(ring) > 0 else ring[::-1]))
    return buildings


def shoreline(lines: list, to_metres) -> np.ndarray:
    """Join coastlines, which keep the sea on their right, and return the outline of the open sea."""

    chains = [to_metres(line).tolist() for line in lines]
    joined = True
    while joined:
        joined = False
        for chain in chains:
            follower = next((other for other in chains if other is not chain and np.allclose(chain[-1], other[0], atol=0.1)), None)
            if follower is not None:
                chain.extend(follower[1:])
                chains.remove(follower)
                joined = True
                break
    coast = simplify(np.asarray(max(chains, key=len)), 1.0)
    along = coast[-1] - coast[0]
    along /= np.linalg.norm(along)
    offshore = np.array([along[1], -along[0]])
    corners = [coast[-1] + along * OFFSHORE_M, coast[-1] + (along + offshore) * OFFSHORE_M,
               coast[0] + (offshore - along) * OFFSHORE_M, coast[0] - along * OFFSHORE_M]
    return np.vstack((coast, corners))


def moor_yachts(piers: list[np.ndarray], sea: np.ndarray, road: Corridor) -> list[list[float]]:
    """Return ``[x, y, heading, length]`` of yachts lying across the edges of piers and quays."""

    rng = np.random.default_rng(3)
    yachts: list[list[float]] = []
    taken: list[np.ndarray] = []
    quay = sea[:-4]
    edges = [edge for ring in piers for edge in zip(ring, np.roll(ring, -1, axis=0))] + list(zip(quay[:-1], quay[1:]))
    for a, b in edges:
        length = float(np.linalg.norm(b - a))
        along = (b - a) / max(length, 1e-6)
        for distance in np.arange(YACHT_SPACING_M / 2, length, YACHT_SPACING_M):
            for side in (1.0, -1.0):
                size = float(rng.uniform(9.0, 20.0))
                out = side * np.array([along[1], -along[0]])
                foot = a + along * distance
                hull = foot + out * np.linspace(1.5, size + 1.5, 7)[:, None]
                hull = np.vstack((hull, hull + 2.5 * along, hull - 2.5 * along))
                if rng.random() < 0.25 or road.nearest(hull)[0].min() > YACHT_RANGE_M or road.nearest(hull)[0].min() < 6.0:
                    continue
                if not np.all(inside(sea, hull)) or any(np.any(inside(pier, hull)) for pier in piers):
                    continue
                if taken and np.min(np.linalg.norm(np.vstack(taken)[:, None] - hull, axis=2)) < 2.5:
                    continue
                taken.append(hull)
                x, y = foot + out * (size / 2 + 1.5)
                yachts.append([x, y, float(np.arctan2(out[1], out[0])), size])
    return yachts


def cover_road(line: np.ndarray, sea: np.ndarray, road: Corridor, s: np.ndarray) -> dict[str, object]:
    """Return the stretch of the lap that a real tunnel covers, and its side towards the sea."""

    index = np.argmin(np.linalg.norm(line[:, None] - road.points, axis=2), axis=1)
    first, last = int(index.min()), int(index.max())
    ahead = road.points[last] - road.points[first]
    to_shore = sea[:-4][:, None] - road.points[first:last]
    shore = to_shore.reshape(-1, 2)[np.argmin(np.linalg.norm(to_shore, axis=2))]
    side = "barrier_left" if ahead[0] * shore[1] - ahead[1] * shore[0] > 0 else "barrier_right"
    return {"from": round(float(s[first]), 1), "to": round(float(s[last]), 1), "open": side}


def numbers(values) -> list:
    return np.round(np.asarray(values), 1).tolist()


def build(track_id: str) -> dict[str, list]:
    track = json.loads((OUTPUT_DIR / f"{track_id}.json").read_text(encoding="utf-8"))
    source = json.loads((SOURCE_DIR / f"{track_id}.geojson").read_text(encoding="utf-8"))["features"][0]
    coordinates = source["geometry"]["coordinates"]
    outline = project(coordinates, coordinates[0])
    scale = float(source["properties"]["length"]) / np.sum(np.linalg.norm(np.diff(outline, axis=0), axis=1))
    entries = json.loads((SOURCE_DIR / f"{track_id}_map.json").read_text(encoding="utf-8"))

    def to_metres(points: list) -> np.ndarray:
        return project(points, coordinates[0]) * scale

    road = Corridor(track)
    result = {"buildings": [[round(height, 1), *numbers(ring.ravel())]
                            for height, ring in place_buildings(entries["buildings"], to_metres, road, track["s"][1])]}
    if "towers" in entries:
        result["towers"] = []
        for height, outline in entries["towers"]:
            ring = to_metres(outline)
            middle = (ring.min(axis=0) + ring.max(axis=0)) / 2
            result["towers"].append(numbers([*middle, np.mean(np.linalg.norm(ring - middle, axis=1)), height]))
    if entries["coast"]:
        sea = shoreline(entries["coast"], to_metres)
        piers = [to_metres(pier) for pier in entries["piers"]]
        piers = [pier for pier in piers if np.min(road.nearest(pier)[0]) < YACHT_RANGE_M and np.min(road.nearest(pier)[0]) > 0]
        result |= {"sea": numbers(sea), "piers": [numbers(pier) for pier in piers],
                   "yachts": [[*numbers(yacht[:2]), round(yacht[2], 2), round(yacht[3], 1)] for yacht in moor_yachts(piers, sea, road)]}
        result["tunnels"] = [cover_road(to_metres(line), sea, road, np.asarray(track["s"])) for line in entries["tunnels"]]
    pools = [road.set_back(pool) for pool in map(to_metres, entries.get("pools", []))
             if np.min(road.nearest(pool)[0]) < POOL_RANGE_M]
    result["pools"] = [numbers(pool if area(pool) > 0 else pool[::-1]) for pool in pools if pool is not None]
    land_path = SOURCE_DIR / f"{track_id}_land.json"
    if land_path.exists():
        land = np.asarray(json.loads(land_path.read_text(encoding="utf-8")))
        samples = np.asarray(json.loads((SOURCE_DIR / f"{track_id}_heights.json").read_text(encoding="utf-8")))
        points = to_metres(land[:, :2])
        height = land[:, 2] - (np.mean(samples[:, 2]) - np.mean(road.height))
        keep = (road.nearest(points)[0] > HILL_FROM_M) & ~inside(sea, points)
        result["hills"] = numbers(np.column_stack((points, height))[keep])
    return result


if __name__ == "__main__":
    lines = ["/* Generated by tools/build_surroundings.py from © OpenStreetMap contributors (ODbL) and NASA SRTM data. Do not edit. */",
             "", "export const SURROUNDINGS = {"]
    for path in sorted(SOURCE_DIR.glob("*_map.json")):
        track_id = path.name.removesuffix("_map.json")
        surroundings = build(track_id)
        print(track_id, {name: len(items) for name, items in surroundings.items()})
        lines.append(f"  {track_id}: {{")
        for name, items in surroundings.items():
            lines += [f"    {name}: [", *(f"      {json.dumps(item, separators=(',', ':'))}," for item in items), "    ],"]
        lines.append("  },")
    OUTPUT.write_text("\n".join([*lines, "};", ""]), encoding="utf-8")
