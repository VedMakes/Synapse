"""Build the public tracks from their source outlines.

``tracks/sources`` holds the circuit outlines from ``bacinger/f1-circuits`` and
ground heights sampled evenly along them from NASA SRTM. Each outline is projected
into metres, scaled to its published lap length and fitted with a smooth
centerline whose corners leave room for the road and its runoff. A lap begins where
the outline does, or at the point on it nearest ``start``. Barriers stand
where OpenStreetMap has a wall or fence, or at a set distance without that data.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.track_builder import geometry_data, write_track


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "tracks" / "sources"
OUTPUT_DIR = ROOT / "tracks" / "train"
SPACING_M = 3.0
SMOOTHING_M = 4.0  # Bends shorter than about this are treated as noise in the outline.
HILL_SMOOTHING_M = 60.0  # The height data has a point every 30 m and includes buildings and trees.
CLEARANCE_M = 1.0  # Kept between barriers that face each other.
MAX_RUNOFF_M = 30.0
WALL_SMOOTHING_M = 12.0
ROOM_SHARE = 0.95  # Of the way to where another stretch of road is just as near.
# Penalty weight and step counts of the centerline fit; they affect how fast it settles.
BEND_WEIGHT = 1000.0
FIT_ROUNDS, FIT_STEPS = 60, 100

REFERENCE_TRACKS: dict[str, dict[str, object]] = {
    "monaco": {
        "display_name": "Monaco", "track_width_m": 14.0, "min_runoff_m": 2.0, "runoff_m": 4.0,
        "start": [7.4212652, 43.7350269],  # The outline begins by the casino instead.
    },
    "spa": {"display_name": "Spa-Francorchamps", "track_width_m": 15.0, "min_runoff_m": 5.0, "runoff_m": 5.0},
    "bahrain": {
        "display_name": "Bahrain", "track_width_m": 15.0, "min_runoff_m": 5.0, "runoff_m": 5.0,
        "start": [50.5106034, 26.0338439],  # The outline begins at the finish line, about 230 m before the grid.
    },
}


def project(points: list[list[float]], origin: list[float]) -> np.ndarray:
    """Convert longitudes and latitudes to metres from an origin."""

    lon0, lat0 = origin
    return (np.asarray(points, dtype=np.float64) - (lon0, lat0)) * (111_320.0 * np.cos(np.deg2rad(lat0)), 111_132.0)


def resample(points: np.ndarray, count: int, length: float) -> np.ndarray:
    """Return ``count`` evenly spaced points on the closed path, scaled to ``length``."""

    closed = np.vstack((points, points[0]))
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))))
    targets = np.linspace(0.0, s[-1], count, endpoint=False)
    points = np.column_stack([np.interp(targets, s, axis) for axis in closed.T])
    return points * (length / np.sum(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)))


def bend(points: np.ndarray) -> np.ndarray:
    return np.roll(points, 1, axis=0) - 2.0 * points + np.roll(points, -1, axis=0)


def separation(points: np.ndarray, gap: float) -> np.ndarray:
    """Return the shift that moves stretches of track passing within ``gap`` apart."""

    count = len(points)
    offsets = points[:, None] - points[None]
    distance = np.linalg.norm(offsets, axis=2)
    steps = np.abs(np.arange(count)[:, None] - np.arange(count))
    # Points joined by a bend of this width are the corner itself, not a neighbour.
    distance[np.minimum(steps, count - steps) * SPACING_M < 0.5 * np.pi * gap] = np.inf
    nearest = np.argmin(distance, axis=1)
    index = np.arange(count)
    closest = distance[index, nearest]
    return offsets[index, nearest] * (np.maximum(gap - closest, 0.0) / (2.0 * closest))[:, None]


def fit_centerline(outline: np.ndarray, length: float, corridor: float) -> np.ndarray:
    """Return the smooth closed curve nearest the outline that a corridor can follow.

    Corners keep a radius of at least half the corridor, so its inner edge never
    folds over itself. The bend at each point is bounded, which makes the fit a
    convex problem solved by ADMM; the bending terms are diagonal in Fourier space.
    """

    count = round(length / SPACING_M)
    target = resample(outline, count, length)
    stiffness = (2.0 - 2.0 * np.cos(2.0 * np.pi * np.fft.rfftfreq(count))) ** 2
    response = 1.0 / (1.0 + ((SMOOTHING_M / SPACING_M) ** 4 + BEND_WEIGHT) * stiffness)[:, None]
    points, residual = target, np.zeros_like(target)
    for _ in range(FIT_ROUNDS):
        target = target + separation(points, corridor)
        spacing = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        limit = np.minimum(spacing, np.roll(spacing, 1)) ** 2 / (0.5 * corridor)
        for _ in range(FIT_STEPS):
            wanted = bend(points) + residual
            size = np.linalg.norm(wanted, axis=1)
            allowed = wanted * np.minimum(1.0, limit / np.maximum(size, 1.0e-12))[:, None]
            residual = wanted - allowed
            pull = target + BEND_WEIGHT * bend(allowed - residual)
            points = np.fft.irfft(np.fft.rfft(pull, axis=0) * response, count, axis=0)
    # Fill in the smooth curve between the points, so that evening them out adds no kinks.
    dense = np.fft.irfft(np.fft.rfft(points, axis=0), 16 * count, axis=0)
    return resample(dense, count, length)


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def wall_distance(points: np.ndarray, sideways: np.ndarray, walls: list[np.ndarray]) -> np.ndarray:
    """Return how far each point is from the first wall in its sideways direction, or infinity."""

    start = np.vstack([wall[:-1] for wall in walls])
    along = np.vstack([wall[1:] for wall in walls]) - start
    offset, ray = start - points[:, None], sideways[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = cross(offset, along) / cross(ray, along)
        place = cross(offset, ray) / cross(ray, along)
    return np.min(np.where((distance > 0.0) & (place >= 0.0) & (place <= 1.0), distance, np.inf), axis=1)


def room(points: np.ndarray, sideways: np.ndarray) -> np.ndarray:
    """Return how far one can go sideways from each point before another point is nearer.

    Barriers within this distance never cross, neither in a corner nor between two stretches of road.
    """

    offset = points - points[:, None]
    reach = np.sum(offset * sideways[:, None], axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.min(np.where(reach > 1.0e-9, np.sum(offset**2, axis=2) / (2.0 * reach), np.inf), axis=1)


def runoff_widths(points: np.ndarray, half_width: float, least: float, usual: float, walls: list[np.ndarray]) -> np.ndarray:
    """Return the (left, right) space between road and barrier at each point."""

    count = len(points)
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    left = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    blur = np.exp(-2.0 * (np.pi * WALL_SMOOTHING_M / SPACING_M * np.fft.rfftfreq(count)) ** 2)
    nearby = (np.arange(count)[:, None] + np.arange(-7, 8)) % count
    sides = []
    for sideways in (left, -left):
        width = np.full(count, usual)
        if walls:
            width = wall_distance(points, sideways, walls) - half_width
            width = np.clip(np.median(width[nearby], axis=1), least, MAX_RUNOFF_M)  # Skips gates and stray fences.
            width = np.fft.irfft(np.fft.rfft(width) * blur, count)
        sides.append(np.minimum(width, ROOM_SHARE * room(points, sideways) - half_width))
    return np.column_stack(sides)


def height_profile(samples: np.ndarray, count: int, length: float) -> np.ndarray:
    """Return ``count`` smooth heights above the lowest point, from samples spread evenly over the lap."""

    waves = np.fft.rfft(samples) * np.exp(-2.0 * (np.pi * HILL_SMOOTHING_M * np.arange(len(samples) // 2 + 1) / length) ** 2)
    heights = np.fft.irfft(waves, count) * (count / len(samples))
    return np.round(heights - np.min(heights), 3)


def build_track(track_id: str) -> dict[str, object]:
    spec = REFERENCE_TRACKS[track_id]
    source = json.loads((SOURCE_DIR / f"{track_id}.geojson").read_text(encoding="utf-8"))["features"][0]
    name, length = source["properties"]["Name"], float(source["properties"]["length"])
    width, runoff = float(spec["track_width_m"]), float(spec["min_runoff_m"])  # type: ignore[arg-type]
    coordinates = source["geometry"]["coordinates"]
    outline = project(coordinates[:-1], coordinates[0])
    centerline = fit_centerline(
        outline, length, width + 2.0 * runoff + CLEARANCE_M
    )
    samples = np.asarray(json.loads((SOURCE_DIR / f"{track_id}_heights.json").read_text(encoding="utf-8")))[:, 2]
    height = height_profile(samples, len(centerline), length)
    walls_path = SOURCE_DIR / f"{track_id}_walls.json"
    walls = json.loads(walls_path.read_text(encoding="utf-8")) if walls_path.exists() else []
    scale = length / np.sum(np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1))
    walls = [project(wall, coordinates[0]) * scale for wall in walls]
    start = project(spec.get("start", coordinates[0]), coordinates[0]) * scale  # type: ignore[arg-type]
    first = np.argmin(np.linalg.norm(centerline - start, axis=1))
    centerline, height = np.roll(centerline, -first, axis=0), np.roll(height, -first)
    runoffs = runoff_widths(centerline, 0.5 * width, runoff, float(spec["runoff_m"]), walls)  # type: ignore[arg-type]
    return geometry_data(centerline, height, width, runoffs, {
        "id": track_id,
        "display_name": spec["display_name"],
        "source_note": (
            f"Derived from the public {name} outline in bacinger/f1-circuits (MIT) and "
            "NASA SRTM heights (public domain)"
            f"{', with barriers from OpenStreetMap contributors (ODbL)' if walls else ''}; "
            "smoothed, scaled, widened, and bounded by SYNAPSE."
        ),
        "source_url": "https://github.com/bacinger/f1-circuits",
        "source_license": "MIT",
        "reference_length_m": length,
    })


if __name__ == "__main__":
    for track_id in REFERENCE_TRACKS:
        path = OUTPUT_DIR / f"{track_id}.json"
        track = write_track(build_track(track_id), path)
        print(f"{path}: {track.length:.3f} m, min radius {track.meta['minimum_radius_m']:.2f} m, "
              f"{np.ptp(track.height):.0f} m of climb")
