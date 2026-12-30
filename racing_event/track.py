"""Validated track geometry loading, projection, footprint checks, and rays.

The JSON format is deliberately small.  Every polyline is an implicit closed
loop: its last point is unique and the segment from the last point back to the
first point is part of the geometry.  The Python implementation is the
authoritative interpretation of that format.

Every query broadcasts: a position has shape ``(..., 2)``, headings, angles and
arclengths have shape ``(...)``, and results keep those leading dimensions.
One car and a batch of cars therefore share a single implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path
import re
from typing import Any, NamedTuple

import numpy as np


_GEOMETRY_VERSION = "1.0"
_EPS = 1.0e-9
_CELL_M = 10.0  # Smallest cell of the maps that find nearby segments.
_NEAR_ROAD_M = 25.0  # Positions farther than this from the centerline take the slow, full search.
_TRACK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MAX_TRACK_ID_LENGTH = 64


def _validate_track_id(value: Any, *, label: str = "track_id") -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    if len(value) > _MAX_TRACK_ID_LENGTH:
        raise ValueError(f"{label} must be at most {_MAX_TRACK_ID_LENGTH} characters")
    if ".." in value or _TRACK_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{label} contains unsafe characters; use only letters, digits, '.', '_' or '-' "
            "after an initial letter or digit"
        )
    return value


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _cross_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _wrap_angle(angle: Any) -> Any:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _finite(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _positions(value: Any, name: str) -> np.ndarray:
    result = _finite(value, name)
    if result.shape[-1:] != (2,):
        raise ValueError(f"{name} must have shape (..., 2)")
    return result


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized inclusive point-in-polygon for a simple closed polygon."""

    starts = polygon
    ends = np.roll(polygon, -1, axis=0)
    delta = ends - starts
    point_delta = points[:, None, :] - starts[None, :, :]
    cross = delta[None, :, 0] * point_delta[:, :, 1] - delta[None, :, 1] * point_delta[:, :, 0]
    scale = np.maximum(1.0, np.linalg.norm(delta, axis=1))[None, :]
    on_segment = (
        (np.abs(cross) <= _EPS * scale * scale)
        & (points[:, None, 0] >= np.minimum(starts[:, 0], ends[:, 0])[None, :] - _EPS * scale)
        & (points[:, None, 0] <= np.maximum(starts[:, 0], ends[:, 0])[None, :] + _EPS * scale)
        & (points[:, None, 1] >= np.minimum(starts[:, 1], ends[:, 1])[None, :] - _EPS * scale)
        & (points[:, None, 1] <= np.maximum(starts[:, 1], ends[:, 1])[None, :] + _EPS * scale)
    )
    above_start = starts[None, :, 1] > points[:, None, 1]
    above_end = ends[None, :, 1] > points[:, None, 1]
    crosses_ray = above_start != above_end
    with np.errstate(divide="ignore", invalid="ignore"):
        intersection_x = (delta[None, :, 0] * (points[:, None, 1] - starts[None, :, 1]) / delta[None, :, 1]) + starts[None, :, 0]
    inside = np.count_nonzero(crosses_ray & (points[:, None, 0] < intersection_x), axis=1) % 2 == 1
    return inside | np.any(on_segment, axis=1)


def _ring_contains(container: np.ndarray, ring: np.ndarray) -> bool:
    """Return whether ``container`` encloses ``ring``, given that they never touch."""

    return bool(_points_in_polygon(ring[:1], container)[0])


def _overlapping_boxes(
    first_start: np.ndarray, first_end: np.ndarray, second_start: np.ndarray, second_end: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return index pairs of the segments whose bounding boxes come within ``margin``."""

    first_low, first_high = np.minimum(first_start, first_end) - margin, np.maximum(first_start, first_end) + margin
    second_low, second_high = np.minimum(second_start, second_end), np.maximum(second_start, second_end)
    order = np.argsort(second_low[:, 0])
    sorted_low = second_low[order, 0]
    widest = np.max(second_high[:, 0] - second_low[:, 0])
    begin = np.searchsorted(sorted_low, first_low[:, 0] - widest, side="left")
    counts = np.searchsorted(sorted_low, first_high[:, 0], side="right") - begin
    first_index = np.repeat(np.arange(len(first_start)), counts)
    within = np.arange(len(first_index)) - np.repeat(np.cumsum(counts) - counts, counts)
    second_index = order[np.repeat(begin, counts) + within]
    overlap = np.all(
        (first_low[first_index] <= second_high[second_index]) & (second_low[second_index] <= first_high[first_index]),
        axis=1,
    )
    return first_index[overlap], second_index[overlap]


def _edge_contacts(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return index pairs of the closed-polyline edges that touch or cross.

    Containment is intentionally not a contact here.  The geometry is made of
    nested rings, so containment is expected between several pairs.
    """

    first_end, second_end = np.roll(first, -1, axis=0), np.roll(second, -1, axis=0)
    first_length = np.linalg.norm(first_end - first, axis=1)
    second_length = np.linalg.norm(second_end - second, axis=1)
    margin = _EPS * max(1.0, float(np.max(first_length)), float(np.max(second_length)))
    i, j = _overlapping_boxes(first, first_end, second, second_end, margin)
    scale = np.maximum(1.0, np.maximum(first_length[i], second_length[j]))
    tolerance, point_tolerance = _EPS * scale * scale, _EPS * scale

    a, b, c, d = first[i], first_end[i], second[j], second_end[j]
    orientation_1 = _cross_rows(b - a, c - a)
    orientation_2 = _cross_rows(b - a, d - a)
    orientation_3 = _cross_rows(d - c, a - c)
    orientation_4 = _cross_rows(d - c, b - c)
    proper = (
        (((orientation_1 > tolerance) & (orientation_2 < -tolerance)) | ((orientation_1 < -tolerance) & (orientation_2 > tolerance)))
        & (((orientation_3 > tolerance) & (orientation_4 < -tolerance)) | ((orientation_3 < -tolerance) & (orientation_4 > tolerance)))
    )

    def on_segment(points: np.ndarray, starts: np.ndarray, ends: np.ndarray, orientations: np.ndarray) -> np.ndarray:
        inside = (points >= np.minimum(starts, ends) - point_tolerance[:, None]) & (
            points <= np.maximum(starts, ends) + point_tolerance[:, None]
        )
        return (np.abs(orientations) <= tolerance) & np.all(inside, axis=1)

    touching = (
        on_segment(c, a, b, orientation_1)
        | on_segment(d, a, b, orientation_2)
        | on_segment(a, c, d, orientation_3)
        | on_segment(b, c, d, orientation_4)
    )
    contact = proper | touching
    return i[contact], j[contact]


class Projection(NamedTuple):
    """Nearest centerline point for each queried position."""

    s: np.ndarray
    distance: np.ndarray
    lateral_offset: np.ndarray
    heading: np.ndarray
    slope: np.ndarray  # Climb of the road per metre along x and y.


class EdgeStatus(NamedTuple):
    """Contact between each car footprint and the track edges."""

    on_grass: np.ndarray  # At least one corner of the car is beyond the white lines.
    off_track: np.ndarray  # All four corners are.
    barrier_contact: np.ndarray
    boundary_excess: np.ndarray


class _Segments(NamedTuple):
    """Line segments stored by coordinate for elementwise arithmetic."""

    start_x: np.ndarray
    start_y: np.ndarray
    end_x: np.ndarray
    end_y: np.ndarray
    dx: np.ndarray
    dy: np.ndarray

    @classmethod
    def from_rings(cls, *rings: np.ndarray) -> "_Segments":
        starts = np.concatenate(rings)
        ends = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])
        return cls(*starts.T.copy(), *ends.T.copy(), *(ends - starts).T.copy())

    def distance_squared(self, position: np.ndarray) -> np.ndarray:
        """Return the squared distance from each position to every segment."""

        from_start_x = position[..., 0, None] - self.start_x
        from_start_y = position[..., 1, None] - self.start_y
        length_squared = np.maximum(self.dx * self.dx + self.dy * self.dy, _EPS)
        fraction = np.clip((from_start_x * self.dx + from_start_y * self.dy) / length_squared, 0.0, 1.0)
        offset_x = from_start_x - fraction * self.dx
        offset_y = from_start_y - fraction * self.dy
        return offset_x * offset_x + offset_y * offset_y

    def touch_rectangle(self, position: np.ndarray, heading: np.ndarray, length: float, width: float) -> np.ndarray:
        """Return whether any segment touches the filled, oriented rectangle.

        Separating-axis test in the rectangle's own frame: a segment misses it
        only if one of the rectangle's axes or the segment's normal separates
        them.
        """

        cos, sin = np.cos(heading)[..., None], np.sin(heading)[..., None]
        middle_x = 0.5 * (self.start_x + self.end_x) - position[..., 0, None]
        middle_y = 0.5 * (self.start_y + self.end_y) - position[..., 1, None]
        along, across = middle_x * cos + middle_y * sin, middle_y * cos - middle_x * sin
        half_along, half_across = 0.5 * (self.dx * cos + self.dy * sin), 0.5 * (self.dy * cos - self.dx * sin)
        reach_along, reach_across = np.abs(half_along), np.abs(half_across)
        half_length, half_width = 0.5 * length + _EPS, 0.5 * width + _EPS
        return np.any(
            (np.abs(along) <= half_length + reach_along)
            & (np.abs(across) <= half_width + reach_across)
            & (
                np.abs(along * half_across - across * half_along)
                <= half_length * reach_across + half_width * reach_along
            ),
            axis=-1,
        )

    def enclose(self, position: np.ndarray) -> np.ndarray:
        """Even-odd test: for two nested rings, true only between them."""

        x, y = position[..., 0, None], position[..., 1, None]
        crosses = (self.start_y > y) != (self.end_y > y)
        side = self.dx * (y - self.start_y) - self.dy * (x - self.start_x)
        return np.count_nonzero(crosses & ((side > 0.0) == (self.dy > 0.0)), axis=-1) % 2 == 1


class _SegmentMap:
    """Grid that lists, for each cell, the segments within ``reach`` of it.

    Queries then cost the same however long or finely sampled the track is.
    """

    def __init__(self, segments: _Segments, reach: float, cell: tuple[float, float]) -> None:
        # The extra segment is a far-away dot that fills the unused places of short lists.
        self.segments = _Segments(*(
            np.append(values, filler) for values, filler in zip(segments, (1.0e9, 1.0e9, 1.0e9, 1.0e9, 0.0, 0.0))
        ))
        starts = np.stack((segments.start_x, segments.start_y), axis=-1)
        ends = np.stack((segments.end_x, segments.end_y), axis=-1)
        margin = reach + 1.0e-6
        low, high = np.minimum(starts, ends) - margin, np.maximum(starts, ends) + margin
        self.cell = np.asarray(cell)
        self.origin = np.min(low, axis=0)
        # An empty border around the grid stands for everywhere outside it.
        first = np.floor((low - self.origin) / self.cell).astype(np.int64) + 1
        last = np.floor((high - self.origin) / self.cell).astype(np.int64) + 1
        self.shape = np.max(last, axis=0) + 2
        spans = last - first + 1
        counts = spans[:, 0] * spans[:, 1]
        index = np.repeat(np.arange(len(starts)), counts)
        within = np.arange(len(index)) - np.repeat(np.cumsum(counts) - counts, counts)
        column = first[index, 0] + within // spans[index, 1]
        row = first[index, 1] + within % spans[index, 1]
        cells = column * self.shape[1] + row
        self.members = index[np.argsort(cells, kind="stable")]
        self.counts = np.bincount(cells, minlength=int(np.prod(self.shape)))
        self.begins = np.cumsum(self.counts) - self.counts

    def near(self, position: np.ndarray) -> tuple[np.ndarray, _Segments]:
        """Return the listed segments of each position, with their indices, along a new last axis."""

        place = np.clip(np.floor((position - self.origin) / self.cell) + 1, 0, self.shape - 1).astype(np.int64)
        cells = place[..., 0] * self.shape[1] + place[..., 1]
        counts = self.counts[cells][..., None]
        slots = np.arange(max(1, int(np.max(counts, initial=0))))
        listed = np.minimum(self.begins[cells][..., None] + slots, len(self.members) - 1)
        index = np.where(slots < counts, self.members[listed], len(self.segments.dx) - 1)
        return index, _Segments(*(values[index] for values in self.segments))


@dataclass
class TrackGeometry:
    track_id: str
    centerline: np.ndarray
    s: np.ndarray
    length: float
    heading: np.ndarray
    curvature: np.ndarray
    height: np.ndarray
    half_width_left: np.ndarray
    half_width_right: np.ndarray
    left_boundary: np.ndarray
    right_boundary: np.ndarray
    barrier_left: np.ndarray
    barrier_right: np.ndarray
    start_line_s: float
    meta: dict[str, Any]
    content_hash: str

    @cached_property
    def _center_segments(self) -> _Segments:
        return _Segments.from_rings(self.centerline)

    @cached_property
    def _center_lengths(self) -> np.ndarray:
        return np.hypot(self._center_segments.dx, self._center_segments.dy)

    @cached_property
    def _grades(self) -> np.ndarray:
        """Climb per metre along the road at each centerline sample."""

        rise = np.roll(self.height, -1) - np.roll(self.height, 1)
        return rise / (self._center_lengths + np.roll(self._center_lengths, 1))

    @cached_property
    def _slopes(self) -> np.ndarray:
        along = np.roll(self.centerline, -1, axis=0) - np.roll(self.centerline, 1, axis=0)
        return along * (self._grades / np.linalg.norm(along, axis=1))[:, None]

    @cached_property
    def _boundary_segments(self) -> _Segments:
        return _Segments.from_rings(self.left_boundary, self.right_boundary)

    @cached_property
    def _barrier_segments(self) -> _Segments:
        return _Segments.from_rings(self.barrier_left, self.barrier_right)

    @cached_property
    def _segment_maps(self) -> dict[tuple[str, float | None], _SegmentMap]:
        return {}

    def _segment_map(self, name: str, reach: float | None) -> _SegmentMap:
        """Return the map of one set of segments; no reach means whole rows of the plane."""

        key = (name, reach)
        if key not in self._segment_maps:
            side = max(_CELL_M, (reach or 0.0) / 4.0)
            cell = (np.inf, side) if reach is None else (side, side)
            self._segment_maps[key] = _SegmentMap(getattr(self, name), reach or 0.0, cell)
        return self._segment_maps[key]

    @classmethod
    def from_file(cls, path: str | Path) -> "TrackGeometry":
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid track file {source}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"invalid track file {source}: top-level JSON value must be an object")

        meta = data.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("track meta must be an object")
        expected_hash = meta.get("content_hash")
        if not isinstance(expected_hash, str) or not expected_hash:
            raise ValueError("track meta.content_hash is mandatory")
        if len(expected_hash) != 64 or any(character not in "0123456789abcdef" for character in expected_hash):
            raise ValueError("track meta.content_hash must be a lowercase SHA-256 hex digest")
        try:
            actual_hash = cls.content_hash_for_data(data)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid track content for {source}: {exc}") from exc
        if expected_hash != actual_hash:
            raise ValueError(f"track content hash mismatch: expected {expected_hash}, got {actual_hash}")

        required = {
            "version",
            "centerline",
            "s",
            "L",
            "heading",
            "curvature",
            "height",
            "half_width_left",
            "half_width_right",
            "left_boundary",
            "right_boundary",
            "barrier_left",
            "barrier_right",
            "start_line_s",
            "meta",
        }
        unknown = set(data) - required
        missing = required - set(data)
        if missing:
            raise ValueError(f"track is missing required fields: {sorted(missing)}")
        if unknown:
            raise ValueError(f"track has unknown top-level fields: {sorted(unknown)}")
        if data["version"] != _GEOMETRY_VERSION:
            raise ValueError(f"unsupported track version: {data['version']!r}")
        if meta.get("geometry_version") != _GEOMETRY_VERSION:
            raise ValueError("meta.geometry_version must be '1.0'")

        try:
            track_id = _validate_track_id(meta["id"], label="meta.id")
            centerline = cls._array(data["centerline"], "centerline", 2)
            s = cls._array(data["s"], "s", 1)
            heading = cls._array(data["heading"], "heading", 1)
            curvature = cls._array(data["curvature"], "curvature", 1)
            height = cls._array(data["height"], "height", 1)
            half_width_left = cls._array(data["half_width_left"], "half_width_left", 1)
            half_width_right = cls._array(data["half_width_right"], "half_width_right", 1)
            left_boundary = cls._array(data["left_boundary"], "left_boundary", 2)
            right_boundary = cls._array(data["right_boundary"], "right_boundary", 2)
            barrier_left = cls._array(data["barrier_left"], "barrier_left", 2)
            barrier_right = cls._array(data["barrier_right"], "barrier_right", 2)
            length = cls._scalar(data["L"], "L")
            start_line_s = cls._scalar(data["start_line_s"], "start_line_s")
            track = cls(
                track_id=track_id,
                centerline=centerline,
                s=s,
                length=length,
                heading=heading,
                curvature=curvature,
                height=height,
                half_width_left=half_width_left,
                half_width_right=half_width_right,
                left_boundary=left_boundary,
                right_boundary=right_boundary,
                barrier_left=barrier_left,
                barrier_right=barrier_right,
                start_line_s=start_line_s,
                meta=dict(meta),
                content_hash=actual_hash,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid track file {source}: {exc}") from exc
        track.validate()
        return track

    @staticmethod
    def _scalar(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        result = float(value)
        if not np.isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result

    @staticmethod
    def _array(value: Any, name: str, columns: int) -> np.ndarray:
        try:
            result = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if result.ndim != 2 and columns == 2:
            raise ValueError(f"{name} must have shape (N, 2)")
        if result.ndim != 1 and columns == 1:
            raise ValueError(f"{name} must have shape (N,)")
        if columns == 2 and result.shape[1] != columns:
            raise ValueError(f"{name} must have shape (N, 2)")
        if result.ndim == 0 or (result.ndim == 1 and columns == 2):
            raise ValueError(f"{name} has invalid shape")
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must contain only finite values")
        return result

    @staticmethod
    def content_hash_for_data(data: dict[str, Any]) -> str:
        """Hash canonical JSON content, excluding only ``meta.content_hash``."""

        if not isinstance(data, dict):
            raise ValueError("track data must be an object")
        normalized = json.loads(json.dumps(data, allow_nan=False))
        meta = normalized.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("track meta must be an object")
        meta.pop("content_hash", None)
        encoded = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def validate(self) -> None:
        if self.meta.get("geometry_version") != _GEOMETRY_VERSION:
            raise ValueError("track geometry_version must be '1.0'")
        _validate_track_id(self.track_id)
        if self.centerline.ndim != 2 or self.centerline.shape[1] != 2:
            raise ValueError("centerline must have shape (N, 2)")
        n = len(self.centerline)
        if n < 8:
            raise ValueError("track needs at least eight centerline points")
        arrays = {
            "s": self.s,
            "heading": self.heading,
            "curvature": self.curvature,
            "height": self.height,
            "half_width_left": self.half_width_left,
            "half_width_right": self.half_width_right,
            "left_boundary": self.left_boundary,
            "right_boundary": self.right_boundary,
            "barrier_left": self.barrier_left,
            "barrier_right": self.barrier_right,
        }
        for name, value in arrays.items():
            if not isinstance(value, np.ndarray):
                raise ValueError(f"{name} must be a numpy array")
            if len(value) != n:
                raise ValueError(f"{name} must contain {n} samples")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain only finite values")
        for name in ("left_boundary", "right_boundary", "barrier_left", "barrier_right"):
            if arrays[name].ndim != 2 or arrays[name].shape != (n, 2):
                raise ValueError(f"{name} must have shape ({n}, 2)")
        for name in ("s", "heading", "curvature", "height", "half_width_left", "half_width_right"):
            if arrays[name].ndim != 1 or arrays[name].shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")

        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("L must be a positive finite number")
        if not np.isclose(self.s[0], 0.0, atol=1.0e-9):
            raise ValueError("s must start at zero")
        segment_vectors = np.roll(self.centerline, -1, axis=0) - self.centerline
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        if np.any(segment_lengths <= 1.0e-8):
            raise ValueError("centerline contains duplicate or zero-length segments")
        measured_length = float(np.sum(segment_lengths))
        if not np.isclose(measured_length, self.length, rtol=1.0e-6, atol=1.0e-6):
            raise ValueError("L does not match the closed centerline length")
        closed_s_deltas = np.diff(np.concatenate((self.s, np.array([self.length]))))
        if np.any(closed_s_deltas <= 0) or self.s[-1] >= self.length:
            raise ValueError("s must be strictly increasing and end before L")
        if not np.allclose(closed_s_deltas, segment_lengths, rtol=2.0e-4, atol=2.0e-4):
            raise ValueError("s increments do not match centerline arclength")
        mean_spacing = float(np.mean(segment_lengths))
        if np.any(np.abs(segment_lengths / mean_spacing - 1.0) > 0.10):
            raise ValueError("centerline samples must be approximately uniform")
        if np.any(self.half_width_left <= 0) or np.any(self.half_width_right <= 0):
            raise ValueError("track widths must be positive")
        if not np.isfinite(self.start_line_s) or not (0.0 <= self.start_line_s < self.length):
            raise ValueError("start_line_s must be within the lap")

        self._validate_simple_polyline(self.centerline, closed=True, name="centerline")
        for name in ("left_boundary", "right_boundary", "barrier_left", "barrier_right"):
            self._validate_simple_polyline(getattr(self, name), closed=True, name=name)

        rings = [self.centerline, self.left_boundary, self.right_boundary, self.barrier_left, self.barrier_right]
        ring_names = ["centerline", "left_boundary", "right_boundary", "barrier_left", "barrier_right"]
        for first_index in range(len(rings)):
            for second_index in range(first_index + 1, len(rings)):
                if len(_edge_contacts(rings[first_index], rings[second_index])[0]):
                    raise ValueError(f"{ring_names[first_index]} intersects {ring_names[second_index]}")

        tangents = segment_vectors / segment_lengths[:, None]
        left_offsets = _cross_rows(tangents, self.left_boundary - self.centerline)
        right_offsets = _cross_rows(tangents, self.right_boundary - self.centerline)
        barrier_left_offsets = _cross_rows(tangents, self.barrier_left - self.centerline)
        barrier_right_offsets = _cross_rows(tangents, self.barrier_right - self.centerline)
        if np.any(left_offsets <= 0) or np.any(right_offsets >= 0):
            raise ValueError("boundaries are not consistently on the left and right sides")
        if np.any(barrier_left_offsets <= 0) or np.any(barrier_right_offsets >= 0):
            raise ValueError("barriers are not consistently on the left and right sides")
        if not np.allclose(left_offsets, self.half_width_left, rtol=0.08, atol=0.05):
            raise ValueError("left boundary is inconsistent with half_width_left")
        if not np.allclose(-right_offsets, self.half_width_right, rtol=0.08, atol=0.05):
            raise ValueError("right boundary is inconsistent with half_width_right")
        if np.any(barrier_left_offsets <= left_offsets) or np.any(barrier_right_offsets >= right_offsets):
            raise ValueError("barriers must be outside the corresponding boundaries")

        boundary_outer, boundary_inner = self._outer_inner(self.left_boundary, self.right_boundary, "boundaries")
        barrier_outer, barrier_inner = self._outer_inner(self.barrier_left, self.barrier_right, "barriers")
        if not _ring_contains(boundary_outer, self.centerline):
            raise ValueError("centerline must be inside the outer boundary")
        if _ring_contains(boundary_inner, self.centerline):
            raise ValueError("centerline must be outside the inner boundary")
        if not _ring_contains(barrier_outer, boundary_outer):
            raise ValueError("outer barrier must contain the outer boundary")
        if not _ring_contains(boundary_inner, barrier_inner):
            raise ValueError("inner boundary must contain the inner barrier")

    @staticmethod
    def _outer_inner(first: np.ndarray, second: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        first_contains_second = _ring_contains(first, second)
        second_contains_first = _ring_contains(second, first)
        if first_contains_second == second_contains_first:
            raise ValueError(f"{name} must be strictly nested without crossing")
        if first_contains_second:
            return first, second
        return second, first

    @staticmethod
    def _validate_simple_polyline(points: np.ndarray, closed: bool, name: str) -> None:
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"{name} must be a two-dimensional polyline")
        if not np.all(np.isfinite(points)):
            raise ValueError(f"{name} must contain only finite values")
        if np.linalg.norm(points[0] - points[-1]) <= 1.0e-8:
            raise ValueError(f"{name} must use an implicit closure with a unique last point")
        count = len(points) if closed else len(points) - 1
        starts = points[:count]
        ends = points[1:count + 1] if not closed else np.roll(points, -1, axis=0)
        segment_lengths = np.linalg.norm(ends - starts, axis=1)
        if np.any(segment_lengths <= 1.0e-8):
            raise ValueError(f"{name} contains a zero-length segment")
        if not closed:
            raise ValueError(f"{name} must be closed for track geometry")
        first_index, second_index = _edge_contacts(points, points)
        apart = np.abs(first_index - second_index)
        if np.any((apart > 1) & (apart < count - 1)):
            raise ValueError(f"{name} self-intersects, touches, or overlaps")
        if closed:
            for index in range(count):
                other_index = (index + 1) % count
                first_vector = ends[index] - starts[index]
                second_vector = ends[other_index] - starts[other_index]
                scale = max(1.0, float(np.linalg.norm(first_vector)), float(np.linalg.norm(second_vector)))
                if abs(_cross2(first_vector, second_vector)) <= _EPS * scale * scale and np.dot(first_vector, second_vector) < 0.0:
                    raise ValueError(f"{name} has overlapping adjacent collinear segments")

    def _interpolate(self, s_value: Any, *samples: np.ndarray) -> tuple[Any, ...]:
        """Linearly interpolate per-sample track values at arclength ``s_value``."""

        wrapped = _finite(s_value, "s") % self.length
        index = np.searchsorted(self.s, wrapped, side="right") - 1
        fraction = np.clip((wrapped - self.s[index]) / self._center_lengths[index], 0.0, 1.0)
        following = (index + 1) % len(self.s)
        return tuple((1.0 - fraction) * values[index] + fraction * values[following] for values in samples)

    def project(self, position: np.ndarray | tuple[float, float]) -> Projection:
        point = _positions(position, "position")
        nearby, segments = self._segment_map("_center_segments", _NEAR_ROAD_M).near(point)
        distance_squared = segments.distance_squared(point)
        nearest = np.argmin(distance_squared, axis=-1)[..., None]
        index = np.array(np.take_along_axis(nearby, nearest, axis=-1)[..., 0])
        far = np.take_along_axis(distance_squared, nearest, axis=-1)[..., 0] > _NEAR_ROAD_M**2
        if np.any(far):
            index[far] = np.argmin(self._center_segments.distance_squared(point[far]), axis=-1)

        start_x, start_y, _, _, dx, dy = (values[index] for values in self._center_segments)
        length = self._center_lengths[index]
        from_start_x, from_start_y = point[..., 0] - start_x, point[..., 1] - start_y
        fraction = np.clip((from_start_x * dx + from_start_y * dy) / (length * length), 0.0, 1.0)
        offset_x, offset_y = from_start_x - fraction * dx, from_start_y - fraction * dy
        return Projection(
            s=(self.s[index] + fraction * length) % self.length,
            distance=np.sqrt(offset_x * offset_x + offset_y * offset_y),
            lateral_offset=(dx * offset_y - dy * offset_x) / length,
            heading=np.arctan2(dy, dx),
            slope=self._slopes[index] + fraction[..., None] * (self._slopes[(index + 1) % len(self.s)] - self._slopes[index]),
        )

    def point_at_s(self, s_value: Any) -> tuple[np.ndarray, Any, Any]:
        x, y, curvature = self._interpolate(s_value, *self.centerline.T, self.curvature)
        index = np.searchsorted(self.s, np.asarray(s_value) % self.length, side="right") - 1
        heading = np.arctan2(self._center_segments.dy[index], self._center_segments.dx[index])
        return np.stack((x, y), axis=-1), heading, curvature

    def width_at_s(self, s_value: Any) -> tuple[Any, Any]:
        return self._interpolate(s_value, self.half_width_left, self.half_width_right)

    def curvature_at_s(self, s_value: Any) -> Any:
        return self._interpolate(s_value, self.curvature)[0]

    def grade_at_s(self, s_value: Any) -> Any:
        return self._interpolate(s_value, self._grades)[0]

    def edge_status(self, position: np.ndarray, heading: Any, car_length: float, car_width: float) -> EdgeStatus:
        """Find which cars are partly or wholly off the road, and which meet a barrier."""

        point = _positions(position, "position")
        heading = _finite(heading, "heading")
        if not (0.0 < car_length < np.inf and 0.0 < car_width < np.inf):
            raise ValueError("car dimensions must be finite and positive")

        def between(edges: str, points: np.ndarray) -> np.ndarray:
            return self._segment_map(edges, None).near(points)[1].enclose(points)

        _, walls = self._segment_map("_barrier_segments", 0.5 * float(np.hypot(car_length, car_width))).near(point)
        forward = 0.5 * car_length * np.stack((np.cos(heading), np.sin(heading)), axis=-1)
        left = 0.5 * car_width * np.stack((-np.sin(heading), np.cos(heading)), axis=-1)
        corners = np.stack(
            (point + forward + left, point + forward - left, point - forward + left, point - forward - left), axis=-2
        )
        outside = ~between("_boundary_segments", corners)
        excess = np.zeros(outside.shape)
        if outside.any():
            projection = self.project(corners[outside])
            left_width, right_width = self.width_at_s(projection.s)
            excess[outside] = np.maximum(
                projection.lateral_offset - left_width, -projection.lateral_offset - right_width
            )
        return EdgeStatus(
            on_grass=outside.any(axis=-1),
            off_track=outside.all(axis=-1),
            # A footprint that touches no wall lies wholly on one side of them, so its center decides which.
            barrier_contact=walls.touch_rectangle(point, heading, car_length, car_width)
            | ~between("_barrier_segments", point),
            boundary_excess=np.maximum(np.max(excess, axis=-1), 0.0),
        )

    def raycast(self, origin: np.ndarray, angles: Any, max_range: float) -> np.ndarray:
        """Distance to the track boundary along several rays from each origin, capped at ``max_range``.

        ``origin`` has shape (..., 2) and ``angles`` has shape (..., rays).
        """

        point = _positions(origin, "origin")
        angles = _finite(angles, "angles")
        if not 0.0 <= max_range < np.inf:
            raise ValueError("max_range must be finite and non-negative")
        shape = angles.shape
        point, angles = point.reshape(-1, 2), angles.reshape(-1, shape[-1])
        direction = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        _, segments = self._segment_map("_boundary_segments", float(max_range)).near(point)
        to_start = np.stack((segments.start_x, segments.start_y), axis=1) - point[..., None]
        along_segment = np.stack((segments.dx, segments.dy), axis=1)

        # A ray can only meet a segment whose ends lie on either side of its
        # line. That rules out nearly all of them with two matrix products.
        across = np.stack((-direction[..., 1], direction[..., 0]), axis=-1)
        start_side = across @ to_start
        end_side = start_side + across @ along_segment
        car, ray, segment = np.unravel_index(np.flatnonzero(start_side * end_side <= 1.0e-6), start_side.shape)

        direction_x, direction_y = direction[car, ray].T
        to_start_x, to_start_y = to_start[car, :, segment].T
        dx, dy = along_segment[car, :, segment].T
        # Parallel segments divide by zero and fail the hit test; a ray along
        # an edge still meets the neighbouring segment at their shared vertex.
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = 1.0 / (direction_x * dy - direction_y * dx)
            distance = (to_start_x * dy - to_start_y * dx) * scale
            along = (to_start_x * direction_y - to_start_y * direction_x) * scale
            hit = (distance >= -_EPS) & (along >= -_EPS) & (along <= 1.0 + _EPS)
        nearest = np.full(angles.shape, float(max_range))
        np.minimum.at(nearest, (car[hit], ray[hit]), distance[hit])
        return np.maximum(nearest, 0.0).reshape(shape)

    def observation_heading_error(self, vehicle_heading: Any, projection: Projection) -> Any:
        return _wrap_angle(vehicle_heading - projection.heading)
