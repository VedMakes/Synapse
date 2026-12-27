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


def _polygon_contains_all(container: np.ndarray, points: np.ndarray) -> bool:
    return bool(np.all(_points_in_polygon(points, container)))


def _edge_intersection_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return a matrix indicating which closed-polyline edges touch or cross.

    Containment is intentionally not an intersection here.  The geometry is
    made of nested rings, so containment is expected between several pairs.
    """

    first_start = first
    first_end = np.roll(first, -1, axis=0)
    second_start = second
    second_end = np.roll(second, -1, axis=0)
    first_delta = first_end - first_start
    second_delta = second_end - second_start
    first_delta_grid = first_delta[:, None, :]
    second_delta_grid = second_delta[None, :, :]
    between = second_start[None, :, :] - first_start[:, None, :]
    first_to_second_end = second_end[None, :, :] - first_start[:, None, :]
    second_to_first_end = first_end[:, None, :] - second_start[None, :, :]

    def cross_grid(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]

    orientation_1 = cross_grid(first_delta_grid, between)
    orientation_2 = cross_grid(first_delta_grid, first_to_second_end)
    orientation_3 = cross_grid(second_delta_grid, -between)
    orientation_4 = cross_grid(second_delta_grid, second_to_first_end)
    scale = np.maximum(
        1.0,
        np.maximum(
            np.linalg.norm(first_delta, axis=1)[:, None],
            np.linalg.norm(second_delta, axis=1)[None, :],
        ),
    )
    tolerance = _EPS * scale * scale
    proper = (
        (((orientation_1 > tolerance) & (orientation_2 < -tolerance)) | ((orientation_1 < -tolerance) & (orientation_2 > tolerance)))
        & (((orientation_3 > tolerance) & (orientation_4 < -tolerance)) | ((orientation_3 < -tolerance) & (orientation_4 > tolerance)))
    )

    def on_segment(points: np.ndarray, starts: np.ndarray, ends: np.ndarray, orientations: np.ndarray) -> np.ndarray:
        point_tolerance = _EPS * scale
        return (
            (np.abs(orientations) <= tolerance)
            & (points[..., 0] >= np.minimum(starts[..., 0], ends[..., 0]) - point_tolerance)
            & (points[..., 0] <= np.maximum(starts[..., 0], ends[..., 0]) + point_tolerance)
            & (points[..., 1] >= np.minimum(starts[..., 1], ends[..., 1]) - point_tolerance)
            & (points[..., 1] <= np.maximum(starts[..., 1], ends[..., 1]) + point_tolerance)
        )

    touching = (
        on_segment(second_start[None, :, :], first_start[:, None, :], first_end[:, None, :], orientation_1)
        | on_segment(second_end[None, :, :], first_start[:, None, :], first_end[:, None, :], orientation_2)
        | on_segment(first_start[:, None, :], second_start[None, :, :], second_end[None, :, :], orientation_3)
        | on_segment(first_end[:, None, :], second_start[None, :, :], second_end[None, :, :], orientation_4)
    )
    return proper | touching


def _polygons_intersect(first: np.ndarray, second: np.ndarray) -> bool:
    return bool(np.any(_edge_intersection_matrix(first, second)))


class Projection(NamedTuple):
    """Nearest centerline point for each queried position."""

    s: np.ndarray
    distance: np.ndarray
    lateral_offset: np.ndarray
    heading: np.ndarray


class EdgeStatus(NamedTuple):
    """Contact between each car footprint and the track edges."""

    off_track: np.ndarray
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


@dataclass
class TrackGeometry:
    track_id: str
    centerline: np.ndarray
    s: np.ndarray
    length: float
    heading: np.ndarray
    curvature: np.ndarray
    half_width_left: np.ndarray
    half_width_right: np.ndarray
    left_boundary: np.ndarray
    right_boundary: np.ndarray
    runoff_width: float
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
    def _boundary_segments(self) -> _Segments:
        return _Segments.from_rings(self.left_boundary, self.right_boundary)

    @cached_property
    def _barrier_segments(self) -> _Segments:
        return _Segments.from_rings(self.barrier_left, self.barrier_right)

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
            "half_width_left",
            "half_width_right",
            "left_boundary",
            "right_boundary",
            "runoff_width",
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
            half_width_left = cls._array(data["half_width_left"], "half_width_left", 1)
            half_width_right = cls._array(data["half_width_right"], "half_width_right", 1)
            left_boundary = cls._array(data["left_boundary"], "left_boundary", 2)
            right_boundary = cls._array(data["right_boundary"], "right_boundary", 2)
            barrier_left = cls._array(data["barrier_left"], "barrier_left", 2)
            barrier_right = cls._array(data["barrier_right"], "barrier_right", 2)
            length = cls._scalar(data["L"], "L")
            runoff_width = cls._scalar(data["runoff_width"], "runoff_width")
            start_line_s = cls._scalar(data["start_line_s"], "start_line_s")
            track = cls(
                track_id=track_id,
                centerline=centerline,
                s=s,
                length=length,
                heading=heading,
                curvature=curvature,
                half_width_left=half_width_left,
                half_width_right=half_width_right,
                left_boundary=left_boundary,
                right_boundary=right_boundary,
                runoff_width=runoff_width,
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
        for name in ("s", "heading", "curvature", "half_width_left", "half_width_right"):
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
        if not np.isfinite(self.runoff_width) or self.runoff_width <= 0:
            raise ValueError("runoff_width must be a positive finite number")
        if not np.isfinite(self.start_line_s) or not (0.0 <= self.start_line_s < self.length):
            raise ValueError("start_line_s must be within the lap")

        self._validate_simple_polyline(self.centerline, closed=True, name="centerline")
        for name in ("left_boundary", "right_boundary", "barrier_left", "barrier_right"):
            self._validate_simple_polyline(getattr(self, name), closed=True, name=name)

        rings = [self.centerline, self.left_boundary, self.right_boundary, self.barrier_left, self.barrier_right]
        ring_names = ["centerline", "left_boundary", "right_boundary", "barrier_left", "barrier_right"]
        for first_index in range(len(rings)):
            for second_index in range(first_index + 1, len(rings)):
                if _polygons_intersect(rings[first_index], rings[second_index]):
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
        runoff_left = barrier_left_offsets - left_offsets
        runoff_right = -barrier_right_offsets - (-right_offsets)
        if not np.allclose(runoff_left, self.runoff_width, rtol=0.12, atol=0.10):
            raise ValueError("left barrier is inconsistent with runoff_width")
        if not np.allclose(runoff_right, self.runoff_width, rtol=0.12, atol=0.10):
            raise ValueError("right barrier is inconsistent with runoff_width")

        boundary_outer, boundary_inner = self._outer_inner(self.left_boundary, self.right_boundary, "boundaries")
        barrier_outer, barrier_inner = self._outer_inner(self.barrier_left, self.barrier_right, "barriers")
        if not _polygon_contains_all(boundary_outer, self.centerline):
            raise ValueError("centerline must be inside the outer boundary")
        if np.any(_points_in_polygon(self.centerline, boundary_inner)):
            raise ValueError("centerline must be outside the inner boundary")
        if not _polygon_contains_all(barrier_outer, boundary_outer):
            raise ValueError("outer barrier must contain the outer boundary")
        if not _polygon_contains_all(boundary_inner, barrier_inner):
            raise ValueError("inner boundary must contain the inner barrier")

    @staticmethod
    def _outer_inner(first: np.ndarray, second: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        first_contains_second = _polygon_contains_all(first, second)
        second_contains_first = _polygon_contains_all(second, first)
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
        intersections = _edge_intersection_matrix(points, points)
        index_grid = np.arange(count)[:, None]
        other_grid = np.arange(count)[None, :]
        adjacent = np.abs(index_grid - other_grid) == 1
        if closed:
            adjacent |= (index_grid == 0) & (other_grid == count - 1)
            adjacent |= (other_grid == 0) & (index_grid == count - 1)
        intersections &= ~adjacent
        np.fill_diagonal(intersections, False)
        if np.any(intersections):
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
        segments, lengths = self._center_segments, self._center_lengths
        from_start_x = point[..., 0, None] - segments.start_x
        from_start_y = point[..., 1, None] - segments.start_y
        fraction = np.clip(
            (from_start_x * segments.dx + from_start_y * segments.dy) / (lengths * lengths), 0.0, 1.0
        )
        offset_x = from_start_x - fraction * segments.dx
        offset_y = from_start_y - fraction * segments.dy
        distance_squared = offset_x * offset_x + offset_y * offset_y
        index = np.argmin(distance_squared, axis=-1)

        def nearest(values: np.ndarray) -> np.ndarray:
            return np.take_along_axis(values, index[..., None], axis=-1)[..., 0]

        dx, dy, length = segments.dx[index], segments.dy[index], lengths[index]
        return Projection(
            s=(self.s[index] + nearest(fraction) * length) % self.length,
            distance=np.sqrt(nearest(distance_squared)),
            lateral_offset=(dx * nearest(offset_y) - dy * nearest(offset_x)) / length,
            heading=np.arctan2(dy, dx),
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

    def edge_status(self, position: np.ndarray, heading: Any, car_length: float, car_width: float) -> EdgeStatus:
        """Classify each car footprint against the track boundary and barrier.

        A footprint that touches no edge lies wholly on one side of all of
        them, so its center alone decides whether it is between them.
        """

        point = _positions(position, "position")
        heading = _finite(heading, "heading")
        if not (0.0 < car_length < np.inf and 0.0 < car_width < np.inf):
            raise ValueError("car dimensions must be finite and positive")

        def leaves(edges: _Segments) -> np.ndarray:
            return edges.touch_rectangle(point, heading, car_length, car_width) | ~edges.enclose(point)

        forward = 0.5 * car_length * np.stack((np.cos(heading), np.sin(heading)), axis=-1)
        left = 0.5 * car_width * np.stack((-np.sin(heading), np.cos(heading)), axis=-1)
        corners = np.stack(
            (point + forward + left, point + forward - left, point - forward + left, point - forward - left), axis=-2
        )
        projection = self.project(corners)
        left_width, right_width = self.width_at_s(projection.s)
        excess = np.maximum(projection.lateral_offset - left_width, -projection.lateral_offset - right_width)
        return EdgeStatus(
            off_track=leaves(self._boundary_segments),
            barrier_contact=leaves(self._barrier_segments),
            boundary_excess=np.maximum(np.max(excess, axis=-1), 0.0),
        )

    def raycast(self, origin: np.ndarray, angle: Any, max_range: float) -> Any:
        """Distance to the track boundary along each ray, capped at ``max_range``.

        ``origin`` without its last axis broadcasts against ``angle``.
        """

        point = _positions(origin, "origin")
        angle = _finite(angle, "angle")
        if not 0.0 <= max_range < np.inf:
            raise ValueError("max_range must be finite and non-negative")
        segments = self._boundary_segments
        to_start_x = segments.start_x - point[..., 0, None]
        to_start_y = segments.start_y - point[..., 1, None]
        direction_x, direction_y = np.cos(angle)[..., None], np.sin(angle)[..., None]
        # Parallel segments divide by zero and fail the hit test; a ray along
        # an edge still meets the neighbouring segment at their shared vertex.
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = 1.0 / (direction_x * segments.dy - direction_y * segments.dx)
            distance = (to_start_x * segments.dy - to_start_y * segments.dx) * scale
            along = (to_start_x * direction_y - to_start_y * direction_x) * scale
            hit = (distance >= -_EPS) & (along >= -_EPS) & (along <= 1.0 + _EPS)
        return np.clip(np.min(np.where(hit, distance, np.inf), axis=-1), 0.0, max_range)

    def observation_heading_error(self, vehicle_heading: Any, projection: Projection) -> Any:
        return _wrap_angle(vehicle_heading - projection.heading)
