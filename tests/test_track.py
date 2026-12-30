"""Focused contract tests for the public training track fixtures."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from racing_event.track import TrackGeometry
from tools.build_reference_tracks import OUTPUT_DIR, REFERENCE_TRACKS, SOURCE_DIR, project, runoff_widths


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = sorted((ROOT / "tracks" / "train").glob("*.json"))


class TrackGeometryTests(unittest.TestCase):
    def _data(self, path: Path) -> dict[str, object]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_data(self, data: dict[str, object], *, preserve_hash: bool = False) -> Path:
        temporary = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        temporary.close()
        path = Path(temporary.name)
        if not preserve_hash:
            meta = data["meta"]
            assert isinstance(meta, dict)
            meta["content_hash"] = TrackGeometry.content_hash_for_data(data)
        path.write_text(json.dumps(data, allow_nan=True), encoding="utf-8")
        self.addCleanup(path.unlink, missing_ok=True)
        return path

    def test_fixture_round_trip_and_hashes(self) -> None:
        self.assertEqual({path.stem for path in FIXTURES}, set(REFERENCE_TRACKS))
        for path in FIXTURES:
            track = TrackGeometry.from_file(path)
            self.assertEqual(track.content_hash, track.meta["content_hash"])
            self.assertEqual(track.meta["geometry_version"], "1.0")
            self.assertAlmostEqual(track.half_width_left[0] + track.half_width_right[0], track.meta["track_width_m"])
            # Neighbouring road segments must meet at a shallow angle to look and drive like a curve.
            bends = np.angle(np.exp(1j * np.diff(track.heading, append=track.heading[0])))
            self.assertLess(np.degrees(np.max(np.abs(bends))), 20.0)
            self.assertEqual(track.meta["source_license"], "MIT")
            self.assertAlmostEqual(track.meta["reference_length_m"], track.length)

            point, heading, _ = track.point_at_s(track.length + 1.25)
            projection = track.project(point)
            self.assertLess(projection.distance, 1.0e-6)
            self.assertTrue(np.isfinite(heading))

    def test_hash_mutation_is_rejected(self) -> None:
        data = self._data(FIXTURES[0])
        data["centerline"][0][0] += 0.25  # type: ignore[index]
        path = self._write_data(data, preserve_hash=True)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            TrackGeometry.from_file(path)

    def test_missing_hash_is_rejected(self) -> None:
        data = self._data(FIXTURES[0])
        meta = data["meta"]
        assert isinstance(meta, dict)
        del meta["content_hash"]
        path = self._write_data(data, preserve_hash=True)
        with self.assertRaisesRegex(ValueError, "content_hash is mandatory"):
            TrackGeometry.from_file(path)

    def test_unsafe_track_ids_are_rejected(self) -> None:
        for bad_id in (
            "../escape",
            "nested/track",
            "nested\\track",
            ".hidden",
            "-leading-dash",
            "track\nname",
            "track\x00name",
            "a..b",
            "x" * 65,
        ):
            with self.subTest(track_id=bad_id):
                data = self._data(FIXTURES[0])
                meta = data["meta"]
                assert isinstance(meta, dict)
                meta["id"] = bad_id
                path = self._write_data(data)
                with self.assertRaisesRegex(ValueError, "meta.id"):
                    TrackGeometry.from_file(path)

    def test_invalid_schema_finite_and_arclength_are_rejected(self) -> None:
        schema = self._data(FIXTURES[0])
        schema["version"] = "9.0"
        schema_path = self._write_data(schema)
        with self.assertRaisesRegex(ValueError, "unsupported track version"):
            TrackGeometry.from_file(schema_path)

        finite = self._data(FIXTURES[0])
        finite["centerline"][0][0] = float("nan")  # type: ignore[index]
        finite_path = self._write_data(finite, preserve_hash=True)
        with self.assertRaises(ValueError):
            TrackGeometry.from_file(finite_path)

        arclength = self._data(FIXTURES[0])
        arclength["s"][20] += 0.5  # type: ignore[index]
        arclength_path = self._write_data(arclength)
        with self.assertRaisesRegex(ValueError, "arclength|strictly increasing"):
            TrackGeometry.from_file(arclength_path)

    def test_self_crossing_and_touching_are_rejected(self) -> None:
        bow_tie = np.asarray([[0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "self-intersects"):
            TrackGeometry._validate_simple_polyline(bow_tie, closed=True, name="bow_tie")

        touching = np.asarray([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [1.0, 3.0], [1.0, 0.0], [0.0, 3.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            TrackGeometry._validate_simple_polyline(touching, closed=True, name="touching")

        collinear_overlap = np.asarray([[0.0, 0.0], [3.0, 0.0], [1.0, 0.0], [1.0, 2.0], [0.0, 2.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            TrackGeometry._validate_simple_polyline(collinear_overlap, closed=True, name="collinear_overlap")

    def test_projection_and_raycast_use_all_segments(self) -> None:
        track = TrackGeometry.from_file(FIXTURES[0])
        point, heading, _ = track.point_at_s(0.0)
        projection = track.project(point)
        self.assertAlmostEqual(projection.distance, 0.0, places=6)
        self.assertAlmostEqual(projection.lateral_offset, 0.0, places=6)

        left_ray, right_ray = track.raycast(point, heading + np.pi / 2.0 * np.array([1.0, -1.0]), 100.0)
        self.assertAlmostEqual(left_ray, track.half_width_left[0], delta=0.2)
        self.assertAlmostEqual(right_ray, track.half_width_right[0], delta=0.2)
        self.assertEqual(track.raycast(point, [heading], 0.0), 0.0)

    def test_slope_points_up_the_road(self) -> None:
        track = TrackGeometry.from_file(FIXTURES[0])
        lap = 2.0 * np.pi / track.length
        hilly = replace(track, height=5.0 * np.sin(lap * track.s))
        s = track.length * np.array([0.0, 0.3, 0.5, 0.999])
        points = np.stack([track.point_at_s(value)[0] for value in s])
        projection = hilly.project(points)
        climb = np.sum(projection.slope * np.stack([np.cos(projection.heading), np.sin(projection.heading)], -1), -1)
        np.testing.assert_allclose(climb, 5.0 * lap * np.cos(lap * s), atol=1e-3)
        np.testing.assert_allclose(hilly.grade_at_s(s), climb, atol=1e-3)
        self.assertFalse(np.any(replace(track, height=np.zeros_like(track.s)).project(points).slope))

    def test_rectangle_footprint_contacts_exported_edges(self) -> None:
        track = TrackGeometry.from_file(FIXTURES[0])
        point, heading, _ = track.point_at_s(0.0)
        left_normal = np.asarray([-np.sin(heading), np.cos(heading)])

        boundary = track.half_width_left[0]
        barrier = np.linalg.norm(track.barrier_left[0] - track.centerline[0])

        clear = track.edge_status(point, heading, 4.8, 2.0)
        self.assertFalse(clear.on_grass)
        self.assertFalse(clear.off_track)
        self.assertFalse(clear.barrier_contact)

        two_wheels_out = track.edge_status(point + boundary * left_normal, heading, 4.8, 2.0)
        self.assertTrue(two_wheels_out.on_grass)
        self.assertFalse(two_wheels_out.off_track)

        four_wheels_out = track.edge_status(point + (boundary + 1.2) * left_normal, heading, 4.8, 2.0)
        self.assertTrue(four_wheels_out.off_track)
        self.assertFalse(four_wheels_out.barrier_contact)

        barrier_touch = track.edge_status(point + (barrier - 1.0) * left_normal, heading, 4.8, 2.0)
        self.assertTrue(barrier_touch.barrier_contact)

        fully_outside_barrier = track.edge_status(point + (barrier + 1.5) * left_normal, heading, 4.8, 2.0)
        self.assertTrue(fully_outside_barrier.barrier_contact)

    def test_barriers_stand_at_real_walls_where_there_is_room(self) -> None:
        angle = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
        circle = np.column_stack((np.cos(angle), np.sin(angle)))
        wall = np.vstack((circle, circle[:1])) * 120.0
        inner, outer = runoff_widths(circle * 100.0, 7.0, 3.0, 5.0, [wall]).T
        np.testing.assert_allclose(outer, 13.0, atol=0.1)  # 20 m to the wall, less half the road.
        np.testing.assert_allclose(inner, 30.0, atol=0.1)  # No wall there: the widest allowed.
        np.testing.assert_allclose(runoff_widths(circle * 100.0, 7.0, 3.0, 5.0, []), 5.0)
        tight = runoff_widths(circle * 12.0, 7.0, 3.0, 9.0, [])
        self.assertLess(tight[:, 0].max(), 5.0)  # The inside barrier stops short of the corner's middle.

    def test_batched_queries_match_single_queries(self) -> None:
        rng = np.random.default_rng(4)
        for path in FIXTURES:
            track = TrackGeometry.from_file(path)
            positions = track.centerline[rng.integers(0, len(track.centerline), 40)] + rng.normal(0.0, 7.0, (40, 2))
            headings = rng.uniform(-4.0, 4.0, 40)
            fan = np.array([-1.0, 0.0, 0.5])
            batches = (
                track.project(positions),
                track.edge_status(positions, headings, 4.8, 2.0),
                (track.raycast(positions, headings[:, None] + fan, 100.0),),
            )
            for index, (position, heading) in enumerate(zip(positions, headings)):
                singles = (
                    track.project(position),
                    track.edge_status(position, heading, 4.8, 2.0),
                    (track.raycast(position, heading + fan, 100.0),),
                )
                for batch, single in zip(batches, singles):
                    for values, value in zip(batch, single, strict=True):
                        np.testing.assert_array_equal(values[index], value)

    def test_barrier_contact_agrees_with_dense_outline_sampling(self) -> None:
        """A footprint is clear of the barriers exactly when all of its outline is between them."""

        rng = np.random.default_rng(9)
        sides = np.linspace(-1.0, 1.0, 41)
        ends = np.ones_like(sides)
        outline = np.concatenate([
            np.stack(pair, axis=-1) for pair in ((sides, ends), (sides, -ends), (ends, sides), (-ends, sides))
        ]) * (2.4, 1.0)
        for path in FIXTURES:
            with self.subTest(track=path.stem):
                track = TrackGeometry.from_file(path)
                walls = np.concatenate((track.barrier_left, track.barrier_right))
                counts = {"clear": 0, "hit": 0, "missed": 0}
                for _ in range(200):
                    position = walls[rng.integers(0, len(walls))] + rng.normal(0.0, 3.0, 2)
                    heading = rng.uniform(-np.pi, np.pi)
                    forward = np.array([np.cos(heading), np.sin(heading)])
                    axes = np.stack((forward, (-forward[1], forward[0])))
                    inside = bool(track._barrier_segments.enclose(position + outline @ axes).all())
                    hit = bool(track.edge_status(position, heading, 4.8, 2.0).barrier_contact)
                    self.assertTrue(inside or hit)
                    counts["missed" if inside and hit else "hit" if hit else "clear"] += 1
                # Sampling can only miss contacts thinner than its spacing.
                self.assertLess(counts["missed"], 5)
                self.assertGreater(min(counts["clear"], counts["hit"]), 20)

    def test_laps_begin_at_the_real_start_line(self) -> None:
        for name, spec in REFERENCE_TRACKS.items():
            with self.subTest(track=name):
                source = json.loads((SOURCE_DIR / f"{name}.geojson").read_text(encoding="utf-8"))
                origin = source["features"][0]["geometry"]["coordinates"][0]
                start = project(spec.get("start", origin), origin)
                track = TrackGeometry.from_file(OUTPUT_DIR / f"{name}.json")
                self.assertLess(np.linalg.norm(track.centerline[0] - start), 5.0)


if __name__ == "__main__":
    unittest.main()
