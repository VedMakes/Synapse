"""Laps a player drove: which may teach a model, and what they teach."""

from __future__ import annotations

import copy
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.driven_laps import FIELDS, DrivenLap, LapError, load_lap, save_lap, saved_laps
from racing_event.env import RacingEnv
from racing_event.track import TrackGeometry
from racing_event.vector_env import VectorizedRacingEnv
from tools.run_scripted import follow_lap, scripted_action


ROOT = Path(__file__).resolve().parents[1]
CONFIG = SimulationConfig.from_file(ROOT / "config/simulation.json")
TRACK = TrackGeometry.from_file(ROOT / "tests/fixtures/tracks/synthetic_oval.json")


def record_lap(track: TrackGeometry = TRACK, margin: float = 0.6, speed: float = 0.0) -> dict[str, object]:
    """Drive a lap and record it as the game does: from the tick after the car passed the line at ``speed``."""

    env = RacingEnv(track, CONFIG)
    travelled = previous = 0.9 * speed * CONFIG.dt
    env.reset(seed=0, spawn_s=travelled, lateral_offset=0.0, initial_speed=speed, heading_error=0.0)
    samples = []
    while travelled < track.length:
        action = scripted_action(track, CONFIG.car, env.state, margin)
        samples.append([*map(float, env.state.fields[:7]), *map(float, action)])
        env.step(action)
        s = float(track.project(np.array([env.state.x, env.state.y])).s)
        travelled += (s - previous + track.length / 2) % track.length - track.length / 2
        previous = s
    run = {"track_hash": track.content_hash, "crashed": False, "samples": samples}
    return {"fields": list(FIELDS), "tick_hz": CONFIG.tick_hz, "car": asdict(CONFIG.car), "runs": [run]}


class DrivenLapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recording = json.loads(json.dumps(record_lap()))

    def read(self, recording: object) -> DrivenLap:
        return DrivenLap.from_recording(recording, CONFIG, [TRACK])

    def test_a_clean_lap_is_saved_listed_and_read_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            laps = Path(directory) / "laps"
            path = save_lap(json.dumps(self.recording).encode(), laps, CONFIG, [TRACK])
            (laps / "notes.json").write_text("{}")
            (listed,) = saved_laps(laps)
            lap = load_lap(path, CONFIG, [TRACK])
        self.assertEqual((listed["name"], listed["track"]), (path.name, TRACK.track_id))
        self.assertAlmostEqual(listed["lap_time_s"], lap.seconds, places=3)
        self.assertAlmostEqual(lap.seconds, len(self.recording["runs"][0]["samples"]) / CONFIG.tick_hz)

    def test_a_lap_that_starts_at_speed_teaches_a_car_that_starts_standing(self) -> None:
        track = TrackGeometry.from_file(next(ROOT.glob("tracks/*/bahrain.json")))
        lap = DrivenLap.from_recording(record_lap(track, speed=60.0), CONFIG, [track])
        env = RacingEnv(track, CONFIG)
        env.reset(seed=0, spawn_s=0.0, lateral_offset=0.0, initial_speed=0.0, heading_error=0.0)
        for _ in range(300):
            _, _, terminated, _, _ = env.step(follow_lap(track, CONFIG.car, env.state, lap))
            self.assertFalse(terminated)
        self.assertGreater(env.state.speed, 10.0)

    def test_laps_that_cannot_teach_are_refused_with_the_reason(self) -> None:
        def crashed(lap):
            lap["runs"][0]["crashed"] = True

        def hidden_crash(lap):  # As when the game puts the car back on the road after a wall.
            lap["runs"][0]["samples"][50][1] += 3.0

        def through_the_wall(lap):
            for sample in lap["runs"][0]["samples"]:
                sample[1] += 500.0

        def unfinished(lap):
            del lap["runs"][0]["samples"][-30:]

        def late_start(lap):
            del lap["runs"][0]["samples"][:60]

        def other_track(lap):
            lap["runs"][0]["track_hash"] = "0" * 64

        def other_car(lap):
            lap["car"]["max_accel_mps2"] *= 2

        def two_runs(lap):
            lap["runs"] *= 2

        def not_numbers(lap):
            lap["runs"][0]["samples"][3][0] = "far"

        def not_finite(lap):
            lap["runs"][0]["samples"][3][0] = float("nan")

        def too_strong(lap):
            lap["runs"][0]["samples"][3][8] = 5.0

        for spoil, reason in (
            (crashed, "hit a wall"), (hidden_crash, "does not match"), (through_the_wall, "hit a wall"),
            (unfinished, "full lap"), (late_start, "full lap"), (other_track, "track"), (other_car, "car settings"),
            (two_runs, "exactly one"), (not_numbers, "numbers"), (not_finite, "impossible"), (too_strong, "impossible"),
        ):
            with self.subTest(spoil.__name__):
                lap = copy.deepcopy(self.recording)
                spoil(lap)
                with self.assertRaisesRegex(LapError, reason):
                    self.read(lap)
        for nonsense in (None, [], {}, {"fields": list(FIELDS)}):
            with self.assertRaises(LapError):
                self.read(nonsense)

    def test_a_refused_lap_leaves_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(LapError):
                save_lap(b"[[[", Path(directory), CONFIG, [TRACK])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_the_teacher_repeats_the_player_on_their_own_line(self) -> None:
        lap = self.read(self.recording)
        env = RacingEnv(TRACK, CONFIG)
        env.reset(seed=0, spawn_s=0.0, lateral_offset=0.0, initial_speed=0.0, heading_error=0.0)
        for ticks, sample in enumerate(self.recording["runs"][0]["samples"]):
            if sample[3] > 0.9 * lap.speed.max():
                break
            env.step(np.array(sample[7:]))
        np.testing.assert_allclose(follow_lap(TRACK, CONFIG.car, env.state, lap), sample[7:], atol=0.05)
        self.assertGreater(ticks, 0)

    def test_a_lap_teaches_as_safely_as_the_scripted_driver(self) -> None:
        def crashes(teacher) -> int:
            env = VectorizedRacingEnv((TRACK,), CONFIG, None, n_envs=16)
            env.reset(seed=3)
            total = 0
            for _ in range(300):
                _, _, terminated, truncated, _ = env.step(teacher(TRACK, CONFIG.car, env.state))
                total += int(terminated.sum())
                ended = np.flatnonzero(terminated | truncated)
                if ended.size:
                    env.reset(indices=ended)
            return total

        # Some cars start too fast for the corner ahead, whoever drives them.
        self.assertLessEqual(crashes(partial(follow_lap, lap=self.read(self.recording))), crashes(scripted_action))


if __name__ == "__main__":
    unittest.main()
