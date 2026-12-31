from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.parallel_env import ParallelRacingEnv
from racing_event.reward import RewardConfig
from racing_event.track import TrackGeometry
from racing_event.vector_env import VectorizedRacingEnv


ROOT = Path(__file__).resolve().parents[1]
TRACK = TrackGeometry.from_file(ROOT / "tests/fixtures/tracks/synthetic_oval.json")
CONFIG = SimulationConfig.from_file(ROOT / "config/simulation.json")


def fail(env) -> None:
    raise ValueError("no such car")


class ParallelRacingEnvTests(unittest.TestCase):
    def make(self, n_envs: int = 5, workers: int = 2) -> ParallelRacingEnv:
        env = ParallelRacingEnv([TRACK], CONFIG, RewardConfig(), n_envs=n_envs, workers=workers)
        self.addCleanup(env.close)
        return env

    def test_cars_drive_exactly_as_they_do_in_one_process(self) -> None:
        env = self.make()
        singles = [VectorizedRacingEnv([TRACK], CONFIG, RewardConfig(), n_envs=size) for size in (3, 2)]
        observation, _ = env.reset(17)
        expected = [single.reset(seed=(17, worker))[0] for worker, single in enumerate(singles)]
        np.testing.assert_array_equal(observation, np.concatenate(expected))
        rng = np.random.default_rng(3)
        for _ in range(40):
            actions = rng.uniform(-1.0, 1.0, (5, 2))
            active = ~env.done
            result = env.step(actions, active_mask=active)
            lanes = (slice(0, 3), slice(3, 5))
            parts = [single.step(actions[lane], active_mask=active[lane]) for single, lane in zip(singles, lanes)]
            for index in range(4):
                np.testing.assert_array_equal(result[index], np.concatenate([part[index] for part in parts]))

    def test_cars_drive_the_same_where_processes_cannot_be_forked(self) -> None:
        forked = self.make()
        with patch("racing_event.parallel_env.multiprocessing.get_all_start_methods", return_value=["spawn"]):
            started = self.make()
        np.testing.assert_array_equal(started.reset(17)[0], forked.reset(17)[0])
        actions, active = np.full((5, 2), 0.5), np.ones(5, dtype=bool)
        np.testing.assert_array_equal(started.step(actions, active_mask=active)[0], forked.step(actions, active_mask=active)[0])

    def test_reset_touches_only_the_chosen_cars(self) -> None:
        env = self.make()
        before, _ = env.reset(17)
        after, _ = env.reset(indices=[4])
        np.testing.assert_array_equal(after[:4], before[:4])
        self.assertFalse(np.array_equal(after[4], before[4]))

    def test_an_error_in_a_worker_reaches_the_trainer_and_leaves_it_usable(self) -> None:
        env = self.make()
        with self.assertRaisesRegex(ValueError, "no such car"):
            env.each(fail)
        self.assertEqual(env.reset(17)[0].shape[0], 5)


if __name__ == "__main__":
    unittest.main()
