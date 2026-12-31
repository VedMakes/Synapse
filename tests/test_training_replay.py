from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest("PyTorch is not installed") from error

from racing_event.config import SimulationConfig
from racing_event.observation import TrainingContract
from racing_event.participant_model import build_policy_from_model
from racing_event.ppo import FixedMLPActorCritic
from racing_event.track import TrackGeometry
from racing_event.training_replay import BestLaps, lap_rank
from racing_event.trajectory import load_replay

ROOT = Path(__file__).parents[1]


class BestLapsTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        data = json.loads((ROOT / "config/simulation.json").read_text())
        data["episode"]["max_steps"] = 5
        self.config = SimulationConfig.from_dict(data)
        self.tracks = [TrackGeometry.from_file(ROOT / f"tracks/train/{name}.json") for name in ("monaco", "spa")]
        contract = TrainingContract.for_config(self.config, track_ids=["monaco"], track_hashes=["0" * 64])
        self.policy = FixedMLPActorCritic(observation_size=contract.observation.size)

    def summary(self) -> dict:
        return json.loads((self.output / "best_laps.json").read_text())

    def test_the_last_policy_drives_every_track(self) -> None:
        laps = BestLaps(self.output, self.tracks, self.config)
        laps.submit(self.policy, None, 7, wait=True)
        laps.close()
        summary = self.summary()
        self.assertIsNone(summary["error"])
        self.assertEqual({name: lap["update"] for name, lap in summary["tracks"].items()}, {"monaco": 7, "spa": 7})
        self.assertEqual(load_replay(self.output / "best_laps/spa.json")["result"]["steps"], 5)
        self.assertEqual(sorted(path.name for path in (self.output / "best_laps").iterdir()), ["monaco.json", "spa.json"])

    def test_the_fastest_finished_lap_wins_and_until_then_the_furthest_drive(self) -> None:
        worst_first = [
            ("dnf_crash", 40.0, None), ("dnf_crash", 3100.0, None),
            ("finished", 3005.0, 95.0), ("finished", 2999.0, 85.0),
        ]
        ranks = [
            lap_rank(SimpleNamespace(status=status, final_distance_m=distance, lap_time_s=seconds))
            for status, distance, seconds in worst_first
        ]
        self.assertEqual(ranks, sorted(ranks))

    def test_a_drive_that_is_no_better_changes_nothing(self) -> None:
        laps = BestLaps(self.output, self.tracks[:1], self.config)
        for update in (1, 2):
            laps.submit(self.policy, None, update, wait=True)
        laps.close()
        self.assertEqual(self.summary()["tracks"]["monaco"]["update"], 1)

    def test_a_participant_network_drives_where_processes_cannot_be_forked(self) -> None:
        model = ROOT / "participant_code" / "model.py"
        policy, _ = build_policy_from_model(model, self.policy.observation_size)
        laps = BestLaps(self.output, self.tracks[:1], self.config, model)
        laps._context = multiprocessing.get_context("spawn")
        laps.submit(policy, None, 3, wait=True)
        laps.close()
        self.assertIsNone(self.summary()["error"])
        self.assertEqual(self.summary()["tracks"]["monaco"]["update"], 3)

    def test_a_failed_drive_is_reported_and_keeps_the_laps(self) -> None:
        laps = BestLaps(self.output, self.tracks[:1], self.config)
        laps.submit(self.policy, None, 1, wait=True)
        laps.close()
        laps.submit(self.policy, "not a normalizer", 2, wait=True)
        laps.close()
        self.assertIn("str", self.summary()["error"])
        self.assertEqual(self.summary()["tracks"]["monaco"]["update"], 1)
        self.assertEqual([path.name for path in (self.output / "best_laps").iterdir()], ["monaco.json"])


if __name__ == "__main__":
    unittest.main()
