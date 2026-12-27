from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from racing_event.observation import TrainingContract
from tools.train_scripted_imitation import train


ROOT = Path(__file__).resolve().parents[1]


class ScriptedImitationTests(unittest.TestCase):
    def test_lightweight_imitation_run_writes_loadable_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "imitation"
            report = train(type("Args", (), {
                "track_dir": ROOT / "tracks/train",
                "config": ROOT / "config/simulation.json",
                "output_dir": output,
                "margin": 0.7,
                "rounds": 2,
                "epochs": 2,
                "n_envs": 2,
                "steps": 4,
                "seed": 17,
            })())
            self.assertEqual(report["samples"], 32)
            self.assertTrue((output / "policy.pt").exists())
            self.assertTrue((output / "policy.json").exists())
            contract, normalizer = TrainingContract.load(output / "training_contract.json")
        self.assertIsNone(normalizer)
        self.assertEqual(contract.track_ids, ("monaco", "spa"))


if __name__ == "__main__":
    unittest.main()
