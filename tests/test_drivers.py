"""Trained drivers on this computer, as the game's practice page gets them."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.observation import RunningObservationNormalizer, TrainingContract
from tools.arena import driver_documents
from tools.drivers import ROOT, SUBMISSION_FILES


class DriverDocumentsTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name) / "runs"
        for name, files in (("fast", ("design.json", "policy.pt")), ("untrained", ("design.json",)), ("old", ("policy.pt",))):
            (self.runs / name).mkdir(parents=True)
            for file in files:
                (self.runs / name / file).write_text('{"steps": 1}')
        self.documents = driver_documents(self.runs)

    def test_only_drivers_that_can_race_are_listed(self) -> None:
        self.assertEqual(json.loads(self.documents["drivers.json"]({})), ["fast"])

    def test_unknown_names_are_refused(self) -> None:
        for query in ({}, {"name": ["untrained"]}, {"name": ["../runs/fast"]}):
            with self.subTest(query=query), self.assertRaisesRegex(ValueError, "no such driver"):
                self.documents["driver/model.onnx"](query)

    def test_a_failed_export_gives_its_reason(self) -> None:
        with patch("tools.drivers.subprocess.run") as run:
            run.return_value.returncode = 2
            run.return_value.stderr = "warning\nthe model is damaged\n"
            with self.assertRaisesRegex(ValueError, "^the model is damaged$"):
                self.documents["driver/manifest.json"]({"name": ["fast"]})

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "onnx", "onnxruntime")),
        "exporting a driver needs PyTorch and requirements-evaluator.lock",
    )
    def test_a_driver_is_exported_only_when_it_has_learned_more(self) -> None:
        from racing_event.ppo import FixedMLPActorCritic

        directory = self.runs / "fast"
        (directory / "run_config.json").write_bytes((ROOT / "config" / "simulation.json").read_bytes())
        config = SimulationConfig.from_file(directory / "run_config.json")
        contract = TrainingContract.for_config(config, track_ids=["here"], track_hashes=["0" * 64])
        size = contract.observation.size
        normalizer = RunningObservationNormalizer(size)
        normalizer.update(np.ones((2, size)))
        contract.save(directory / "training_contract.json", normalizer=normalizer)

        def exported() -> list[bytes]:
            return [self.documents[f"driver/{name}"]({"name": ["fast"]}) for name in SUBMISSION_FILES]

        FixedMLPActorCritic(observation_size=size).save_artifact(directory / "policy.pt")
        first = exported()
        with patch("tools.drivers.subprocess.run") as export:
            self.assertEqual(exported(), first)
        export.assert_not_called()
        FixedMLPActorCritic(observation_size=size).save_artifact(directory / "policy.pt")
        self.assertNotEqual(exported(), first)


if __name__ == "__main__":
    unittest.main()
