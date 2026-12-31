"""Trained drivers on this computer, as the game's practice page gets them."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.arena import driver_documents


class DriverDocumentsTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name) / "runs"
        for name, files in (("fast", ("design.json", "policy.pt")), ("untrained", ("design.json",)), ("old", ("policy.pt",))):
            (self.runs / name).mkdir(parents=True)
            for file in files:
                (self.runs / name / file).write_text('{"steps": 1}')
        self.documents = driver_documents(self.runs, Path(folder.name) / "exports")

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


if __name__ == "__main__":
    unittest.main()
