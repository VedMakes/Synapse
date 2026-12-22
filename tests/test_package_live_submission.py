from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from racing_event.observation import TrainingContract
from tests.test_model_artifact import CONFIG, ROOT, TRACK, write_artifact
from tools.package_live_submission import (
    DEFAULT_CONFIG,
    package_live_submission,
    package_onnx_submission,
)


class PackageLiveSubmissionTests(unittest.TestCase):
    def minimal_source(self, root: Path, name: str = "source") -> Path:
        source = root / name
        source.mkdir()
        (source / "manifest.json").write_text("{}", encoding="utf-8")
        (source / "weights.npz").write_bytes(b"")
        return source

    def runnable_source(self, root: Path, name: str = "source") -> Path:
        source = root / name
        source.mkdir()
        shutil.copy(DEFAULT_CONFIG, source / "run_config.json")
        write_artifact(source / "artifact")
        return source

    def imported_onnx_source(self, root: Path, name: str = "source") -> Path:
        source = root / name
        source.mkdir()
        (source / "manifest.json").write_text(json.dumps({"format": "synapse_onnx_policy"}), encoding="utf-8")
        (source / "model.onnx").write_bytes(b"fake-onnx")
        TrainingContract.for_config(
            CONFIG,
            track_ids=(TRACK.track_id,),
            track_hashes=(TRACK.content_hash,),
        ).save(source / "training_contract.json")
        return source

    def test_explicit_missing_config_is_rejected_for_both_packages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.minimal_source(root)
            missing = root / "missing-config.json"
            cases = (
                ("live", lambda output: package_live_submission(source, output, config=missing)),
                ("onnx", lambda output: package_onnx_submission(source, output, config=missing)),
            )
            for label, build in cases:
                with self.subTest(package=label):
                    output = root / f"{label}-package"
                    with self.assertRaisesRegex(ValueError, "config must be an existing regular file"):
                        build(output)
                    self.assertFalse(output.exists())

    def test_unsafe_participant_ids_are_rejected_for_both_packages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.minimal_source(root)
            bad_ids = (
                "",
                " ",
                "team\nb",
                "team\rb",
                "team\x00b",
                "team;rm -rf /",
                "team`whoami`",
                "team$(id)",
                "../team",
                "team/other",
                "team\\other",
                "team id",
                "-team",
                ".team",
                "team|cat",
            )
            for index, participant_id in enumerate(bad_ids):
                for label, build in (
                    ("live", package_live_submission),
                    ("onnx", package_onnx_submission),
                ):
                    with self.subTest(participant_id=participant_id, package=label):
                        output = root / f"{label}-{index}"
                        with self.assertRaisesRegex(ValueError, "participant_id"):
                            build(source, output, participant_id=participant_id)
                        self.assertFalse(output.exists())

    def test_live_package_quotes_readme_command_and_round_trips(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            source = self.imported_onnx_source(root)
            output = root / "live package with space"
            with patch(
                "tools.package_live_submission.load_onnx_artifact",
                return_value=SimpleNamespace(observation_size=23),
            ):
                package_live_submission(
                    source,
                    output,
                    config=DEFAULT_CONFIG,
                    participant_id="team-a",
                )
            manifest = json.loads((output / "package_manifest.json").read_text(encoding="utf-8"))
            command = manifest["recommended_command"]
            self.assertEqual(manifest["source_kind"], "imported_onnx")
            self.assertEqual(manifest["track_id"], "monaco")
            self.assertEqual(manifest["participant_id"], "team-a")
            self.assertTrue((output / "tracks" / "monaco.json").is_file())
            self.assertEqual(manifest["track_path"], "tracks/monaco.json")
            readme = (output / "README.md").read_text(encoding="utf-8")
            command_line = readme.split("```bash\n", 1)[1].split("\n```", 1)[0]
            self.assertEqual(command_line, shlex.join(command))
            self.assertEqual(shlex.split(command_line), command)
            self.assertIn("'", command_line)

    def test_model_only_package_still_builds_with_explicit_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.imported_onnx_source(root)
            output = root / "onnx-package"
            with patch(
                "tools.package_live_submission.load_onnx_artifact",
                return_value=SimpleNamespace(observation_size=23),
            ):
                package_onnx_submission(
                    source,
                    output,
                    config=DEFAULT_CONFIG,
                    participant_id="team-b",
                )
            manifest = json.loads((output / "package_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["kind"], "synapse_onnx_submission_package")
            self.assertEqual(manifest["participant_id"], "team-b")
            self.assertTrue((output / "submission" / "model.onnx").is_file())
            self.assertFalse((output / "tracks").exists())
            self.assertIn("team-b", (output / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
