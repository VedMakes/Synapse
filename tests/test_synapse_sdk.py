from __future__ import annotations

import importlib.util
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import synapse

ROOT = Path(__file__).resolve().parents[1]

PARSE_ARGS = """
    "--output-dir", "run",
    "--steps", "1",
    "--budget-steps", "1",
    "--n-envs", "1",
    "--rollout-length", "1",
    "--seed", "1",
"""

IMPORT_WITHOUT_TORCH = f"""
import sys
sys.modules["torch"] = None  # any import of torch now raises ImportError

import argparse
from types import SimpleNamespace
import tempfile

import synapse

args = synapse.parse_args([{PARSE_ARGS}])
assert args.device == "cpu", args.device
args = synapse.parse_args([{PARSE_ARGS}] + ["--device", "cuda"])
assert args.device == "cuda", args.device

with tempfile.TemporaryDirectory() as directory:
    sdk_args = argparse.Namespace(
        _synapse_env=SimpleNamespace(observation_size=4, training_contract=None, reward_config=None),
        config="run_config.json",
    )
    try:
        synapse.save(object(), directory + "/output", sdk_args)
    except ImportError as exc:
        assert "PyTorch" in str(exc), exc
    else:
        raise AssertionError("save should report a clear error without torch")
print("ok")
"""


class SynapseSdkTests(unittest.TestCase):
    def test_import_and_parse_args_work_without_torch(self) -> None:
        result = subprocess.run(
            [sys.executable, "-c", IMPORT_WITHOUT_TORCH],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_save_uses_the_packaged_racing_event_export_helper(self) -> None:
        source = inspect.getsource(synapse.save)
        self.assertIn("racing_event.onnx_export", source)
        self.assertNotIn("tools.export_onnx", source)
        from racing_event.onnx_export import export_torch_policy as packaged
        from tools.export_onnx import export_torch_policy as legacy

        self.assertIs(legacy, packaged)

    def test_wheel_contains_sdk_packages_and_imports_from_isolated_directory(self) -> None:
        if importlib.util.find_spec("pip") is None or importlib.util.find_spec("setuptools") is None:
            self.skipTest("wheel smoke check requires pip and setuptools")
        build_artifacts = (ROOT / "build", ROOT / "racing_event.egg-info")
        preexisting = {path for path in build_artifacts if path.exists()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheelhouse = root / "wheelhouse"
            wheelhouse.mkdir()
            try:
                built = subprocess.run(
                    [
                        sys.executable, "-m", "pip", "wheel", str(ROOT),
                        "--no-deps", "--no-build-isolation",
                        # The dev venv may be newer than the pinned runtime; the
                        # wheel is only inspected, never installed here.
                        "--ignore-requires-python",
                        "-w", str(wheelhouse),
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                )
            finally:
                for path in build_artifacts:
                    if path not in preexisting:
                        shutil.rmtree(path, ignore_errors=True)
            if built.returncode != 0:
                self.skipTest("could not build a wheel here: " + built.stderr.strip().splitlines()[-1])
            wheels = list(wheelhouse.glob("*.whl"))
            self.assertEqual(len(wheels), 1)
            site = root / "site"
            with zipfile.ZipFile(wheels[0]) as archive:
                names = archive.namelist()
                self.assertIn("synapse/__init__.py", names)
                self.assertIn("racing_event/onnx_export.py", names)
                self.assertFalse([name for name in names if name.startswith("tools/")])
                archive.extractall(site)
            isolated = root / "isolated"
            isolated.mkdir()
            environment = dict(os.environ, PYTHONPATH=str(site))
            script = (
                "import sys\n"
                "sys.modules['torch'] = None\n"
                "import synapse\n"
                f"args = synapse.parse_args([{PARSE_ARGS}])\n"
                "print(args.device)\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=isolated,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "cpu")


if __name__ == "__main__":
    unittest.main()
