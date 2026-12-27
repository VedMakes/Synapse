"""Regression tests for the standalone renderer replay bundler."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.evaluation import evaluate_policy
from racing_event.track import TrackGeometry
from racing_event.trajectory import ReplayWriter, load_replay, replay_header, replay_result, validate_replay
from racing_event.vector_env import VectorizedRacingEnv
from renderer.build_replay import bundle_replays


ROOT = Path(__file__).resolve().parents[1]
TRACK = TrackGeometry.from_file(ROOT / "tests/fixtures/tracks/synthetic_oval.json")
CONFIG = SimulationConfig.from_file(ROOT / "config/simulation.json")
PAYLOAD = "</script><script>alert(1)</script>"


def coast(observations: np.ndarray) -> np.ndarray:
    return np.zeros((len(observations), 2), dtype=np.float64)


class BuildReplayRendererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.racer_a = self.tmp_path / "racer_a.json"
        self.racer_b = self.tmp_path / "racer_b.json"
        self.record(self.racer_a, f"racer-a-{PAYLOAD}")
        self.record(self.racer_b, f"racer-b-{PAYLOAD}")

    def record(self, path: Path, participant_id: str) -> None:
        header = replay_header(TRACK, CONFIG, participant_id=participant_id, mode="evaluation")
        env = VectorizedRacingEnv(TRACK, CONFIG, n_envs=1)
        with ReplayWriter(path, header) as writer:
            result = evaluate_policy(env, coast, max_steps=2, frame_sink=writer.append)
            writer.finish(replay_result(result, CONFIG.tick_hz))

    def test_bundle_validates_and_escapes_script_data(self) -> None:
        output = self.tmp_path / "battle.html"
        bundle_replays(self.racer_a, self.racer_b, output)
        html = output.read_text(encoding="utf-8")
        self.assertNotIn(PAYLOAD, html)
        escaped = "\\u003c/script\\u003e\\u003cscript\\u003ealert(1)\\u003c/script\\u003e"
        self.assertEqual(html.count(escaped), 2)
        for script_id, path in (("replay-data-a", self.racer_a), ("replay-data-b", self.racer_b)):
            marker = f'<script id="{script_id}" type="application/json">\n'
            encoded = html.split(marker, 1)[1].split("\n</script>", 1)[0]
            self.assertEqual(validate_replay(json.loads(encoded)), load_replay(path))

    def test_bundle_needs_no_neighbouring_files(self) -> None:
        output = self.tmp_path / "battle.html"
        bundle_replays(self.racer_a, self.racer_b, output)
        html = output.read_text(encoding="utf-8")
        imports = json.loads(html.split('<script type="importmap">', 1)[1].split("</script>", 1)[0])["imports"]
        app = html.rsplit('<script type="module">', 1)[1]
        prefix = "data:text/javascript;base64,"
        self.assertTrue(all(url.startswith(prefix) for url in imports.values()))
        sources = [app, *(base64.b64decode(url.removeprefix(prefix)).decode("utf-8") for url in imports.values())]
        used = {name for source in sources for name in re.findall(r"^import .* from '([^']+)';", source, flags=re.MULTILINE)}
        self.assertEqual(used, set(imports))
        self.assertFalse(any(name.startswith(".") for name in used))

    def test_rejects_invalid_input_and_output_overwrite(self) -> None:
        output = self.tmp_path / "battle.html"
        before_a = self.racer_a.read_bytes()
        before_b = self.racer_b.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            bundle_replays(self.racer_a, self.racer_b, self.racer_a)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            bundle_replays(self.racer_a, self.racer_b, self.racer_b)
        self.assertEqual(self.racer_a.read_bytes(), before_a)
        self.assertEqual(self.racer_b.read_bytes(), before_b)
        self.racer_b.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            bundle_replays(self.racer_a, self.racer_b, output)
        self.assertFalse(output.exists())

    def test_direct_script_execution_bootstraps_imports(self) -> None:
        output = self.tmp_path / "battle.html"
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "renderer/build_replay.py"),
                "--racer-a", str(self.racer_a),
                "--racer-b", str(self.racer_b),
                "--output", str(output),
            ],
            cwd=self.tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        html = output.read_text(encoding="utf-8")
        self.assertNotIn(PAYLOAD, html)
        self.assertIn("\\u003c/script\\u003e", html)


if __name__ == "__main__":
    unittest.main()
