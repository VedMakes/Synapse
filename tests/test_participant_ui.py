from __future__ import annotations

import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from threading import Lock, Thread
import time
import unittest
from unittest.mock import Mock, patch

from racing_event.portable import WINDOWS
from racing_event.reward import SIGNAL_NAMES
from tools import participant_ui as ui
from tools.build_reference_tracks import REFERENCE_TRACKS
from tools.participant_ui import (
    ROOT,
    TrainingProcess,
    build_training_command,
    check_participant_model,
    parse_update_line,
    public_maps,
)


class ParticipantUiTests(unittest.TestCase):
    def test_standalone_cli_starts_without_pythonpath_from_another_directory(self) -> None:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "tools/participant_ui.py"), "--port", str(port)],
                cwd=directory, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        self.fail(process.communicate()[0])
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    try:
                        connection.request("GET", "/api/status")
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertEqual(json.loads(response.read())["state"], "idle")
                        return
                    except ConnectionRefusedError:
                        time.sleep(.05)
                    finally:
                        connection.close()
                self.fail("standalone dashboard did not become ready")
            finally:
                process.terminate()
                process.communicate(timeout=5)

    def test_update_line_is_parsed_for_dashboard_metrics(self) -> None:
        line = "update 3: steps 768/10000 return=-2.500 lap=0.125 speed=21.250 m/s crash=0.250 off_track=0.375"
        self.assertEqual(
            parse_update_line(line),
            {
                "update": 3,
                "budget_used": 768,
                "budget_steps": 10000,
                "return": -2.5,
                "lap": 0.125,
                "speed": 21.25,
                "crash": 0.25,
                "off_track": 0.375,
            },
        )

    def test_update_line_exposes_checkpoint_zone_progress(self) -> None:
        line = "update 4: steps 1024/10000 return=1.000 lap=0.250 speed=20.000 m/s crash=0.000 off_track=0.100 zones=6.500"
        self.assertEqual(parse_update_line(line)["zones"], 6.5)

    def test_a_name_is_all_it_takes_to_train_a_driver(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, "RUNS", Path(directory)):
            command = build_training_command({"name": "speedy", "steps": 16})
            self.assertEqual(Path(command[command.index("--output-dir") + 1]), Path(directory) / "speedy")
            self.assertEqual(Path(command[1]), ROOT / "tools" / "train_participant.py")
            self.assertEqual(command[command.index("--device") + 1], "cpu")
            self.assertNotIn("--model", command)
            for name in ("../outside", "a/b", "a\\b", "", "x" * 41, None, 3):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "driver's name"):
                    build_training_command({"name": name})

    def test_a_driver_keeps_the_network_it_started_with(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, "RUNS", Path(directory)), patch.object(
            ui, "_model_identity", return_value={}
        ):
            for form in ({"own_network": True}, {"model": "participant_code/model.py"}):  # The second is an older design.
                command = build_training_command({"name": "speedy", **form})
                self.assertEqual(Path(command[command.index("--model") + 1]), ui.OWN_NETWORK)
            kept = Path(directory) / "speedy" / "model_source.py"
            kept.write_text("# the network it learned with\n")
            command = build_training_command({"name": "speedy", "own_network": True})
            self.assertEqual(Path(command[command.index("--model") + 1]), kept)

    @unittest.skipUnless(sys.platform.startswith("linux"), "only Linux tells the memory use of a process tree")
    def test_process_resource_snapshot_reports_a_process_tree(self) -> None:
        snapshot = ui._process_resource_snapshot(os.getpid())
        self.assertIn(snapshot["scope"], {"process_tree", "child_processes"})
        self.assertGreaterEqual(snapshot["pids"], 1)

    def test_reward_and_rays_of_the_form_are_saved_with_the_driver(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, "RUNS", Path(directory)):
            # The order of the rays is the order the network sees them in.
            build_training_command({"name": "speedy", "reward_weights": {"progress": "4.5", "crash": "-20"}, "ray_angles_deg": "30,-30,0"})
            saved = {name: json.loads((Path(directory) / "speedy" / f"{name}.json").read_text()) for name in ("reward_config", "run_config", "run_identity")}
        self.assertEqual(saved["reward_config"]["weights"]["progress"], 4.5)
        self.assertEqual(set(saved["reward_config"]["weights"]), set(SIGNAL_NAMES))
        self.assertEqual(saved["run_config"]["sensors"]["ray_angles_deg"], [30.0, -30.0, 0.0])
        self.assertEqual(saved["run_identity"]["ray_angles_deg"], [30.0, -30.0, 0.0])
        self.assertEqual(saved["run_identity"]["ray_count"], 3)
        self.assertTrue(saved["run_identity"]["reward_sha256"])

    def test_rays_may_reach_but_not_pass_ninety_degrees(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, "RUNS", Path(directory)):
            build_training_command({"name": "edge", "ray_angles_deg": "-90,0,90"})
            with patch.object(ui, "_require_cuda") as probe:
                with self.assertRaisesRegex(ValueError, r"\[-90, 90\]"):
                    build_training_command({"name": "over", "ray_angles_deg": "-90,0,90.01", "processor": "gpu"})
                probe.assert_not_called()
            self.assertFalse((Path(directory) / "over").exists())

    def test_model_check_refuses_wrong_rays_before_it_starts(self) -> None:
        with patch.object(ui.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "ray_angles_deg"):
                check_participant_model({"ray_angles_deg": "91,0,-90"})
        run.assert_not_called()

    def test_model_check_passes_form_rays_to_the_checker_config(self) -> None:
        captured: dict[str, object] = {}

        def run(command, **_kwargs):
            config_path = Path(command[command.index("--config") + 1])
            captured["config"] = json.loads(config_path.read_text(encoding="utf-8"))
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"obs_size": 27}), stderr="")

        with patch.object(ui.subprocess, "run", side_effect=run):
            result = check_participant_model({"ray_angles_deg": "-45,0,45"})
        self.assertEqual(captured["config"]["sensors"]["ray_angles_deg"], [-45.0, 0.0, 45.0])
        self.assertEqual(result["obs_size"], 27)

    def test_a_driver_cannot_continue_with_other_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, "RUNS", Path(directory)):
            form = {"name": "speedy", "reward_weights": {"progress": "4"}, "ray_angles_deg": "-30,0,30"}
            build_training_command(form)
            files = [Path(directory) / "speedy" / name for name in ("run_config.json", "reward_config.json", "run_identity.json")]
            before = [file.read_bytes() for file in files]
            with self.assertRaisesRegex(ValueError, r"different (config_hash|ray_angles_deg)"):
                build_training_command({**form, "ray_angles_deg": "-90,0,90"})
            self.assertEqual([file.read_bytes() for file in files], before)

    def test_public_map_selector_has_every_development_map(self) -> None:
        maps = public_maps()
        self.assertGreater(len(maps[0]["centerline"]), 3)
        self.assertEqual(
            {item["id"] for item in maps},
            set(REFERENCE_TRACKS),
        )

    def test_training_position_metric_preserves_nested_car_locations(self) -> None:
        line = 'SYNAPSE_METRIC {"kind":"training_progress","training_position":{"kind":"training_position","update":2,"cars":[{"lane":0,"track_id":"monaco","x":1.5,"y":-2.0,"heading":0.2,"progress_fraction":0.1,"zones_reached":2}]}}'
        metric = ui.parse_metric_line(line)
        self.assertEqual(metric["training_position"]["cars"][0]["track_id"], "monaco")

    def test_numeric_inputs_reject_fractional_boolean_and_infinite_values(self) -> None:
        for value in (1.5, True, float("nan"), float("inf"), "not-a-number"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_training_command({"name": "speedy", "steps": value})

    def test_stop_reaches_a_terminal_stopped_state(self) -> None:
        process = TrainingProcess()
        process.start_command(
            [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(10)"],
            kind="test",
        )
        for _ in range(20):
            if process.snapshot()["running"]:
                break
            time.sleep(0.01)
        self.assertTrue(process.snapshot()["running"])
        process.stop()
        for _ in range(100):
            snapshot = process.snapshot()
            if not snapshot["running"]:
                break
            time.sleep(0.02)
        self.assertFalse(snapshot["running"])
        self.assertEqual(snapshot["state"], "stopped")

    def test_stop_ends_everything_the_trainer_started(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            beat = Path(directory) / "beat"
            child = "import pathlib, sys, time\nwhile True: pathlib.Path(sys.argv[1]).write_text(str(time.time())); time.sleep(.02)"
            code = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}, sys.argv[1]]); time.sleep(10)"
            process = TrainingProcess()
            process.start_command([sys.executable, "-c", code, str(beat)], kind="tree-test")
            self.addCleanup(process.stop)
            wait_for(beat.exists)
            process.stop()
            wait_for(lambda: not process.snapshot()["running"])
            time.sleep(.2)
            last = beat.read_text()
            time.sleep(.2)
            self.assertEqual(beat.read_text(), last)

    def test_stop_survives_trailing_metrics_and_successful_exit(self) -> None:
        process = TrainingProcess()
        code = (
            "import time, signal, sys\n"
            "from racing_event.portable import STOP_SIGNALS\n"
            "def stop(*_):\n"
            " print('update 1: steps 2/16 return=0 lap=0 speed=0 m/s crash=0 off_track=0', flush=True)\n"
            " time.sleep(.1)\n"
            " sys.exit(0)\n"
            "for name in STOP_SIGNALS: signal.signal(name, stop)\n"
            "print('ready', flush=True)\n"
            "for _ in range(200): time.sleep(.05)\n"  # Windows only runs the handler between two calls.
        )
        process.start_command([sys.executable, "-c", code], kind="test")
        self.addCleanup(process.stop)
        wait_for(lambda: "ready" in process.snapshot()["lines"])
        process.stop()
        wait_for(lambda: not process.snapshot()["running"])
        snapshot = process.snapshot()
        self.assertEqual(snapshot["metrics"]["budget_used"], 2)
        self.assertEqual(snapshot["state"], "stopped")
        self.assertEqual(snapshot["returncode"], 0)
        self.assertIsNone(snapshot["error"])

    def test_stopping_a_real_training_saves_it(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as directory, patch.object(ui, "RUNS", Path(directory)):
            process = TrainingProcess()
            process.start({"name": "stopped", "n_envs": 64, "rollout_length": 16, "teacher_rounds": 0})
            self.addCleanup(process.stop)
            wait_for(lambda: "update" in process.snapshot()["metrics"] or not process.snapshot()["running"], timeout=90)
            process.stop()
            wait_for(lambda: not process.snapshot()["running"], timeout=60)
            snapshot = process.snapshot()
            self.assertEqual((snapshot["state"], snapshot["returncode"]), ("stopped", 0), snapshot["lines"])
            self.assertTrue(any(line.startswith("saved reference run") for line in snapshot["lines"]), snapshot["lines"])

    def test_stale_output_and_completion_cannot_change_new_process(self) -> None:
        process = TrainingProcess()
        process.start_command([sys.executable, "-c", "import time; time.sleep(10)"], kind="new")
        self.addCleanup(process.stop)
        before = process.snapshot()
        old = Mock(stdout=io.StringIO("old trailing output\n"))
        old.wait.return_value = 0
        process._read_output(old)
        self.assertEqual(process.snapshot(), before)
        process.stop()
        wait_for(lambda: not process.snapshot()["running"])

    def test_second_start_is_rejected_before_snapshot_preparation(self) -> None:
        process = TrainingProcess()
        process.start_command([sys.executable, "-c", "import time; time.sleep(10)"], kind="test")
        self.addCleanup(process.stop)
        with patch.object(ui, "build_training_command") as prepare:
            with self.assertRaisesRegex(RuntimeError, "already running"):
                process.start({"name": "must-not-be-created"})
        prepare.assert_not_called()
        process.stop()
        wait_for(lambda: not process.snapshot()["running"])

    def test_spawn_failure_is_terminal_and_can_be_retried(self) -> None:
        process = TrainingProcess()
        with self.assertRaises(OSError):
            process.start_command([str(ROOT / "missing-python")], kind="test")
        self.assertEqual(process.snapshot()["state"], "failed")
        self.assertFalse(process.snapshot()["running"])
        process.start_command([sys.executable, "-c", "print('retried')"], kind="test")
        wait_for(lambda: not process.snapshot()["running"])
        self.assertEqual(process.snapshot()["state"], "completed")

    def test_malformed_metrics_do_not_drop_process_supervision(self) -> None:
        process = TrainingProcess()
        bad_line = "update 1: steps 2/16 return=nan lap=0 speed=0 m/s crash=0 off_track=0"
        self.assertIsNone(parse_update_line(bad_line))
        process.start_command([sys.executable, "-c", f"import time; print({bad_line!r}, flush=True); time.sleep(.2)"], kind="test")
        self.addCleanup(process.stop)
        wait_for(lambda: bad_line in process.snapshot()["lines"])
        self.assertTrue(process.snapshot()["running"])
        wait_for(lambda: not process.snapshot()["running"])
        self.assertEqual(process.snapshot()["state"], "completed")
        self.assertEqual(process.snapshot()["metrics"], {})

def wait_for(predicate, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for process/request state")
        time.sleep(.01)


class ParticipantUiApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, value in (("PROCESS", TrainingProcess()), ("ACTION_LOCK", Lock()), ("RUNS", self.root)):
            patcher = patch.object(ui, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.server = ui.LocalServer(("127.0.0.1", 0), ui.Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self) -> None:
        ui.PROCESS.stop()
        wait_for(lambda: not ui.PROCESS.snapshot()["running"])
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, path, payload=None, *, method="POST", headers=None, raw=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=20)
        body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else b"")
        connection.request(method, path, body, headers or {"Content-Type": "application/json"})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def post(self, path, form):
        status, _, body = self.request(path, form)
        return status, json.loads(body)

    def test_request_length_and_encoding_fail_promptly_for_all_post_routes(self) -> None:
        for route in ("/api/start", "/api/extend", "/api/check-model", "/api/evaluate-both", "/api/stop"):
            for length in ("-1", "16385", "nonsense", "999999999999999999"):
                with self.subTest(route=route, length=length):
                    code, _, body = self.request(route, headers={"Content-Length": length}, raw=b"")
                    self.assertEqual(code, 400, body)
        for raw in (b"\xff", b"[]", b"{"):
            self.assertEqual(self.request("/api/start", raw=raw)[0], 400)
        self.assertEqual(self.request("/api/extend", headers={"Transfer-Encoding": "chunked"}, raw=b"0\r\n\r\n")[0], 400)
        self.assertFalse(ui.PROCESS.snapshot()["running"])

    def test_cross_origin_and_rebound_host_cannot_control_or_read_dashboard(self) -> None:
        for headers in (
            {"Origin": "https://untrusted.example"},
            {"Origin": "null"},
            {"Host": f"untrusted.example:{self.server.server_port}"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            with self.subTest(headers=headers):
                code, _, _ = self.request("/api/start", headers=headers)
                self.assertEqual(code, 403)
                self.assertFalse(ui.PROCESS.snapshot()["running"])
        code, _, _ = self.request("/api/status", method="GET", headers={"Host": "untrusted.example"})
        self.assertEqual(code, 403)
        code, _, _ = self.request("/api/stop", headers={"Origin": f"http://127.0.0.1:{self.server.server_port}"})
        self.assertEqual(code, 200)

    def test_report_is_served_only_from_inside_its_run_and_within_a_size_limit(self) -> None:
        report = self.driver() / "training_report.md"
        report.write_text("# Participant report\n")
        status, headers, body = self.request("/api/report?name=speedy", method="GET")
        self.assertEqual((status, body), (200, report.read_bytes()))
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        report.write_bytes(b"x" * (ui.MAX_REPORT_BYTES + 1))
        self.assertEqual(self.request("/api/report?name=speedy", method="GET")[0], 413)
        report.unlink()
        self.assertEqual(self.request("/api/report?name=speedy", method="GET")[0], 404)
        if not WINDOWS:
            report.symlink_to(ROOT / "README.md")
            self.assertEqual(self.request("/api/report?name=speedy", method="GET")[0], 404)
            report.unlink()
            os.mkfifo(report)  # Opening it would wait for ever.
            self.assertEqual(self.request("/api/report?name=speedy", method="GET")[0], 404)

    def get(self, path):
        status, _, body = self.request(path, method="GET")
        return status, json.loads(body)

    def driver(self, name="speedy", *, steps=64, used=0, **files) -> Path:
        """Save the files of a driver; ``files`` are JSON values by name."""
        directory = self.root / name
        directory.mkdir()
        files = {"design": {"steps": steps, "seed": 17}, "training_state": {"budget_used": used, "budget_steps": steps}, **files}
        for file, value in files.items():
            (directory / f"{file}.json").write_text(json.dumps(value))
        return directory

    def test_pages_and_answers_cannot_be_framed_and_pages_load_only_our_files(self) -> None:
        for path in ("/", "/lap.html", "/workshop.js", "/api/status"):
            with self.subTest(path=path):
                status, headers, _ = self.request(path, method="GET")
                self.assertEqual(status, 200)
                self.assertEqual(headers["X-Frame-Options"], "DENY")
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        for path in ("/", "/lap.html"):
            policy = self.request(path, method="GET")[1]["Content-Security-Policy"]
            self.assertRegex(policy, r"script-src 'self'( 'sha256-[A-Za-z0-9+/=]+')*;")
        for path in ("/../config/simulation.json", "/%2e%2e/config/simulation.json", "/missing.js"):
            self.assertEqual(self.request(path, method="GET")[0], 404, path)

    def test_garage_lists_new_and_old_drivers_with_their_laps(self) -> None:
        laps = {"monaco": {"status": "finished", "lap_time_s": 80.5}}
        self.driver("new", steps=128, used=64, best_laps={"error": None, "tracks": laps})
        (self.root / "old").mkdir()
        status, runs = self.get("/api/runs")
        self.assertEqual(status, 200)
        rows = {run["name"]: run for run in runs}
        self.assertEqual(set(rows), {"new", "old"})
        self.assertEqual((rows["new"]["steps"], rows["new"]["budget_steps"], rows["new"]["laps"]), (64, 128, laps))
        self.assertEqual((rows["old"]["design"], rows["old"]["laps"]), (None, {}))

    def test_progress_joins_saved_and_running_updates(self) -> None:
        directory = self.driver()
        saved = [
            {"budget_used": steps, "lap_completion_rate": None, "crash_rate": .5, "off_track_rate": .1, "mean_speed_mps": 20.0}
            for steps in (16, 32)
        ]
        (directory / "training_metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in saved))
        live = [{"budget_used": steps, "lap": 1.0, "crash": 0.0, "off_track": 0.0, "speed": 30.0} for steps in (32, 48)]
        with patch.object(ui.PROCESS, "history", return_value=live):
            status, rows = self.get("/api/progress?name=speedy")
        self.assertEqual(status, 200)
        self.assertEqual([(row["steps"], row["lap"], row["speed"]) for row in rows], [(16, None, 20.0), (32, 1.0, 30.0), (48, 1.0, 30.0)])

    def test_saved_laps_are_served_only_from_inside_their_run(self) -> None:
        directory = self.driver()
        (directory / "best_laps").mkdir()
        (directory / "best_laps" / "monaco.json").write_text('{"frames": []}')
        self.assertEqual(self.get("/api/lap?name=speedy&track=monaco"), (200, {"frames": []}))
        if not WINDOWS:
            (directory / "best_laps" / "spa.json").symlink_to(ROOT / "config" / "simulation.json")
        for query in ("name=speedy&track=spa", "name=speedy&track=../design", "name=../speedy&track=monaco", ""):
            self.assertEqual(self.request(f"/api/lap?{query}", method="GET")[0], 404, query)

    def test_start_keeps_the_design_and_never_reuses_a_name(self) -> None:
        form = {"name": "fresh", "steps": 64, "seed": 3}
        with patch.object(ui.PROCESS, "_start_locked") as launch:
            self.assertEqual(self.post("/api/start", form)[0], 200)
            self.assertEqual(json.loads((self.root / "fresh" / "design.json").read_text())["seed"], 3)
            for name in ("fresh", "bad name", "x" * 41, "../../outside"):
                self.assertEqual(self.post("/api/start", {**form, "name": name})[0], 400, name)
            with patch.object(ui, "check_participant_model", side_effect=ValueError("cannot be raced")):
                form = {"name": "unraceable", "own_network": True}
                self.assertEqual(self.post("/api/start", form)[0], 400)
        self.assertEqual(launch.call_count, 1)

    def test_saved_laps_are_offered_and_checked_before_they_teach(self) -> None:
        laps = self.root / "laps"
        laps.mkdir()
        name = "monaco_90000_20261231T101500.json"
        (laps / name).write_text("{}")
        form = {"name": "taught", "steps": 64}
        with patch.object(ui, "LAPS", laps), patch.object(ui.PROCESS, "_start_locked") as launch:
            self.assertEqual([lap["name"] for lap in self.get("/api/laps")[1]], [name])
            for chosen, reason in (([name], "cannot teach"), (["gone.json"], "is gone"), (["../design.json"], "saved laps"), ("x", "saved laps")):
                status, answer = self.post("/api/start", {**form, "teacher_laps": chosen})
                self.assertEqual(status, 400)
                self.assertIn(reason, answer["error"])
            with patch.object(ui, "load_lap", return_value=SimpleNamespace(track_id="monaco")):
                self.assertEqual(self.post("/api/start", {**form, "teacher_laps": [name], "teacher_rounds": 0})[0], 400)
                self.assertEqual(self.post("/api/start", {**form, "teacher_laps": [name]})[0], 200)
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("--teacher-laps") + 1:], [str(laps / name)])

    def test_further_training_finishes_the_plan_or_adds_to_it(self) -> None:
        directory = self.driver(steps=100, used=60)
        self.assertEqual(ui.further_training(directory, 0)["steps"], 100)
        self.assertEqual(ui.further_training(directory, 500)["steps"], 560)
        for steps in (-1, 1.5, True, "5"):
            with self.assertRaises(ValueError):
                ui.further_training(directory, steps)
        (directory / "design.json").unlink()
        with self.assertRaisesRegex(ValueError, "older Workshop"):
            ui.further_training(directory, 0)

    def test_one_action_at_a_time(self) -> None:
        self.driver()
        with ui.ACTION_LOCK:
            self.assertIn("busy", self.post("/api/evaluate-both", {"name": "speedy"})[1]["error"])
            self.assertTrue(self.get("/api/status")[1]["action_busy"])
        ui.PROCESS.start_command([sys.executable, "-c", "import time; time.sleep(10)"], kind="training")
        self.assertIn("stop the training first", self.post("/api/evaluate-both", {"name": "speedy"})[1]["error"])

    def test_only_drivers_of_this_folder_can_be_named(self) -> None:
        if not WINDOWS:
            (self.root / "link").symlink_to(ROOT, target_is_directory=True)
        for path in ("/api/extend", "/api/evaluate-both"):
            for name in ("link", "missing", "../outside", str(ROOT), None):
                self.assertEqual(self.post(path, {"name": name})[0], 400, (path, name))


if __name__ == "__main__":
    unittest.main()
