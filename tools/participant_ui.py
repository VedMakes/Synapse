"""The Workshop: design, train and race your own drivers, in the browser.

A thin controller around the participant launcher. It does not implement a
second trainer, model, environment or reward calculation. It runs local code,
so it only answers this computer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from urllib.parse import parse_qs, unquote, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_event.config import SimulationConfig
from racing_event.driven_laps import LapError, load_lap, saved_laps
from racing_event.observation import TrainingContract
from racing_event.portable import OWN_GROUP, WINDOWS, ask_to_stop, kill, replace
from racing_event.reward import RewardConfig
from racing_event.track import TrackGeometry
from racing_event.webpages import content_security_policy, content_type, read_page_file
from tools.drivers import RUNS, driver_directories, run_file, run_json
from tools.play import WORKSHOP_PORT
from tools.train_participant import REFERENCE_TRAINER, validate_public_training_tracks


ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "renderer"
CONFIG = ROOT / "config" / "simulation.json"
REWARD = ROOT / "examples" / "baseline_reward.json"
TRACKS = ROOT / "tracks" / "train"
OWN_NETWORK = ROOT / "participant_code" / "model.py"  # The one file for people who write their own network.
LAPS = ROOT / "artifacts" / "driven-laps"  # Where the game saves the player's laps.
DRIVER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
# A stopped trainer finishes its current update and saves before it exits.
STOP_TIMEOUT_S = 30.0
UPDATE_PATTERN = re.compile(
    r"update\s+(?P<update>\d+):\s+steps\s+(?P<used>\d+)/(?P<budget>\d+)\s+"
    r"return=(?P<return>\S+)\s+lap=(?P<lap>\S+)\s+speed=(?P<speed>\S+)\s+m/s\s+"
    r"crash=(?P<crash>\S+)\s+off_track=(?P<off_track>\S+)"
    r"(?:\s+zones=(?P<zones>\S+))?"
)
TEACHER_PATTERN = re.compile(r"teacher round (?P<round>\d+)/(?P<rounds>\d+)")
SYNAPSE_METRIC_PREFIX = "SYNAPSE_METRIC "
MAX_REPORT_BYTES = 1024 * 1024


def _driver_directory(name: object, *, exists: bool = True) -> Path:
    """Return where a driver lives. Its name can't lead anywhere else."""
    if not isinstance(name, str) or DRIVER_NAME.fullmatch(name) is None:
        raise ValueError("a driver's name has 1 to 40 letters, digits, - or _")
    directory = RUNS / name
    if directory.is_symlink() or (exists and not directory.is_dir()):
        raise ValueError("there is no such driver")
    return directory


def _require_cuda() -> dict[str, object]:
    """Require PyTorch, in a process of its own, to see a working CUDA device."""
    probe = (
        "import json, torch; print(json.dumps({"
        "'torch': str(torch.__version__), 'cuda_build': torch.version.cuda, "
        "'available': bool(torch.cuda.is_available()), 'count': int(torch.cuda.device_count()), "
        "'devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe], cwd=ROOT, encoding="utf-8",
            capture_output=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"GPU selected, but CUDA readiness check failed: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError("GPU selected, but the training Python could not probe PyTorch CUDA: " + (detail[-1] if detail else "probe failed"))
    try:
        info = json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("GPU selected, but the training Python returned an invalid CUDA readiness result") from exc
    if info.get("cuda_build") is None:
        try:
            driver = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], encoding="utf-8", capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            driver = None
        driver_note = "nvidia-smi is not installed or not on PATH" if driver is None or driver.returncode != 0 else f"visible NVIDIA device(s): {driver.stdout.strip()}"
        raise ValueError(
            f"GPU selected, but PyTorch {info.get('torch')} is a CPU-only build (CUDA build: none); "
            f"{driver_note}. A CUDA-enabled PyTorch build and a working NVIDIA driver/device are missing."
        )
    if not info.get("available"):
        try:
            driver = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], encoding="utf-8", capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            driver = None
        driver_note = "nvidia-smi is not installed or not on PATH" if driver is None or driver.returncode != 0 else f"nvidia-smi sees: {driver.stdout.strip()}"
        raise ValueError(
            f"GPU selected, but PyTorch {info.get('torch')} CUDA build {info.get('cuda_build')} "
            f"cannot access a CUDA device (device count: {info.get('count', 0)}); {driver_note}. "
            "The CUDA driver/device is unavailable to this process."
        )
    return info


def parse_update_line(line: str) -> dict[str, object] | None:
    match = UPDATE_PATTERN.search(line)
    if match is None:
        return None
    values: dict[str, object] = {
        "update": int(match.group("update")),
        "budget_used": int(match.group("used")),
        "budget_steps": int(match.group("budget")),
    }
    try:
        for name in ("return", "lap", "speed", "crash", "off_track"):
            raw = match.group(name)
            values[name] = None if raw == "n/a" else _finite_float(raw, name)
        if match.group("zones") is not None:
            raw = match.group("zones")
            values["zones"] = None if raw == "n/a" else _finite_float(raw, "zones")
    except ValueError:
        return None  # Malformed trainer telemetry is still logged, not authoritative.
    return values


def parse_metric_line(line: str) -> dict[str, object] | None:
    """Parse the participant metrics protocol without trusting arbitrary output."""
    if not line.startswith(SYNAPSE_METRIC_PREFIX):
        return None
    try:
        value = json.loads(
            line[len(SYNAPSE_METRIC_PREFIX):],
            parse_constant=lambda raw: (_ for _ in ()).throw(ValueError(raw)),
        )
    except (UnicodeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        return None
    return value


def _process_resource_snapshot(pid: int) -> dict[str, object]:
    """Return the memory use of a process and its children, which only Linux tells without a new dependency."""
    if not sys.platform.startswith("linux"):
        return {}
    proc = Path("/proc")
    if not proc.is_dir():
        return {"scope": "process_tree", "rss_mb": None, "peak_rss_mb": None, "pids": 0}
    pids = {str(pid)}
    changed = True
    while changed:
        changed = False
        for entry in proc.glob("[0-9]*"):
            status = entry / "status"
            try:
                data = status.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parent = next((line.split(":", 1)[1].strip() for line in data.splitlines() if line.startswith("PPid:")), None)
            if parent in pids and entry.name not in pids:
                pids.add(entry.name)
                changed = True
    rss_kb = 0
    peak_kb = 0
    threads = 0
    for value in pids:
        try:
            data = (proc / value / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        fields = {}
        for line in data.splitlines():
            if ":" in line:
                key, raw = line.split(":", 1)
                fields[key] = raw.strip()
        try:
            rss_kb += int(fields.get("VmRSS", "0 kB").split()[0])
            peak_kb += int(fields.get("VmHWM", "0 kB").split()[0])
            threads += int(fields.get("Threads", "0"))
        except (ValueError, IndexError):
            continue
    return {
        "scope": "process_tree",
        "rss_mb": round(rss_kb / 1024.0, 2),
        "peak_rss_mb": round(peak_kb / 1024.0, 2),
        "pids": len(pids),
        "threads": threads,
    }


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_bytes(payload: object) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _model_identity(model: Path, observation_size: int) -> dict[str, object]:
    code = (
        "import json, sys; "
        "from pathlib import Path; "
        "from racing_event.participant_model import build_policy_from_model; "
        "_, info = build_policy_from_model(Path(sys.argv[1]), int(sys.argv[2])); "
        "print(json.dumps({k: info[k] for k in ('model_sha256', 'actor_parameters', 'parameters')}))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, str(model), str(observation_size)],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"could not inspect model architecture: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError(f"model architecture check failed: {detail[-1] if detail else 'unknown error'}")
    try:
        value = json.loads(result.stdout)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("model architecture check returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("model architecture check returned an invalid identity")
    return value


def _reject_incompatible_existing_run(output_dir: Path, identity: dict[str, object]) -> None:
    identity_path = output_dir / "run_identity.json"
    markers = (
        "training_state.json",
        "policy.pt",
        "policy.json",
        "training_contract.json",
        "training_metrics.jsonl",
    )
    if identity_path.exists():
        try:
            existing = json.loads(identity_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("existing run_identity.json is invalid; make a new driver") from exc
        if not isinstance(existing, dict):
            raise ValueError("existing run_identity.json must be an object; make a new driver")
        for name in ("config_hash", "reward_config_hash", "reward_sha256", "ray_angles_deg", "ray_count", "observation_size", "model"):
            if existing.get(name) != identity.get(name):
                raise ValueError(f"this driver was started with a different {name}; make a new one")
        return
    if any((output_dir / marker).exists() for marker in markers):
        raise ValueError("existing training artifacts have no run identity; make a new driver")


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number")
    return parsed


def _parse_ray_angles(value: object, *, default: tuple[float, ...]) -> list[float]:
    raw_values: object = value
    if raw_values is None or raw_values == "":
        raw_values = list(default)
    if isinstance(raw_values, str):
        raw_values = [part.strip() for part in raw_values.split(",") if part.strip()]
    if not isinstance(raw_values, (list, tuple)):
        raise ValueError("ray_angles_deg must be a comma-separated list or array")
    angles = [_finite_float(item, "ray angle") for item in raw_values]
    if not 1 <= len(angles) <= 16:
        raise ValueError("ray_angles_deg must contain 1..16 angles")
    if any(angle < -90.0 or angle > 90.0 for angle in angles):
        raise ValueError("ray_angles_deg must stay within [-90, 90] degrees")
    if len(set(angles)) != len(angles):
        raise ValueError("ray_angles_deg must not contain duplicates")
    if 0.0 not in angles:
        raise ValueError("ray_angles_deg must include one forward center ray at 0 degrees")
    return angles


def _parse_reward_weights(form: dict[str, object]) -> RewardConfig:
    submitted = form.get("reward_weights")
    if submitted is None:
        return RewardConfig.from_file(REWARD)
    if not isinstance(submitted, dict):
        raise ValueError("reward_weights must be an object")
    return RewardConfig(weights=submitted)


def _config_document(form: dict[str, object]) -> dict[str, object]:
    """Return the game's settings with the rays of the form."""
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    default = SimulationConfig.from_file(CONFIG).sensors.ray_angles_deg
    data["sensors"]["ray_angles_deg"] = _parse_ray_angles(form.get("ray_angles_deg"), default=default)
    return data


def _prepare_run_inputs(form: dict[str, object], directory: Path, model: Path | None) -> None:
    """Save the settings and reward a driver trains with, unless it already has different ones."""
    document, reward = _config_document(form), _parse_reward_weights(form)
    config = SimulationConfig.from_dict(document)
    reward_document = reward.to_dict()
    identity = {
        "identity_version": 1,
        "config_hash": TrainingContract.config_hash_for(config),
        "reward_config_hash": reward.content_hash,
        "reward_sha256": hashlib.sha256(_json_bytes(reward_document)).hexdigest(),
        "ray_angles_deg": list(config.sensors.ray_angles_deg),
        "ray_count": config.sensors.ray_count,
        "observation_size": 10 + config.sensors.ray_count + len(config.sensors.lookahead_distances_m),
    }
    if model is not None:
        identity["model"] = _model_identity(model, identity["observation_size"])
    _reject_incompatible_existing_run(directory, identity)
    _atomic_json(directory / "run_config.json", document)
    _atomic_json(directory / "reward_config.json", reward_document)
    _atomic_json(directory / "run_identity.json", identity)


def _uses_own_network(form: dict[str, object]) -> bool:
    # Older Workshops saved the path of the file in "model" instead of this tick.
    return bool(form.get("own_network") or form.get("model"))


def build_training_command(form: dict[str, object]) -> list[str]:
    def positive_int(name: str, default: int) -> int:
        value = form.get(name, default)
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a positive integer")
        if isinstance(value, int):
            parsed = value
        elif isinstance(value, str) and value.strip():
            try:
                parsed = int(value.strip(), 10)
            except ValueError as exc:
                raise ValueError(f"{name} must be a positive integer") from exc
        else:
            raise ValueError(f"{name} must be a positive integer")
        if parsed <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return parsed

    directory = _driver_directory(form.get("name"), exists=False)
    validate_public_training_tracks(TRACKS)
    steps = positive_int("steps", 2000000)
    processor = str(form.get("processor", "cpu")).strip().lower()
    if processor not in ("cpu", "gpu"):
        raise ValueError("processor must be CPU or GPU")
    n_envs = positive_int("n_envs", 256)
    rollout_length = positive_int("rollout_length", 128)
    seed = positive_int("seed", 17)
    teacher_rounds = 0 if str(form.get("teacher_rounds")).strip() == "0" else positive_int("teacher_rounds", 5)
    laps = [LAPS / name for name in _lap_names(form)]
    if laps and teacher_rounds == 0:
        raise ValueError("your laps teach during the rounds with the teacher, so set at least one round")
    # A driver keeps the network it started with, even after the file was edited.
    kept = directory / "model_source.py"
    model = kept if kept.is_file() else OWN_NETWORK if _uses_own_network(form) else None
    # The form first: looking for a GPU and building the network are slow and
    # must not hide a clear mistake in the form.
    _config_document(form)
    _parse_reward_weights(form)
    if processor == "gpu":
        _require_cuda()
    _prepare_run_inputs(form, directory, model)
    command = [
        sys.executable,
        str(ROOT / "tools" / "train_participant.py"),
        "--trainer", str(REFERENCE_TRAINER),
        "--reward", str(directory / "reward_config.json"),
        "--config", str(directory / "run_config.json"),
        "--track-dir", str(TRACKS),
        "--output-dir", str(directory),
        "--steps", str(steps),
        "--budget-steps", str(steps),
        "--device", "cuda" if processor == "gpu" else "cpu",
        "--n-envs", str(n_envs),
        "--rollout-length", str(rollout_length),
        "--seed", str(seed),
        "--teacher-rounds", str(teacher_rounds),
    ]
    if model is not None:
        command.extend(["--model", str(model)])
    if laps:
        command.extend(["--teacher-laps", *map(str, laps)])
    return command


def _lap_names(form: dict[str, object]) -> list[str]:
    """Return the chosen saved laps, whose names can only be those of files in their folder."""
    names = form.get("teacher_laps") or []
    if not isinstance(names, list) or not all(
        isinstance(name, str) and Path(name).name == name and name.endswith(".json") for name in names
    ):
        raise ValueError("teacher_laps must be a list of saved laps")
    return names


def check_teacher_laps(form: dict[str, object]) -> None:
    """Make sure the chosen laps can teach, before a new driver starts to learn."""
    names = _lap_names(form)
    if not names:
        return
    config = SimulationConfig.from_file(CONFIG)
    tracks = [TrackGeometry.from_file(item["path"]) for item in public_maps()]
    taught = set()
    for name in names:
        if not (LAPS / name).is_file():
            raise ValueError(f"the saved lap {name} is gone")
        try:
            lap = load_lap(LAPS / name, config, tracks)
        except LapError as exc:
            raise ValueError(f"the lap {name} cannot teach: {exc}") from exc
        if lap.track_id in taught:
            raise ValueError(f"choose one lap for {lap.track_id}, not several")
        taught.add(lap.track_id)


def check_participant_model(form: dict[str, object]) -> dict[str, object]:
    """Try the player's own network with the rays of the form."""
    document = _config_document(form)
    SimulationConfig.from_dict(document)
    with tempfile.TemporaryDirectory(prefix="synapse-model-check-") as directory:
        config = Path(directory) / "simulation.json"
        _atomic_json(config, document)
        try:
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "check_model.py"), str(OWN_NETWORK), "--config", str(config)],
                cwd=ROOT, capture_output=True, encoding="utf-8", timeout=90, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"model checker could not start: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError(detail[-1] if detail else "model checker failed")
    try:
        value = json.loads(result.stdout)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("model checker returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError("model checker returned an invalid result")
    return value


class TrainingProcess:
    def __init__(self) -> None:
        self._lock = Lock()
        self._process: subprocess.Popen[str] | None = None
        self._thread: Thread | None = None
        self._resource_thread: Thread | None = None
        self._resource_stop = Event()
        self._status: dict[str, object] = {
            "state": "idle",
            "lines": [],
            "metrics": {},
            "history": [],
            "resources": {},
            "error": None,
            "started_at": None,
        }

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            current = {key: value for key, value in self._status.items() if key != "history"}
            current["lines"] = list(self._status["lines"])
            current["metrics"] = dict(self._status["metrics"])
            current["resources"] = dict(self._status["resources"])
            # Keep inputs frozen until the output reader has finalized this run.
            current["running"] = self._process is not None
            return current

    def history(self, driver: str) -> list[dict[str, object]]:
        """Return the updates printed since the start of this training, if it is of this driver."""
        with self._lock:
            ours = self._status.get("driver") == driver
            return list(self._status["history"]) if ours else []

    def start(self, form: dict[str, object]) -> dict[str, object]:
        with self._lock:
            self._ensure_idle()
            command = build_training_command(form)
            name = str(form["name"])
            _atomic_json(RUNS / name / "design.json", form)  # To train this driver further, or to copy its design.
            self._start_locked(command, kind="training", driver=name)
        return self.snapshot()

    def _ensure_idle(self) -> None:
        if self._process is not None:
            raise RuntimeError("a process is already running or finishing")

    def start_command(self, command: list[str], *, kind: str) -> dict[str, object]:
        with self._lock:
            self._ensure_idle()
            self._start_locked(command, kind=kind)
        return self.snapshot()

    def _start_locked(self, command: list[str], *, kind: str, driver: str | None = None) -> None:
        self._status = {
            "state": "starting",
            "kind": kind,
            "driver": driver,
            "lines": [],
            "metrics": {},
            "history": [],
            "resources": {},
            "error": None,
            "started_at": time.time(),
            "command": command,
        }
        try:
            self._process = subprocess.Popen(
                command,
                cwd=ROOT,
                env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **OWN_GROUP,
            )
            self._resource_stop.clear()
            self._resource_thread = Thread(target=self._sample_resources, args=(self._process,), daemon=True)
            self._resource_thread.start()
            self._thread = Thread(target=self._read_output, args=(self._process,), daemon=True)
            self._thread.start()
        except OSError as exc:
            self._status.update(state="failed", error=str(exc))
            raise

    def stop(self) -> dict[str, object]:
        with self._lock:
            process = self._process
            if process is not None and process.poll() is None:
                ask_to_stop(process)
                self._status["state"] = "stopping"
                Thread(target=self._escalate_stop, args=(process,), daemon=True).start()
        return self.snapshot()

    @staticmethod
    def _escalate_stop(process: subprocess.Popen[str]) -> None:
        try:
            process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            kill(process)

    def _read_output(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        try:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\n")
                with self._lock:
                    if self._process is not process:
                        continue
                    lines = self._status["lines"]
                    assert isinstance(lines, list)
                    lines.append(line)
                    del lines[:-100]
                    parsed = parse_update_line(line)
                    if parsed is not None:
                        self._status["metrics"] = parsed
                        self._status["history"].append(parsed)
                    lesson = TEACHER_PATTERN.match(line)
                    if lesson is not None:
                        self._status["metrics"] = {"teacher_round": int(lesson["round"]), "teacher_rounds": int(lesson["rounds"])}
                    structured = parse_metric_line(line)
                    if structured is not None:
                        self._status["metrics"].update(structured)
                    if self._status["state"] != "stopping":
                        self._status["state"] = "running"
            return_code = process.wait()
            with self._lock:
                if self._process is not process:
                    return
                self._status["returncode"] = return_code
                if self._status["state"] == "stopping":
                    self._status["state"] = "stopped"
                elif return_code == 0:
                    self._status["state"] = "completed"
                else:
                    self._status["state"] = "failed"
                    self._status["error"] = f"{self._status['kind']} exited with status {return_code}"
        except Exception as exc:  # pragma: no cover - defensive process boundary
            with self._lock:
                if self._process is process:
                    self._status["state"] = "failed"
                    self._status["error"] = str(exc)
        finally:
            self._resource_stop.set()
            if process.stdout is not None:
                process.stdout.close()
            with self._lock:
                if self._process is process:
                    self._process = None

    def _sample_resources(self, process: subprocess.Popen[str]) -> None:
        while not self._resource_stop.wait(1.0):
            snapshot = _process_resource_snapshot(process.pid)
            with self._lock:
                if self._process is not process:
                    return
                self._status["resources"] = snapshot
        snapshot = _process_resource_snapshot(process.pid)
        with self._lock:
            if self._process is process:
                self._status["resources"] = snapshot


def _stop_and_wait(process: TrainingProcess, timeout: float = STOP_TIMEOUT_S + 1.0) -> None:
    """Stop a process and wait for it (and its escalation) to finish."""
    process.stop()
    deadline = time.monotonic() + timeout
    while process.snapshot()["running"] and time.monotonic() < deadline:
        time.sleep(0.05)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = not WINDOWS  # There it would let two servers share one port.

    def server_bind(self) -> None:
        """Skip the lookup of this computer's name in ``HTTPServer``: it is unused, and can take seconds on a Mac."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


PROCESS = TrainingProcess()
# Serializes export with starting a training; duplicate requests fail promptly.
ACTION_LOCK = Lock()


def public_maps() -> list[dict[str, object]]:
    maps = []
    for path in sorted(TRACKS.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            map_id = str(data["meta"]["id"])
            display_name = str(data["meta"].get("display_name", map_id))
            content_hash = str(data["meta"]["content_hash"])
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
            continue
        centerline = data.get("centerline")
        if not isinstance(centerline, list) or len(centerline) < 3:
            continue
        maps.append({
            "id": map_id, "display_name": display_name, "path": str(path),
            "content_hash": content_hash, "centerline": centerline,
        })
    return maps


def design_defaults() -> dict[str, object]:
    """Return the design a new driver starts from."""
    return {
        "reward_weights": RewardConfig.from_file(REWARD).to_dict()["weights"],
        "ray_angles_deg": list(SimulationConfig.from_file(CONFIG).sensors.ray_angles_deg),
    }


def participant_runs() -> list[dict[str, object]]:
    """Return the drivers, the newest first."""
    rows = []
    for directory in driver_directories(RUNS):
        state = run_json(directory, "training_state.json")
        design = run_json(directory, "design.json")
        rows.append({
            "name": directory.name,
            "design": design or None,
            "steps": state.get("budget_used", 0), "budget_steps": design.get("steps", state.get("budget_steps", 0)),
            "laps": run_json(directory, "best_laps.json").get("tracks", {}),
        })
    return rows


def training_progress(directory: Path) -> list[dict[str, object]]:
    """Return how a driver did in every training update: the saved ones, then those of the running training."""
    rows: dict[int, dict[str, object]] = {}
    file = run_file(directory, "training_metrics.jsonl")
    for line in [] if file is None else file.read_text(encoding="utf-8").splitlines():
        saved = json.loads(line)
        rows[saved["budget_used"]] = {
            "lap": saved["lap_completion_rate"], "crash": saved["crash_rate"],
            "off_track": saved["off_track_rate"], "speed": saved["mean_speed_mps"],
        }
    for update in PROCESS.history(directory.name):
        rows[update["budget_used"]] = {name: update[name] for name in ("lap", "crash", "off_track", "speed")}
    return [{"steps": steps, **rows[steps]} for steps in sorted(rows)]


def further_training(directory: Path, steps: object) -> dict[str, object]:
    """Return the form that trains a saved driver for at least ``steps`` more, and at least to its planned end."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    design = run_json(directory, "design.json")
    if not design:
        raise ValueError("this driver was made with an older Workshop, which did not keep its design; make a new one")
    used = run_json(directory, "training_state.json").get("budget_used", 0)
    total = max(int(design["steps"]), int(used) + steps)
    return {**design, "name": directory.name, "steps": total}


def evaluate_run_both(directory: Path) -> dict[str, object]:
    from tools.evaluate_both import evaluate_both
    return evaluate_both(directory, CONFIG, TRACKS, 2)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _local_request(self, *, mutation: bool = False) -> bool:
        # The Workshop can execute local code. Do not let a remote web page
        # start or stop a training, or use DNS rebinding to read local results.
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        invalid_origin = origin is not None and origin.lower() != f"http://{host}"
        cross_site = mutation and self.headers.get("Sec-Fetch-Site") == "cross-site"
        if host not in allowed or invalid_origin or cross_site:
            self.close_connection = True
            self._json(403, {"error": "Workshop requests must come from its local loopback origin"})
            return False
        return True

    def _send(self, status: int, kind: str, body: bytes, *, policy: str = "frame-ancestors 'none'") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", policy)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: object) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(payload, allow_nan=False).encode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        if not self._local_request():
            return
        url = urlparse(self.path)
        path = url.path
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        if path == "/api/status":
            self._json(200, {**PROCESS.snapshot(), "action_busy": ACTION_LOCK.locked()})
        elif path == "/api/maps":
            self._json(200, public_maps())
        elif path == "/api/runs":
            self._json(200, participant_runs())
        elif path == "/api/laps":
            self._json(200, saved_laps(LAPS))
        elif path == "/api/defaults":
            self._json(200, design_defaults())
        elif path == "/api/progress":
            try:
                self._json(200, training_progress(_driver_directory(query.get("name"))))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
        elif path == "/api/lap":
            try:
                track = query.get("track")
                if track not in [item["id"] for item in public_maps()]:
                    raise ValueError("unknown track")
                lap = run_file(_driver_directory(query.get("name")), f"best_laps/{track}.json")
                if lap is None:
                    raise ValueError("this driver has no saved lap of this track yet")
                body = lap.read_bytes()
            except (OSError, ValueError) as exc:
                self._json(404, {"error": str(exc)})
            else:
                self._send(200, "application/json", body)
        elif path == "/api/report":
            try:
                report = run_file(_driver_directory(query.get("name")), "training_report.md")
                if report is None:
                    raise ValueError("this driver has no training report yet")
                with report.open("rb") as stream:
                    body = stream.read(MAX_REPORT_BYTES + 1)
            except (OSError, ValueError) as exc:
                self._json(404, {"error": str(exc)})
            else:
                if len(body) > MAX_REPORT_BYTES:
                    self._json(413, {"error": f"training report exceeds the {MAX_REPORT_BYTES}-byte limit"})
                else:
                    self._send(200, "text/markdown; charset=utf-8", body)
        else:
            name = "workshop.html" if path == "/" else unquote(path.lstrip("/"))
            body = read_page_file(RENDERER, name)
            if body is None:
                self._json(404, {"error": "not found"})
            elif name.endswith(".html"):
                self._send(200, content_type(name), body, policy=content_security_policy(RENDERER / name))
            else:
                self._send(200, content_type(name), body)

    def _read_form(self) -> dict[str, object]:
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) > 1:
            raise ValueError("use one bounded Content-Length; transfer encoding is unsupported")
        raw = lengths[0] if lengths else "0"
        if not re.fullmatch(r"[0-9]{1,8}", raw.strip()):
            raise ValueError("Content-Length must be a non-negative bounded integer")
        length = int(raw)
        if length > 16 * 1024:
            raise ValueError("request is too large")
        self.connection.settimeout(10)
        payload = self.rfile.read(length)
        if len(payload) != length:
            raise ValueError("incomplete request body")
        form = json.loads(payload.decode("utf-8")) if length else {}
        if not isinstance(form, dict):
            raise ValueError("request must be a JSON object")
        return form

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        # Close even on rejected lengths, so unread bytes cannot become a request.
        self.close_connection = True
        if not self._local_request(mutation=True):
            return
        acquired = False
        try:
            form = self._read_form()
            path = urlparse(self.path).path
            if path == "/api/stop":
                self._json(200, PROCESS.stop())
                return
            if path not in ("/api/start", "/api/extend", "/api/check-model", "/api/evaluate-both"):
                self._json(404, {"error": "not found"})
                return
            acquired = ACTION_LOCK.acquire(blocking=False)
            if not acquired:
                raise RuntimeError("the Workshop is still busy with the last thing you asked for")
            if path == "/api/evaluate-both" and PROCESS.snapshot()["running"]:
                raise RuntimeError("stop the training first")
            if path == "/api/start":
                directory = _driver_directory(form.get("name"), exists=False)
                if any(run_file(directory, name) for name in ("design.json", "policy.pt")):
                    raise ValueError("you already have a driver with this name")
                check_teacher_laps(form)
                if _uses_own_network(form):
                    check_participant_model(form)  # Before minutes of training, not after it.
                result = PROCESS.start(form)
            elif path == "/api/extend":
                result = PROCESS.start(further_training(_driver_directory(form.get("name")), form.get("steps", 0)))
            elif path == "/api/check-model":
                result = check_participant_model(form)
            else:
                result = evaluate_run_both(_driver_directory(form.get("name")))
            self._json(200, result)
        except (ValueError, RuntimeError, OSError, OverflowError, UnicodeError, RecursionError, ImportError, subprocess.SubprocessError) as exc:
            self._json(400, {"error": str(exc)})
        finally:
            if acquired:
                ACTION_LOCK.release()

    def log_message(self, format: str, *args: object) -> None:
        print(f"[workshop] {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="bind address; keep loopback for local use")
    parser.add_argument("--port", type=int, default=WORKSHOP_PORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    if args.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("participant UI executes local code; --host must be 127.0.0.1 or localhost")
    server = LocalServer((args.host, args.port), Handler)
    print(f"SYNAPSE Workshop: http://{args.host}:{args.port}/")
    print("Press Ctrl-C to stop the local server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping the Workshop")
    finally:
        _stop_and_wait(PROCESS)
        server.server_close()


if __name__ == "__main__":
    main()
