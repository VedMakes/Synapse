"""The drivers trained on this computer: finding them, and exporting them for the game."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"
EXPORTS = ROOT / "artifacts" / "onnx-packages"
SUBMISSION_FILES = ("manifest.json", "model.onnx", "training_contract.json")
_EXPORTING = Lock()


def driver_directories(runs: Path) -> list[Path]:
    """Return the drivers' directories, the newest first."""

    if not runs.is_dir():
        return []
    directories = [entry for entry in runs.iterdir() if entry.is_dir() and not entry.is_symlink()]
    return sorted(directories, key=lambda entry: entry.stat().st_mtime, reverse=True)


def run_file(directory: Path, name: str) -> Path | None:
    """Return a saved file of a run. The trainer links them to its latest save, which must be in the run too."""

    file = (directory / name).resolve()
    return file if file.is_relative_to(directory.resolve()) and file.is_file() else None


def run_json(directory: Path, name: str) -> dict[str, object]:
    file = run_file(directory, name)
    try:
        value = None if file is None else json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        value = None
    return value if isinstance(value, dict) else {}


def racing_drivers(runs: Path) -> dict[str, Path]:
    """Return the directories of the drivers that can be exported, by name. Those of older Workshops have no design."""

    return {
        directory.name: directory for directory in driver_directories(runs)
        if run_json(directory, "design.json") and run_file(directory, "policy.pt") is not None
    }


def export_driver(directory: Path, exports: Path) -> Path:
    """Return the directory with the driver's files for the game. Unchanged drivers are exported only once."""

    policy = run_file(directory, "policy.pt")
    if policy is None:
        raise ValueError("this driver has not learned anything yet; train it first")
    package = exports / f"{directory.name}-{hashlib.sha256(policy.read_bytes()).hexdigest()[:12]}"
    with _EXPORTING:
        if not package.is_dir():
            # In a process of its own, so that PyTorch's memory is free again afterwards.
            done = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "package_live_submission.py"),
                 "--source", str(directory), "--output", str(package), "--participant-id", directory.name],
                capture_output=True, text=True, check=False,
            )
            if done.returncode != 0:
                raise ValueError((done.stderr.strip().splitlines() or ["the driver could not be exported"])[-1])
    return package / "submission"
