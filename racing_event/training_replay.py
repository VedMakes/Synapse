"""Background deterministic replay capture for the current best training policy."""

from __future__ import annotations

from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import signal
from typing import Any
from uuid import uuid4

import torch

from .evaluation import evaluate_policy
from .observation import RunningObservationNormalizer
from .track import TrackGeometry
from .trajectory import ReplayWriter, replay_header, replay_result
from .vector_env import VectorizedRacingEnv


class BestTrainingReplay:
    """Drive policy snapshots in a low-priority process and keep one best replay per run.

    It is a process, not a thread: a thread shares the interpreter with the
    trainer and slows every learning step while it drives.
    """

    def __init__(self, output_dir: Path, track: TrackGeometry, config: Any):
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        for stale in self.directory.glob(".candidate-*"):
            if stale.is_file() and not stale.is_symlink():
                stale.unlink(missing_ok=True)
        self.path = self.directory / "best_replay.json"
        self.summary_path = self.directory / "best_replay_summary.json"
        self.track, self.config = track, config
        # Forking hands over networks built from a participant's own file, which can't be pickled.
        methods = multiprocessing.get_all_start_methods()
        self._context = multiprocessing.get_context("fork" if "fork" in methods else None)
        self._process: Any = None

    def submit(
        self, policy: Any, normalizer: RunningObservationNormalizer | None, update: int, *, wait: bool = False
    ) -> None:
        """Record this policy, unless an earlier one is still driving and ``wait`` is false."""

        if self._process is not None and self._process.is_alive() and not wait:
            return
        self.close()
        snapshot = deepcopy(policy).to("cpu")
        snapshot.eval()
        self._process = self._context.Process(target=self._run, args=(snapshot, normalizer, int(update)), daemon=True)
        try:
            self._process.start()
        except Exception as exc:  # Replay capture is diagnostic; training continues.
            self._process = None
            self._write_status({"state": "error", "error": str(exc)})

    def close(self) -> None:
        if self._process is not None:
            self._process.join()
            self._process = None

    def _run(self, policy: Any, normalizer: Any, update: int) -> None:
        # The trainer decides when to stop, so its signal handlers must not run here.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        # PyTorch's thread pool does not survive a fork; using it here would wait forever.
        torch.set_num_threads(1)
        if hasattr(os, "nice"):
            os.nice(10)
        try:
            self._evaluate(policy, normalizer, update)
        except Exception as exc:
            self._write_status({"state": "error", "error": str(exc)})

    def _best_rank(self) -> tuple[float, ...] | None:
        try:
            old = json.loads(self.summary_path.read_text(encoding="utf-8"))
            if old.get("track_id") == self.track.track_id and self.path.is_file():
                return tuple(float(value) for value in old["rank"])
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None

    def _evaluate(self, policy: Any, normalizer: Any, update: int) -> None:
        env = VectorizedRacingEnv(self.track, self.config, reward=None, n_envs=1)
        candidate = self.directory / f".candidate-{uuid4().hex}.json"
        try:
            with ReplayWriter(candidate, replay_header(self.track, self.config, mode="evaluation", participant_id="SYNAPSE-training-best")) as writer:
                result = evaluate_policy(
                    env, policy.as_policy(deterministic=True), normalizer=normalizer,
                    max_steps=self.config.episode.max_steps, frame_sink=writer.append,
                )
                writer.finish(replay_result(result, self.config.tick_hz))
            rank = (
                float(result.status == "finished"), float(result.final_distance_m),
                float(-result.off_track_steps), float(-(result.lap_time_s or 0.0)),
            )
            best = self._best_rank()
            if best is None or rank > best:
                os.replace(candidate, self.path)
                self._write_status({
                    "state": "ready", "update": update, "track_id": result.track_id,
                    "status": result.status, "final_distance_m": result.final_distance_m,
                    "lap_time_s": result.lap_time_s, "off_track_steps": result.off_track_steps,
                    "rank": list(rank), "replay": str(self.path),
                })
        finally:
            candidate.unlink(missing_ok=True)

    def _write_status(self, payload: dict[str, Any]) -> None:
        merged: dict[str, Any] = {}
        try:
            merged = json.loads(self.summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        merged.update(payload)
        temporary = self.summary_path.with_name(f".{self.summary_path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(merged, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.summary_path)
        except OSError:
            temporary.unlink(missing_ok=True)


__all__ = ["BestTrainingReplay"]
