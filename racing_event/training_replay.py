"""Record a training driver's best lap of each track, in the background."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from .participant_model import build_policy_from_model
from .portable import STOP_SIGNALS, replace
from .track import TrackGeometry
from .trajectory import ReplayWriter, replay_header, replay_result
from .vector_env import VectorizedRacingEnv


def lap_rank(result: Any) -> list[float]:
    """Rank laps: the fastest finished one first, then the one that got furthest."""

    if result.status == "finished":
        return [1.0, float(-result.lap_time_s)]
    return [0.0, float(result.final_distance_m)]


class BestLaps:
    """Drive policy snapshots in a low-priority process and keep the best replay of each track.

    It is a process, not a thread: a thread shares the interpreter with the
    trainer and slows every learning step while it drives.
    """

    def __init__(self, output_dir: Path, tracks: Sequence[TrackGeometry], config: Any, model: Path | None = None):
        self.directory = Path(output_dir) / "best_laps"
        self.directory.mkdir(parents=True, exist_ok=True)
        for stale in self.directory.glob(".candidate-*"):
            if stale.is_file() and not stale.is_symlink():
                stale.unlink(missing_ok=True)
        self.summary_path = Path(output_dir) / "best_laps.json"
        self.tracks, self.config = tuple(tracks), config
        self.model = model  # The participant's own network file, if they wrote one.
        self._turn = 0
        # Forking shares the trainer's memory; Windows can only start a new process.
        methods = multiprocessing.get_all_start_methods()
        self._context = multiprocessing.get_context("fork" if "fork" in methods else None)
        self._process: Any = None

    def __getstate__(self) -> dict[str, Any]:
        """What a new process needs: everything but the handles of this one."""

        return {**self.__dict__, "_context": None, "_process": None}

    def submit(
        self, policy: Any, normalizer: RunningObservationNormalizer | None, update: int, *, wait: bool = False
    ) -> None:
        """Let this policy drive the next track, or every track when it is the last one (``wait``).

        Without ``wait`` it is skipped while an earlier policy is still driving.
        """

        if self._process is not None and self._process.is_alive() and not wait:
            return
        self.close()
        tracks = self.tracks if wait else (self.tracks[self._turn % len(self.tracks)],)
        self._turn += 1
        # A class from a participant's file can't be sent to a new process, so send
        # only its weights and let that process build the network from the file.
        snapshot = deepcopy(policy).to("cpu")
        if self.model is not None:
            snapshot = snapshot.state_dict()
        try:
            self._process = self._context.Process(
                target=self._run, args=(snapshot, policy.observation_size, normalizer, int(update), tracks), daemon=True,
            )
            self._process.start()
        except Exception as exc:  # Replay capture is diagnostic; training continues.
            self._process = None
            self._update_summary(error=str(exc))

    def close(self) -> None:
        if self._process is not None:
            self._process.join()
            self._process = None

    def _run(
        self, policy: Any, observation_size: int, normalizer: Any, update: int, tracks: Sequence[TrackGeometry]
    ) -> None:
        # The trainer decides when to stop, so its signal handlers must not run here.
        for name in STOP_SIGNALS:
            signal.signal(name, signal.SIG_IGN if name == signal.SIGINT else signal.SIG_DFL)
        # PyTorch's thread pool does not survive a fork; using it here would wait forever.
        torch.set_num_threads(1)
        if hasattr(os, "nice"):
            os.nice(10)
        try:
            if self.model is not None:
                weights, (policy, _) = policy, build_policy_from_model(self.model, observation_size)
                policy.load_state_dict(weights)
            policy.eval()
            for track in tracks:
                self._drive(policy, normalizer, update, track)
        except Exception as exc:
            self._update_summary(error=str(exc))

    def _summary(self) -> dict[str, Any]:
        try:
            return dict(json.loads(self.summary_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return {}

    def _drive(self, policy: Any, normalizer: Any, update: int, track: TrackGeometry) -> None:
        env = VectorizedRacingEnv(track, self.config, reward=None, n_envs=1)
        path = self.directory / f"{track.track_id}.json"
        candidate = self.directory / f".candidate-{uuid4().hex}.json"
        try:
            with ReplayWriter(candidate, replay_header(track, self.config, mode="evaluation", participant_id="SYNAPSE-training-best")) as writer:
                result = evaluate_policy(
                    env, policy.as_policy(deterministic=True), normalizer=normalizer,
                    max_steps=self.config.episode.max_steps, frame_sink=writer.append,
                )
                writer.finish(replay_result(result, self.config.tick_hz))
            rank = lap_rank(result)
            best = self._summary().get("tracks", {}).get(track.track_id)
            if best is None or not path.is_file() or rank > best["rank"]:
                replace(candidate, path)
                self._update_summary(error=None, tracks={track.track_id: {
                    "update": update, "status": result.status, "distance_m": result.final_distance_m,
                    "lap_time_s": result.lap_time_s, "off_track_steps": result.off_track_steps, "rank": rank,
                }})
        finally:
            candidate.unlink(missing_ok=True)

    def _update_summary(self, *, error: str | None, tracks: Mapping[str, Any] = {}) -> None:
        summary = {"error": error, "tracks": {**self._summary().get("tracks", {}), **tracks}}
        temporary = self.summary_path.with_name(f".{self.summary_path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            replace(temporary, self.summary_path)
        except OSError:
            temporary.unlink(missing_ok=True)


__all__ = ["BestLaps", "lap_rank"]
