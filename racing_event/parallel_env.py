"""A vectorized racing environment whose cars are simulated by several processes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
import multiprocessing
from multiprocessing.connection import Connection
import signal
import sys
from typing import Any

import numpy as np

from .config import SimulationConfig
from .portable import STOP_SIGNALS
from .reward import RewardConfig
from .track import TrackGeometry
from .vector_env import VectorizedRacingEnv


def _merge(parts: Sequence[Any]) -> Any:
    """Join one value from every process back into lane order."""
    first = parts[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(parts)
    if isinstance(first, dict):
        return {name: _merge([part[name] for part in parts]) for name in first}
    if isinstance(first, (list, tuple)):
        return type(first)(value for part in parts for value in part)
    return first


def _serve(env: VectorizedRacingEnv, pipe: Connection, trainer_end: Connection) -> None:
    """Apply each received function to this process's cars until told to stop or the trainer goes away."""
    # The trainer decides when to stop; a signal sent to the whole group must
    # not end the simulation in the middle of its last update.
    for name in STOP_SIGNALS:
        signal.signal(name, signal.SIG_IGN)
    trainer_end.close()
    # If the trainer loaded PyTorch, its thread pool did not survive the fork; using it would wait forever.
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)
    while True:
        try:
            request = pipe.recv()
        except EOFError:
            return
        if request is None:
            return
        function, arguments = request
        try:
            result = function(env, *arguments)
        except Exception as exc:
            result = exc
        pipe.send(result)


def _reset(env: VectorizedRacingEnv, seed: Any, indices: Any) -> np.ndarray:
    return env.reset(seed=seed, indices=indices)[0]


def _step(env: VectorizedRacingEnv, actions: np.ndarray, active_mask: np.ndarray) -> tuple:
    return env.step(actions, active_mask=active_mask)


class ParallelRacingEnv:
    """The part of ``VectorizedRacingEnv`` a rollout collector uses, spread over ``workers`` processes."""

    def __init__(
        self,
        tracks: Sequence[TrackGeometry],
        config: SimulationConfig,
        reward: RewardConfig | None,
        *,
        n_envs: int,
        workers: int,
    ):
        if not 1 <= workers <= n_envs:
            raise ValueError("workers must be between 1 and n_envs")
        sizes = [len(lanes) for lanes in np.array_split(np.arange(n_envs), workers)]
        envs = [VectorizedRacingEnv(tracks, config, reward, n_envs=size) for size in sizes]
        ends = np.cumsum(sizes).tolist()
        self._lanes = [slice(end - size, end) for size, end in zip(sizes, ends)]
        self.tracks = envs[0].tracks
        self.config = config
        self.reward_config = envs[0].reward_config
        self.n_envs = n_envs
        self.observation_schema = envs[0].observation_schema
        self.observation_size = envs[0].observation_size
        self.action_size = envs[0].action_size
        self.training_contract = envs[0].training_contract
        self._observation = np.zeros((n_envs, self.observation_size), dtype=np.float32)
        self._done = np.zeros(n_envs, dtype=bool)

        # Forked processes share the loaded tracks and libraries with the trainer.
        methods = multiprocessing.get_all_start_methods()
        context = multiprocessing.get_context("fork" if "fork" in methods else None)
        self._pipes: list[Connection] = []
        self._processes = []
        for env in envs:
            ours, theirs = context.Pipe()
            self._pipes.append(ours)
            process = context.Process(target=_serve, args=(env, theirs, ours), daemon=True)
            process.start()
            theirs.close()
            self._processes.append(process)

    @property
    def done(self) -> np.ndarray:
        return self._done.copy()

    def each(self, function: Callable[..., Any], arguments: dict[int, tuple] | None = None) -> list[Any]:
        """Run ``function(env, *arguments[worker])`` in the given workers (all by default) at once."""
        if arguments is None:
            arguments = {worker: () for worker in range(len(self._pipes))}
        for worker, values in arguments.items():
            self._pipes[worker].send((function, values))
        try:
            results = [self._pipes[worker].recv() for worker in arguments]
        except EOFError as exc:
            raise RuntimeError("a simulation process ended unexpectedly") from exc
        for result in results:
            if isinstance(result, Exception):
                raise result
        return results

    def reset(self, seed: int | None = None, *, indices: Iterable[int] | None = None) -> tuple[np.ndarray, dict]:
        """Reset all cars or only those in ``indices``; the returned info is always empty."""
        selected = np.zeros(self.n_envs, dtype=bool)
        selected[slice(None) if indices is None else list(indices)] = True
        arguments = {
            worker: (None if seed is None else (seed, worker), np.flatnonzero(selected[lanes]).tolist())
            for worker, lanes in enumerate(self._lanes) if selected[lanes].any()
        }
        for worker, observation in zip(arguments, self.each(_reset, arguments)):
            self._observation[self._lanes[worker]] = observation
        self._done[selected] = False
        return self._observation.copy(), {}

    def step(self, actions: np.ndarray, *, active_mask: np.ndarray) -> tuple:
        results = self.each(_step, {
            worker: (actions[lanes], active_mask[lanes]) for worker, lanes in enumerate(self._lanes)
        })
        observation, reward, terminated, truncated, info = (_merge(values) for values in zip(*results))
        self._observation = observation
        self._done |= terminated | truncated
        return observation.copy(), reward, terminated, truncated, info

    def step_raw(self, actions: np.ndarray, *, active_mask: np.ndarray) -> tuple:
        observation, _, terminated, truncated, info = self.step(actions, active_mask=active_mask)
        return observation, terminated, truncated, info

    def close(self) -> None:
        for pipe in self._pipes:
            with suppress(OSError):  # that process already ended
                pipe.send(None)
            pipe.close()
        for process in self._processes:
            process.join()
