"""Batched NumPy racing environment.

Physics and track geometry both run over the whole batch at once.  The geometry
and observation code is the same code the scalar environment uses for one car.
"""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .config import SimulationConfig
from .observation import ObservationSchema, TrainingContract, build_observation_schema, observe
from .physics import CarStateBatch, step_car
from .reward import RewardConfig, SIGNAL_NAMES
from .signals import compute_signals
from .track import EdgeStatus, Projection, TrackGeometry
from .telemetry import DEFAULT_SECTOR_COUNT, sector_bit, sector_coverage_count, sector_index


_DEFAULT_REWARD = object()


class VectorizedRacingEnv:
    """A fixed-size batch of independent racing environments.

    ``reset`` returns ``(n_envs, observation_size)`` observations.  ``step_raw``
    accepts an ``(n_envs, 2)`` action array and returns raw signals and
    termination flags; the legacy ``step`` additionally returns reference
    weighted rewards. Tracks can be supplied as a pool; each environment
    samples one track at reset and keeps it until the next reset.  A reset can
    target selected lanes, and a step can advance only lanes selected by a
    boolean mask.  Explicit spawn arguments remain scalar or full-batch
    ``(n_envs,)`` values even when only some lanes are selected; selected
    lanes use the values at their corresponding batch positions.
    """

    def __init__(
        self,
        tracks: TrackGeometry | Sequence[TrackGeometry],
        config: SimulationConfig,
        reward: RewardConfig | None | object = _DEFAULT_REWARD,
        *,
        n_envs: int,
    ):
        config.validate()
        if int(n_envs) <= 0:
            raise ValueError("n_envs must be positive")
        if isinstance(tracks, TrackGeometry):
            track_list = (tracks,)
        else:
            track_list = tuple(tracks)
        if not track_list or any(not isinstance(track, TrackGeometry) for track in track_list):
            raise ValueError("tracks must contain at least one TrackGeometry")
        self.tracks = track_list
        self.config = config
        # Omitting ``reward`` preserves the old vector ``step`` API for the
        # reference baseline. Passing ``reward=None`` exposes raw signals so
        # participant code can own reward calculation.
        self.reward_config = RewardConfig() if reward is _DEFAULT_REWARD else reward
        if self.reward_config is not None and not isinstance(self.reward_config, RewardConfig):
            raise TypeError("reward must be a RewardConfig or None")
        self.n_envs = int(n_envs)
        self.observation_schema: ObservationSchema = build_observation_schema(config)
        self.training_contract = TrainingContract.for_config(
            config,
            track_ids=tuple(track.track_id for track in self.tracks),
            track_hashes=tuple(track.content_hash for track in self.tracks),
        )
        self.rng = np.random.default_rng()
        self.track_indices = np.zeros(self.n_envs, dtype=np.int64)
        self.state = self._blank_state()
        self.previous_s = np.zeros(self.n_envs, dtype=np.float64)
        self.distance_since_spawn = np.zeros(self.n_envs, dtype=np.float64)
        self.steps = np.zeros(self.n_envs, dtype=np.int64)
        self.stuck_ticks = np.zeros(self.n_envs, dtype=np.int64)
        self.sector_index = np.zeros(self.n_envs, dtype=np.int64)
        self.sector_coverage_mask = np.zeros(self.n_envs, dtype=np.uint64)
        self._done = np.zeros(self.n_envs, dtype=bool)
        # Where each car was last found on its track, and the poses that answer belongs to.
        zeros, no = np.zeros(self.n_envs), np.zeros(self.n_envs, dtype=bool)
        self._located = Projection(zeros, zeros, zeros, zeros, np.zeros((self.n_envs, 2))), EdgeStatus(no, no, no, zeros)
        self._located_poses = np.full((4, self.n_envs), np.nan)
        self.last_info: dict[str, Any] = {}

    @classmethod
    def from_files(
        cls,
        track_paths: str | Path | Iterable[str | Path],
        config_path: str | Path,
        reward_path: str | Path | None = None,
        *,
        n_envs: int,
    ) -> "VectorizedRacingEnv":
        if isinstance(track_paths, (str, Path)):
            paths = (track_paths,)
        else:
            paths = tuple(track_paths)
        if not paths:
            raise ValueError("at least one track path is required")
        reward = RewardConfig.from_file(reward_path) if reward_path is not None else None
        return cls(tuple(TrackGeometry.from_file(path) for path in paths), SimulationConfig.from_file(config_path), reward, n_envs=n_envs)

    @property
    def observation_size(self) -> int:
        return self.observation_schema.size

    @property
    def action_size(self) -> int:
        return 2

    def _blank_state(self) -> CarStateBatch:
        zeros = lambda: np.zeros(self.n_envs, dtype=np.float64)
        return CarStateBatch(
            x=zeros(),
            y=zeros(),
            heading=zeros(),
            speed=zeros(),
            lateral_velocity=zeros(),
            yaw_rate=zeros(),
            steering_angle=zeros(),
            previous_steering_command=zeros(),
            previous_longitudinal_command=zeros(),
        )

    def _per_env_values(self, value: float | Iterable[float] | None, name: str) -> np.ndarray | None:
        if value is None:
            return None
        values = np.asarray(value, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(self.n_envs, float(values), dtype=np.float64)
        if values.shape != (self.n_envs,):
            raise ValueError(f"{name} must be a scalar or have shape ({self.n_envs},)")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values")
        return values

    def _validate_indices(self, indices: Iterable[int] | None) -> np.ndarray:
        if indices is None:
            return np.arange(self.n_envs, dtype=np.intp)
        try:
            values = list(indices)
        except TypeError as exc:
            raise ValueError("indices must be an iterable of unique integer lane indices") from exc
        if not values and isinstance(indices, np.ndarray) and indices.dtype.kind not in "iu":
            raise ValueError("indices must contain only integer values")
        validated: list[int] = []
        seen: set[int] = set()
        for value in values:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise ValueError("indices must contain only integer values, not bools or nonintegral values")
            index = int(value)
            if index < 0 or index >= self.n_envs:
                raise ValueError(f"index {index} is out of range for {self.n_envs} environments")
            if index in seen:
                raise ValueError(f"indices must be unique; {index} was repeated")
            seen.add(index)
            validated.append(index)
        return np.asarray(validated, dtype=np.intp)

    def _validate_active_mask(self, active_mask: np.ndarray | None) -> np.ndarray:
        if active_mask is None:
            return np.ones(self.n_envs, dtype=bool)
        values = np.asarray(active_mask)
        if values.shape != (self.n_envs,) or values.dtype != np.dtype(bool):
            raise ValueError(f"active_mask must be a boolean array with shape ({self.n_envs},)")
        return values.copy()

    def reset(
        self,
        seed: int | None = None,
        *,
        evaluation: bool = False,
        spawn_s: float | Iterable[float] | None = None,
        lateral_offset: float | Iterable[float] | None = None,
        initial_speed: float | Iterable[float] | None = None,
        heading_error: float | Iterable[float] | None = None,
        indices: Iterable[int] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset all lanes or only the unique lanes listed in ``indices``.

        ``spawn_s``, ``lateral_offset``, ``initial_speed``, and
        ``heading_error`` accept a scalar or a full ``(n_envs,)`` batch.  For
        a selective reset, the selected lanes use the corresponding entries;
        nonselected entries are ignored after full-batch validation.
        """

        if evaluation and any(
            value is not None
            for value in (spawn_s, lateral_offset, initial_speed, heading_error)
        ):
            raise ValueError(
                "evaluation reset owns spawn_s, lateral_offset, initial_speed, and heading_error"
            )

        selected = self._validate_indices(indices)
        if selected.size == 0:
            observation = self._observations()
            info = {
                "track_id": tuple(self.tracks[int(index)].track_id for index in self.track_indices),
                "spawn_s": self.previous_s.copy(),
                "signals": {name: np.zeros(self.n_envs, dtype=np.float64) for name in SIGNAL_NAMES},
                "evaluation": bool(evaluation),
                "sector_index": self.sector_index.copy(),
                "sector_count": DEFAULT_SECTOR_COUNT,
                "sector_coverage_mask": self.sector_coverage_mask.copy(),
                "sector_coverage_count": np.asarray(
                    [sector_coverage_count(int(mask)) for mask in self.sector_coverage_mask], dtype=np.int64
                ),
                "boundary_excess_m": np.zeros(self.n_envs, dtype=np.float64),
                "off_track_progress_m": np.zeros(self.n_envs, dtype=np.float64),
            }
            self.last_info = info
            return observation, info

        spawn_values_all = self._per_env_values(spawn_s, "spawn_s")
        lateral_values_all = self._per_env_values(lateral_offset, "lateral_offset")
        speed_values_all = self._per_env_values(initial_speed, "initial_speed")
        if speed_values_all is not None and np.any(speed_values_all < 0):
            raise ValueError("initial_speed must be non-negative")
        heading_values_all = self._per_env_values(heading_error, "heading_error")

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        track_indices = self.track_indices.copy()
        if len(self.tracks) == 1:
            track_indices[selected] = 0
        else:
            track_indices[selected] = self.rng.integers(0, len(self.tracks), size=selected.size, dtype=np.int64)
        tracks = [self.tracks[int(index)] for index in track_indices[selected]]
        lengths = np.asarray([track.length for track in tracks], dtype=np.float64)

        if spawn_values_all is None:
            if evaluation:
                spawn_values = np.asarray([track.start_line_s for track in tracks], dtype=np.float64)
            elif len(self.tracks) == 1:
                spawn_values = self.rng.uniform(0.0, float(lengths[0]), size=selected.size)
            else:
                spawn_values = self.rng.random(selected.size) * lengths
        else:
            spawn_values = spawn_values_all[selected]
        spawn_values = np.mod(spawn_values, lengths)

        if lateral_values_all is None:
            if evaluation:
                lateral_values = np.zeros(selected.size, dtype=np.float64)
            else:
                left = np.asarray([track.width_at_s(value)[0] for track, value in zip(tracks, spawn_values)], dtype=np.float64)
                right = np.asarray([track.width_at_s(value)[1] for track, value in zip(tracks, spawn_values)], dtype=np.float64)
                lateral_values = self.rng.uniform(-0.3 * right, 0.3 * left)
        else:
            lateral_values = lateral_values_all[selected]

        if speed_values_all is None:
            if evaluation:
                speed_values = np.zeros(selected.size, dtype=np.float64)
            else:
                standing_starts = self.rng.random(selected.size) < self.config.episode.standing_start_probability
                random_speeds = self.rng.uniform(
                    0.0,
                    0.5 * self.config.car.max_speed_mps,
                    size=selected.size,
                )
                speed_values = np.where(standing_starts, 0.0, random_speeds)
        else:
            speed_values = speed_values_all[selected]

        if heading_values_all is None:
            heading_values = np.zeros(selected.size, dtype=np.float64) if evaluation else self.rng.uniform(-0.08, 0.08, size=selected.size)
        else:
            heading_values = heading_values_all[selected]

        x = np.zeros(selected.size, dtype=np.float64)
        y = np.zeros(selected.size, dtype=np.float64)
        heading = np.zeros(selected.size, dtype=np.float64)
        for index, (track, value, lateral, error) in enumerate(zip(tracks, spawn_values, lateral_values, heading_values)):
            point, track_heading, _ = track.point_at_s(float(value))
            normal_left = np.array([-np.sin(track_heading), np.cos(track_heading)], dtype=np.float64)
            start = point + float(lateral) * normal_left
            x[index] = start[0]
            y[index] = start[1]
            heading[index] = track_heading + float(error)

        reset_fields = (
            x,
            y,
            heading,
            np.maximum(speed_values, 0.0),
            np.zeros(selected.size, dtype=np.float64),
            np.zeros(selected.size, dtype=np.float64),
            np.zeros(selected.size, dtype=np.float64),
            np.zeros(selected.size, dtype=np.float64),
            np.zeros(selected.size, dtype=np.float64),
        )
        for destination, values in zip(self.state.fields, reset_fields):
            destination[selected] = values
        self.track_indices[selected] = track_indices[selected]
        self.previous_s[selected] = spawn_values
        self.distance_since_spawn[selected] = 0.0
        self.steps[selected] = 0
        self.stuck_ticks[selected] = 0
        # Sectors are spawn-relative, so the spawn point is sector 0. Coverage
        # counts only sectors the car reaches on a forward transition; a
        # reset/teleport is not driven coverage.
        self.sector_index[selected] = 0
        self.sector_coverage_mask[selected] = np.uint64(0)
        self._done[selected] = False
        observation = self._observations()
        info = {
            "track_id": tuple(self.tracks[int(index)].track_id for index in self.track_indices),
            "spawn_s": self.previous_s.copy(),
            "signals": {name: np.zeros(self.n_envs, dtype=np.float64) for name in SIGNAL_NAMES},
            "evaluation": bool(evaluation),
            "sector_index": self.sector_index.copy(),
            "sector_count": DEFAULT_SECTOR_COUNT,
            "sector_coverage_mask": self.sector_coverage_mask.copy(),
            "sector_coverage_count": np.asarray(
                [sector_coverage_count(int(mask)) for mask in self.sector_coverage_mask], dtype=np.int64
            ),
            "boundary_excess_m": np.zeros(self.n_envs, dtype=np.float64),
            "off_track_progress_m": np.zeros(self.n_envs, dtype=np.float64),
        }
        self.last_info = info
        return observation, info

    def _validate_actions(
        self,
        actions: np.ndarray | Iterable[Iterable[float]],
        active_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        values = np.asarray(actions, dtype=np.float64)
        if values.shape == (2,):
            # A single action can address the batch when there is one lane or
            # when the active mask selects exactly one lane.
            active_count = self.n_envs if active_mask is None else int(np.count_nonzero(active_mask))
            if self.n_envs == 1 or active_count == 1:
                values = np.tile(values, (self.n_envs, 1))
        if values.shape != (self.n_envs, self.action_size):
            raise ValueError(f"actions must have shape ({self.n_envs}, {self.action_size})")
        if not np.all(np.isfinite(values)):
            raise ValueError("action must contain only finite values")
        return np.clip(values, -1.0, 1.0)

    def _by_track(self, lanes: np.ndarray) -> Iterator[tuple[TrackGeometry, np.ndarray]]:
        """Split lanes into one group per track, for that track's batched queries."""

        for index in np.unique(self.track_indices[lanes]):
            yield self.tracks[int(index)], lanes[self.track_indices[lanes] == index]

    def _locate(self) -> tuple[Projection, EdgeStatus]:
        """Find every car on its track, looking up only cars that moved since the last call."""

        poses = np.stack((self.track_indices, self.state.x, self.state.y, self.state.heading))
        moved = np.flatnonzero(np.any(poses != self._located_poses, axis=0))
        if moved.size:
            car = self.config.car
            projections, edges = (type(part)(*(values.copy() for values in part)) for part in self._located)
            for track, lanes in self._by_track(moved):
                position = np.stack((self.state.x[lanes], self.state.y[lanes]), axis=-1)
                found = track.project(position), track.edge_status(
                    position, self.state.heading[lanes], car.length_m, car.width_m
                )
                for values, new in zip((*projections, *edges), (*found[0], *found[1])):
                    values[lanes] = new
            self._located, self._located_poses = (projections, edges), poses
        return self._located

    def step(
        self,
        actions: np.ndarray | Iterable[Iterable[float]],
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        mask = self._validate_active_mask(active_mask)
        action_array = self._validate_actions(actions, mask)
        active_indices = np.flatnonzero(mask)
        ended = np.flatnonzero(self._done & mask).tolist()
        if ended:
            raise RuntimeError(f"episodes have ended for environments {ended}; call reset()")
        previous_distance = self.distance_since_spawn.copy()

        previous_projections, previous_edges = self._locate()
        previous_s = previous_projections.s[active_indices]
        previous_steering = self.state.previous_steering_command[active_indices].copy()
        previous_off_track = previous_edges.off_track[active_indices]

        terminated = np.zeros(self.n_envs, dtype=bool)
        truncated = np.zeros(self.n_envs, dtype=bool)
        lap_complete = np.zeros(self.n_envs, dtype=bool)
        if active_indices.size:
            active_state = CarStateBatch(*(np.asarray(field[active_indices], dtype=np.float64).copy() for field in self.state.fields))
            updated_state = step_car(
                active_state,
                action_array[active_indices],
                self.config.car,
                self.config.dt,
                previous_edges.on_grass[active_indices],
                previous_projections.slope[active_indices],
            )
            for destination, values in zip(self.state.fields, updated_state.fields):
                destination[active_indices] = values

        projections, edges = self._locate()
        current_s = projections.s
        off_track = edges.off_track
        crash = edges.barrier_contact
        lengths = np.asarray([self.tracks[int(index)].length for index in self.track_indices], dtype=np.float64)
        if active_indices.size:
            lengths_active = lengths[active_indices]
            delta_s = current_s[active_indices] - previous_s
            delta_s = np.where(delta_s < -lengths_active / 2.0, delta_s + lengths_active, delta_s)
            delta_s = np.where(delta_s > lengths_active / 2.0, delta_s - lengths_active, delta_s)
            self.distance_since_spawn[active_indices] += delta_s

            crash_active = crash[active_indices]
            lap_complete_active = self.distance_since_spawn[active_indices] >= lengths_active
            self.stuck_ticks[active_indices] = np.where(np.abs(delta_s) < 0.01, self.stuck_ticks[active_indices] + 1, 0)
            self.steps[active_indices] += 1
            backward_too_far = self.distance_since_spawn[active_indices] < -self.config.episode.backward_limit_m
            terminated_active = crash_active | lap_complete_active | backward_too_far
            stuck_active = self.stuck_ticks[active_indices] >= self.config.episode.stuck_steps
            truncated_active = (~terminated_active) & (
                (self.steps[active_indices] >= self.config.episode.max_steps)
                | stuck_active
            )
            terminated[active_indices] = terminated_active
            truncated[active_indices] = truncated_active
            lap_complete[active_indices] = lap_complete_active
            self._done[active_indices] = terminated_active | truncated_active

        lap_complete |= self.distance_since_spawn >= lengths
        off_track_progress = np.zeros(self.n_envs, dtype=np.float64)
        checkpoint_active = np.zeros(active_indices.size, dtype=bool)
        if active_indices.size:
            delta_s_active = self.distance_since_spawn[active_indices] - previous_distance[active_indices]
            off_track_progress[active_indices] = np.where(
                off_track[active_indices], np.maximum(delta_s_active, 0.0), 0.0
            )
            # A sector reached while reversing is not a checkpoint: clamp the
            # reported sector at the spawn sector and only credit forward
            # progress, matching the scalar environment.
            sector_indices_active = np.asarray(
                [
                    sector_index(max(float(distance), 0.0), float(length))
                    for distance, length in zip(self.distance_since_spawn[active_indices], lengths[active_indices])
                ],
                dtype=np.int64,
            )
            coverage_bits = np.asarray(
                [sector_bit(int(index)) for index in sector_indices_active], dtype=np.uint64
            )
            self.sector_index[active_indices] = sector_indices_active
            forward_progress = delta_s_active > 0.0
            uncovered = (self.sector_coverage_mask[active_indices] & coverage_bits) == 0
            checkpoint_active = forward_progress & uncovered
            self.sector_coverage_mask[active_indices[checkpoint_active]] |= coverage_bits[checkpoint_active]

        signals: dict[str, np.ndarray] = {name: np.zeros(self.n_envs, dtype=np.float64) for name in SIGNAL_NAMES}
        rewards = np.zeros(self.n_envs, dtype=np.float64)
        events: list[list[str]] = [[] for _ in range(self.n_envs)]
        if active_indices.size:
            speed = self.state.speed[active_indices]
            curvature_ahead = np.zeros(self.n_envs, dtype=np.float64)
            ahead = current_s + np.maximum(self.config.sensors.lookahead_distances_m[0], self.state.speed * 0.75)
            for track, lanes in self._by_track(active_indices):
                curvature_ahead[lanes] = track.curvature_at_s(ahead[lanes])
            active_signals = compute_signals(
                track_length=lengths_active,
                car=self.config.car,
                dt=self.config.dt,
                delta_s=delta_s,
                speed=speed,
                previous_steering_command=previous_steering,
                steering_command=action_array[active_indices, 0],
                curvature_ahead=curvature_ahead[active_indices],
                off_track=off_track[active_indices],
                crash=crash_active,
                stuck=stuck_active,
                lap_complete=lap_complete_active,
                checkpoint=checkpoint_active,
            )
            for name, values in active_signals.items():
                signals[name][active_indices] = values
            if self.reward_config is not None:
                rewards[active_indices] = self.reward_config.calculate(active_signals)
            for name, happened in (
                ("off_track_start", off_track[active_indices] & ~previous_off_track),
                ("off_track_end", ~off_track[active_indices] & previous_off_track),
                ("barrier_contact", crash_active),
                ("lap_complete", lap_complete_active),
                ("checkpoint", checkpoint_active),
            ):
                for index in active_indices[happened]:
                    events[index].append(name)

        observation = self._observations()
        info = {
            "track_id": tuple(self.tracks[int(index)].track_id for index in self.track_indices),
            "signals": signals,
            "events": events,
            "state": self.state_to_dict(),
            "s": current_s.copy(),
            "distance_since_spawn": self.distance_since_spawn.copy(),
            "off_track": off_track.copy(),
            "crash": crash.copy(),
            "lap_complete": lap_complete,
            "step": self.steps.copy(),
            "previous_distance_since_spawn": previous_distance,
            "active_mask": mask.copy(),
            "sector_index": self.sector_index.copy(),
            "sector_count": DEFAULT_SECTOR_COUNT,
            "sector_coverage_mask": self.sector_coverage_mask.copy(),
            "sector_coverage_count": np.asarray(
                [sector_coverage_count(int(mask_value)) for mask_value in self.sector_coverage_mask], dtype=np.int64
            ),
            "boundary_excess_m": edges.boundary_excess.copy(),
            "off_track_progress_m": off_track_progress,
        }
        self.previous_s[active_indices] = current_s[active_indices]
        self.last_info = info
        return observation, rewards, terminated, truncated, info

    def step_raw(
        self,
        actions: np.ndarray | Iterable[Iterable[float]],
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance transitions and return raw signals without reward.

        The legacy five-value ``step`` method remains available for the local
        reference baseline. Participant-owned trainers should use this raw
        boundary and calculate rewards outside the simulator.
        """

        observation, _legacy_rewards, terminated, truncated, info = self.step(
            actions, active_mask=active_mask
        )
        return observation, terminated, truncated, info

    def _observations(self) -> np.ndarray:
        projections, _ = self._locate()
        observations = np.empty((self.n_envs, self.observation_size), dtype=np.float32)
        for track, lanes in self._by_track(np.arange(self.n_envs)):
            observations[lanes] = observe(
                track,
                self.config,
                CarStateBatch(*(values[lanes] for values in self.state.fields)),
                Projection(*(values[lanes] for values in projections)),
            )
        return self.observation_schema.validate(observations)

    def state_to_dict(self) -> dict[str, np.ndarray]:
        return {
            "x": self.state.x.copy(),
            "y": self.state.y.copy(),
            "heading": self.state.heading.copy(),
            "speed": self.state.speed.copy(),
            "lateral_velocity": self.state.lateral_velocity.copy(),
            "yaw_rate": self.state.yaw_rate.copy(),
            "steer": self.state.steering_angle.copy(),
        }

    @property
    def done(self) -> np.ndarray:
        return self._done.copy()


# Keep the shorter name available for callers that use the usual vector-env
# terminology while retaining the explicit public class name in docs.
RacingVectorEnv = VectorizedRacingEnv
