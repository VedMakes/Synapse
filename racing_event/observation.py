"""Versioned observation and evaluation contract for the racing environment.

The environment emits physically normalized observations.  This module keeps
the field order and bounds explicit so a trainer can add a running normalizer
without making the public environment shape implicit.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

import numpy as np

from .config import SensorConfig, SimulationConfig
from .physics import CarState, CarStateBatch
from .track import Projection, TrackGeometry


OBSERVATION_SCHEMA_VERSION = "1.0"
ACTION_SCHEMA_VERSION = "1.0"
TRAINING_CONTRACT_VERSION = "1.0"
MAX_OBSERVATION_FIELDS = 256
MAX_RAY_ANGLES = SensorConfig.MAX_RAY_COUNT


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        # Huge JSON integers (e.g. 10**400) overflow float conversion.
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _optional_sha256(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest or null")
    return value


@dataclass(frozen=True)
class ObservationField:
    """One field in the fixed observation vector."""

    name: str
    low: float
    high: float
    unit: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "low": self.low,
            "high": self.high,
            "unit": self.unit,
            "description": self.description,
        }


@dataclass(frozen=True)
class ObservationSchema:
    """Names, order, bounds, and normalization policy for observations."""

    fields: tuple[ObservationField, ...]
    version: str = OBSERVATION_SCHEMA_VERSION
    dtype: str = "float32"
    normalization: str = "environment_static_bounds"
    ray_angles_deg: tuple[float, ...] = ()

    @property
    def size(self) -> int:
        return len(self.fields)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    @property
    def lows(self) -> np.ndarray:
        return np.asarray([field.low for field in self.fields], dtype=np.float32)

    @property
    def highs(self) -> np.ndarray:
        return np.asarray([field.high for field in self.fields], dtype=np.float32)

    def validate(self, observations: np.ndarray | Iterable[float]) -> np.ndarray:
        values = np.asarray(observations)
        if values.shape[-1:] != (self.size,):
            raise ValueError(f"observations must end with shape ({self.size},), got {values.shape}")
        if not np.issubdtype(values.dtype, np.floating):
            raise ValueError("observations must contain floating-point values")
        if not np.all(np.isfinite(values)):
            raise ValueError("observations must contain only finite values")
        lows = self.lows
        highs = self.highs
        if np.any(values < lows - 1.0e-6) or np.any(values > highs + 1.0e-6):
            raise ValueError("observations contain values outside the versioned bounds")
        return values

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "dtype": self.dtype,
            "normalization": self.normalization,
            "ray_angles_deg": list(self.ray_angles_deg),
            "ray_count": len(self.ray_angles_deg),
            "fields": [field.to_dict() for field in self.fields],
        }


def observe(
    track: TrackGeometry,
    config: SimulationConfig,
    state: CarState | CarStateBatch,
    projection: Projection,
) -> np.ndarray:
    """Build observations in schema order for one car or a batch on ``track``."""

    car, sensors = config.car, config.sensors
    position = np.stack((state.x, state.y), axis=-1)
    heading = np.asarray(state.heading)
    left_width, right_width = track.width_at_s(projection.s)
    # Normalize by the half-width on the side the offset points to, so +/-1 is
    # the boundary even where the two sides have different widths.
    side_width = np.where(projection.lateral_offset > 0.0, left_width, right_width)
    rays = track.raycast(
        position[..., None, :], heading[..., None] + np.deg2rad(sensors.ray_angles_deg), sensors.ray_max_range_m
    )
    curvature = track.curvature_at_s(np.asarray(projection.s)[..., None] + np.asarray(sensors.lookahead_distances_m))
    before = (
        np.clip(state.speed / car.max_speed_mps, 0.0, 1.0),
        np.clip(state.longitudinal_velocity / car.max_speed_mps, -1.0, 1.0),
        np.clip(state.lateral_velocity / car.max_speed_mps, -1.0, 1.0),
        np.clip(state.yaw_rate / 5.0, -1.0, 1.0),
        np.clip(projection.lateral_offset / side_width, -1.0, 1.0),
        track.observation_heading_error(heading, projection) / np.pi,
        state.previous_steering_command,
        state.previous_longitudinal_command,
        state.steering_angle / car.max_steering_rad,
    )
    local_width = np.clip(np.minimum(left_width, right_width) / (5.0 * car.width_m), 0.0, 1.0)
    return np.concatenate(
        (
            np.stack(before, axis=-1),
            rays / sensors.ray_max_range_m,
            np.clip(curvature * 100.0, -1.0, 1.0),
            np.asarray(local_width)[..., None],
        ),
        axis=-1,
    ).astype(np.float32)


def build_observation_schema(config: SimulationConfig) -> ObservationSchema:
    """Build the schema for a sensor configuration without inspecting state."""

    fields: list[ObservationField] = [
        ObservationField("speed", 0.0, 1.0, "normalized", "forward speed divided by maximum speed"),
        ObservationField(
            "longitudinal_velocity",
            -1.0,
            1.0,
            "normalized",
            "signed forward velocity divided by maximum speed; reverse is disabled in v1",
        ),
        ObservationField("lateral_velocity", -1.0, 1.0, "normalized", "car-frame lateral velocity divided by maximum speed"),
        ObservationField("yaw_rate", -1.0, 1.0, "normalized", "yaw rate clipped to five radians per second"),
        ObservationField("lateral_offset", -1.0, 1.0, "normalized", "signed offset divided by twice the local half-width"),
        ObservationField("heading_error", -1.0, 1.0, "normalized", "wrapped heading error divided by pi"),
        ObservationField("previous_steering", -1.0, 1.0, "normalized", "previous steering command"),
        ObservationField("previous_longitudinal", -1.0, 1.0, "normalized", "previous signed throttle/brake command"),
        ObservationField("steering_angle", -1.0, 1.0, "normalized", "current steering angle divided by its configured maximum"),
    ]
    fields.extend(
        ObservationField(
            f"ray_{index}",
            0.0,
            1.0,
            "normalized",
            f"distance to the track boundary for sensor ray {index}, divided by ray maximum range",
        )
        for index in range(len(config.sensors.ray_angles_deg))
    )
    fields.extend(
        ObservationField(
            f"curvature_lookahead_{index}",
            -1.0,
            1.0,
            "normalized",
            f"signed curvature feature at lookahead {distance:g} metres",
        )
        for index, distance in enumerate(config.sensors.lookahead_distances_m)
    )
    fields.append(
        ObservationField(
            "local_width",
            0.0,
            1.0,
            "normalized",
            "minimum local half-width divided by five times car width",
        )
    )
    return ObservationSchema(tuple(fields), ray_angles_deg=tuple(config.sensors.ray_angles_deg))


class RunningObservationNormalizer:
    """Streaming mean/variance normalizer whose state is safe to serialize.

    The environment's static bounds remain the public schema.  This optional
    trainer-side transform is deliberately separate and must be frozen by
    calling ``freeze`` (or by using ``training=False`` in ``transform``) for
    deterministic evaluation.
    """

    def __init__(self, size: int, *, epsilon: float = 1.0e-8, clip: float = 10.0):
        if int(size) <= 0:
            raise ValueError("normalizer size must be positive")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("normalizer epsilon must be positive and finite")
        if not np.isfinite(clip) or clip <= 0:
            raise ValueError("normalizer clip must be positive and finite")
        self.size = int(size)
        self.epsilon = float(epsilon)
        self.clip = float(clip)
        self.count = 0
        self.mean = np.zeros(self.size, dtype=np.float64)
        self.m2 = np.zeros(self.size, dtype=np.float64)
        self.training = True

    @property
    def variance(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.size, dtype=np.float64)
        return np.maximum(self.m2 / self.count, 0.0)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.variance + self.epsilon)

    def update(self, observations: np.ndarray | Iterable[float]) -> None:
        if not self.training:
            return
        values = np.asarray(observations, dtype=np.float64)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.size:
            raise ValueError(f"observations must have shape (batch, {self.size})")
        if not np.all(np.isfinite(values)):
            raise ValueError("observations must contain only finite values")
        batch_count = values.shape[0]
        if batch_count == 0:
            return
        batch_mean = np.mean(values, axis=0)
        centered = values - batch_mean
        batch_m2 = np.sum(centered * centered, axis=0)
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.m2 += batch_m2 + delta * delta * (self.count * batch_count / total)
        self.mean += delta * (batch_count / total)
        self.count = total

    def transform(self, observations: np.ndarray | Iterable[float], *, training: bool | None = None) -> np.ndarray:
        values = np.asarray(observations, dtype=np.float64)
        if values.shape[-1:] != (self.size,):
            raise ValueError(f"observations must end with shape ({self.size},)")
        if not np.all(np.isfinite(values)):
            raise ValueError("observations must contain only finite values")
        if training is None:
            training = self.training
        if training:
            self.update(values)
        transformed = (values - self.mean) / self.std
        return np.clip(transformed, -self.clip, self.clip).astype(np.float32)

    def freeze(self) -> None:
        self.training = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "epsilon": self.epsilon,
            "clip": self.clip,
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
            "training": self.training,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "RunningObservationNormalizer":
        if not isinstance(state, Mapping):
            raise ValueError("normalizer state must be an object")
        try:
            raw_size = state["size"]
            raw_epsilon = state["epsilon"]
            raw_clip = state["clip"]
            raw_count = state["count"]
            mean_value = state["mean"]
            m2_value = state["m2"]
        except KeyError as exc:
            raise ValueError(f"normalizer state is missing field: {exc.args[0]}") from exc
        if type(raw_size) is not int or not 1 <= raw_size <= MAX_OBSERVATION_FIELDS:
            raise ValueError(f"normalizer size must be an integer in 1..{MAX_OBSERVATION_FIELDS}")
        if isinstance(raw_epsilon, bool) or isinstance(raw_clip, bool):
            raise ValueError("normalizer epsilon and clip must be positive and finite")
        try:
            epsilon = float(raw_epsilon)
            clip = float(raw_clip)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("normalizer epsilon and clip must be positive and finite") from exc
        if isinstance(raw_count, bool):
            raise ValueError("normalizer count must be a non-negative integer")
        try:
            count = int(raw_count)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("normalizer count must be a non-negative integer") from exc
        if count < 0 or (isinstance(raw_count, float) and raw_count != count):
            raise ValueError("normalizer count must be a non-negative integer")
        normalizer = cls(raw_size, epsilon=epsilon, clip=clip)
        normalizer.count = count
        normalizer.mean = cls._state_vector(mean_value, raw_size)
        normalizer.m2 = cls._state_vector(m2_value, raw_size)
        normalizer.training = bool(state.get("training", False))
        if not np.all(np.isfinite(normalizer.mean)) or not np.all(np.isfinite(normalizer.m2)):
            raise ValueError("normalizer statistics are invalid")
        return normalizer

    @staticmethod
    def _state_vector(value: Any, size: int) -> np.ndarray:
        if isinstance(value, np.ndarray):
            if value.shape != (size,):
                raise ValueError("normalizer statistics have the wrong shape")
            try:
                result = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("normalizer statistics are invalid") from exc
        elif isinstance(value, (list, tuple)):
            if len(value) != size:
                raise ValueError("normalizer statistics have the wrong shape")
            result = np.empty(size, dtype=np.float64)
            for index, item in enumerate(value):
                result[index] = _finite_float(item, "normalizer statistics")
        else:
            raise ValueError("normalizer statistics have the wrong shape")
        if not np.all(np.isfinite(result)):
            raise ValueError("normalizer statistics are invalid")
        return result

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RunningObservationNormalizer":
        return cls.from_state_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TrainingContract:
    """Serializable model/environment boundary used by training and evaluation."""

    observation: ObservationSchema
    track_ids: tuple[str, ...] = ()
    track_hashes: tuple[str, ...] = ()
    config_hash: str = ""
    action_distribution: str = "participant_defined"
    evaluation_spawn: str = "fixed_start_line_standing_zero_noise"
    deterministic_evaluation: bool = True
    reward_config_hash: str | None = None
    reward_sha256: str | None = None
    version: str = TRAINING_CONTRACT_VERSION

    @staticmethod
    def config_hash_for(config: SimulationConfig) -> str:
        payload = {
            "tick_hz": config.tick_hz,
            "car": config.car.__dict__,
            "episode": config.episode.__dict__,
            "sensors": config.sensors.__dict__,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def for_config(
        cls,
        config: SimulationConfig,
        *,
        track_ids: Iterable[str] = (),
        track_hashes: Iterable[str] = (),
    ) -> "TrainingContract":
        ids = tuple(track_ids)
        hashes = tuple(track_hashes)
        if hashes and len(ids) != len(hashes):
            raise ValueError("track_ids and track_hashes must have the same length")
        return cls(
            observation=build_observation_schema(config),
            track_ids=ids,
            track_hashes=hashes,
            config_hash=cls.config_hash_for(config),
        )

    @property
    def action_names(self) -> tuple[str, str]:
        return ("steering", "throttle_brake")

    def to_dict(self, normalizer: RunningObservationNormalizer | None = None) -> dict[str, Any]:
        if normalizer is not None and normalizer.size != self.observation.size:
            raise ValueError("normalizer size does not match observation schema")
        return {
            "version": self.version,
            "action": {
                "version": ACTION_SCHEMA_VERSION,
                "names": list(self.action_names),
                "shape": [2],
                "dtype": "float32",
                "bounds": [[-1.0, 1.0], [-1.0, 1.0]],
                "semantics": ["steering", "positive throttle, zero coast, negative brake"],
                "finite_inputs_required": True,
            },
            "observation": self.observation.to_dict(),
            "tracks": {"ids": list(self.track_ids), "hashes": list(self.track_hashes)},
            "config_hash": self.config_hash,
            "training_provenance": {
                "reward_config_hash": self.reward_config_hash,
                "reward_sha256": self.reward_sha256,
            },
            "trainer": {
                "action_distribution": self.action_distribution,
                "normalizer": None if normalizer is None else normalizer.state_dict(),
            },
            "evaluation": {
                "deterministic": self.deterministic_evaluation,
                "spawn": self.evaluation_spawn,
                "policy_action": "mean",
                "normalizer_updates": False,
            },
        }

    def save(self, path: str | Path, *, normalizer: RunningObservationNormalizer | None = None) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(self.to_dict(normalizer), sort_keys=True, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> tuple["TrainingContract", RunningObservationNormalizer | None]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> tuple["TrainingContract", RunningObservationNormalizer | None]:
        if not isinstance(data, Mapping):
            raise ValueError("training contract must be an object")
        if data.get("version") != TRAINING_CONTRACT_VERSION:
            raise ValueError(f"unsupported training contract version: {data.get('version')!r}")
        observation_data = data.get("observation")
        if not isinstance(observation_data, Mapping):
            raise ValueError("training contract observation must be an object")
        fields = _parse_observation_fields(observation_data.get("fields"))
        ray_angles = _parse_ray_angles(observation_data.get("ray_angles_deg", ()))
        if "ray_count" in observation_data:
            ray_count = observation_data["ray_count"]
            if type(ray_count) is not int or ray_count != len(ray_angles):
                raise ValueError("observation ray_count does not match ray_angles_deg")
        schema = ObservationSchema(
            fields=fields,
            version=observation_data.get("version", ""),
            dtype=observation_data.get("dtype", ""),
            normalization=observation_data.get("normalization", ""),
            ray_angles_deg=ray_angles,
        )
        if schema.version != OBSERVATION_SCHEMA_VERSION or schema.dtype != "float32":
            raise ValueError("unsupported observation schema")
        tracks = data.get("tracks", {})
        provenance = data.get("training_provenance", {})
        trainer = data.get("trainer", {})
        evaluation = data.get("evaluation", {})
        action = data.get("action", {})
        for name, value in (
            ("tracks", tracks),
            ("training_provenance", provenance),
            ("trainer", trainer),
            ("evaluation", evaluation),
            ("action", action),
        ):
            if not isinstance(value, Mapping):
                raise ValueError(f"training contract {name} must be an object")
        if action.get("version") != ACTION_SCHEMA_VERSION or action.get("shape") != [2]:
            raise ValueError("unsupported action schema")
        ids = tracks.get("ids", [])
        hashes = tracks.get("hashes", [])
        if not isinstance(ids, (list, tuple)) or not isinstance(hashes, (list, tuple)):
            raise ValueError("training contract tracks must contain lists of IDs and hashes")
        track_ids = tuple(ids)
        track_hashes = tuple(hashes)
        if not all(isinstance(value, str) for value in (*track_ids, *track_hashes)):
            raise ValueError("training contract track IDs and hashes must be strings")
        contract = cls(
            observation=schema,
            track_ids=track_ids,
            track_hashes=track_hashes,
            config_hash=str(data.get("config_hash", "")),
            action_distribution=str(trainer.get("action_distribution", "")),
            evaluation_spawn=str(evaluation.get("spawn", "")),
            deterministic_evaluation=bool(evaluation.get("deterministic", False)),
            reward_config_hash=_optional_sha256(provenance.get("reward_config_hash"), "training_provenance.reward_config_hash"),
            reward_sha256=_optional_sha256(provenance.get("reward_sha256"), "training_provenance.reward_sha256"),
            version=str(data["version"]),
        )
        if (contract.reward_config_hash is None) != (contract.reward_sha256 is None):
            raise ValueError("training provenance reward hashes must be both present or both null")
        normalizer_data = trainer.get("normalizer")
        if normalizer_data is None:
            normalizer = None
        else:
            if not isinstance(normalizer_data, Mapping):
                raise ValueError("training contract normalizer must be an object or null")
            normalizer_size = normalizer_data.get("size")
            if type(normalizer_size) is not int or normalizer_size != schema.size:
                raise ValueError("saved normalizer size does not match observation schema")
            normalizer = RunningObservationNormalizer.from_state_dict(normalizer_data)
        return contract, normalizer


def _parse_observation_fields(value: Any) -> tuple[ObservationField, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_OBSERVATION_FIELDS:
        raise ValueError(
            f"training contract observation must contain 1..{MAX_OBSERVATION_FIELDS} fields"
        )
    expected = {"name", "low", "high", "unit", "description"}
    fields: list[ObservationField] = []
    for index, raw_field in enumerate(value):
        if not isinstance(raw_field, dict) or set(raw_field) != expected:
            raise ValueError(
                f"observation field {index} must have name, low, high, unit, and description"
            )
        name = raw_field["name"]
        unit = raw_field["unit"]
        description = raw_field["description"]
        if not all(isinstance(item, str) for item in (name, unit, description)) or not name:
            raise ValueError(f"observation field {index} text fields must be strings")
        low = _finite_float(raw_field["low"], f"observation field {index} low")
        high = _finite_float(raw_field["high"], f"observation field {index} high")
        if low > high:
            raise ValueError(f"observation field {index} low must not exceed high")
        fields.append(ObservationField(
            name=name,
            low=raw_field["low"],
            high=raw_field["high"],
            unit=unit,
            description=description,
        ))
    return tuple(fields)


def _parse_ray_angles(value: Any) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("observation ray_angles_deg must be a list")
    if len(value) > MAX_RAY_ANGLES:
        raise ValueError(f"observation ray_angles_deg must contain at most {MAX_RAY_ANGLES} angles")
    angles: list[float] = []
    for item in value:
        angle = _finite_float(item, "observation ray_angles_deg")
        if not SensorConfig.MIN_RAY_ANGLE_DEG <= angle <= SensorConfig.MAX_RAY_ANGLE_DEG:
            raise ValueError("observation ray_angles_deg must stay within [-90, 90] degrees")
        angles.append(angle)
    if len(set(angles)) != len(angles):
        raise ValueError("observation ray_angles_deg must not contain duplicates")
    if angles and 0.0 not in angles:
        raise ValueError("observation ray_angles_deg must include one forward center ray at 0 degrees")
    return tuple(angles)
