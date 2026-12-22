"""Safe, declarative NumPy participant model artifacts.

The artifact format deliberately supports a small sequential MLP rather than
loading participant Python, pickle, or arbitrary operator graphs. It is an
organizer-side evaluation format: participant reward code is never imported or
executed here.
"""

from __future__ import annotations

from dataclasses import dataclass
import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any
import zipfile

import numpy as np

from .observation import RunningObservationNormalizer, TrainingContract


ARTIFACT_FORMAT = "synapse_numpy_mlp"
ARTIFACT_FORMAT_VERSION = 1
_REQUIRED_FILES = {"manifest.json", "training_contract.json", "weights.npz"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_KEYS = {
    "format",
    "format_version",
    "environment_code_hash",
    "observation",
    "action",
    "preprocessing",
    "layers",
    "weights_sha256",
    "training_contract_sha256",
}
_OBSERVATION_KEYS = {"schema_version", "size", "dtype"}
_OBSERVATION_OPTIONAL_KEYS = {"ray_angles_deg", "ray_count"}
_ACTION_KEYS = {"schema_version", "size", "dtype", "bounds", "output_activation"}
_PREPROCESSING_KEYS = {"kind", "mean", "scale", "clip"}
_LAYER_KEYS = {"name", "weights", "bias", "activation"}
_ACTIVATIONS = {"identity", "relu", "tanh"}


@dataclass(frozen=True)
class ArtifactLimits:
    """Resource limits applied before model bytes become executable arrays."""

    max_layers: int = 8
    max_layer_width: int = 1024
    max_parameters: int = 1_000_000
    max_artifact_bytes: int = 64 * 1024 * 1024
    max_batch_size: int = 64

    def validate(self) -> None:
        for name in (
            "max_layers",
            "max_layer_width",
            "max_parameters",
            "max_artifact_bytes",
            "max_batch_size",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class _Layer:
    name: str
    weights: np.ndarray
    bias: np.ndarray
    activation: str


@dataclass(frozen=True)
class _NpyHeader:
    raw: bytes
    shape: tuple[int, ...]
    fortran_order: bool


_NPY_MAGIC = b"\x93NUMPY"
_MAX_NPY_HEADER_BYTES = 4096


@dataclass(frozen=True)
class ParticipantModelArtifact:
    """A validated participant-owned model with deterministic NumPy inference."""

    manifest: dict[str, Any]
    contract: TrainingContract
    normalizer: RunningObservationNormalizer | None
    layers: tuple[_Layer, ...]
    artifact_sha256: str
    limits: ArtifactLimits
    _affine_mean: np.ndarray | None = None
    _affine_scale: np.ndarray | None = None
    _affine_clip: np.ndarray | None = None

    @property
    def observation_size(self) -> int:
        return self.contract.observation.size

    @property
    def action_size(self) -> int:
        return 2

    def __call__(self, observations: np.ndarray) -> np.ndarray:
        values = np.asarray(observations, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.observation_size:
            raise ValueError(
                f"artifact policy expects shape (batch, {self.observation_size})"
            )
        if values.shape[0] > self.limits.max_batch_size:
            raise ValueError(
                f"artifact policy batch exceeds max_batch_size={self.limits.max_batch_size}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("artifact policy input must contain only finite values")

        if self.normalizer is not None:
            values = self.normalizer.transform(values, training=False)
        elif self._affine_mean is not None:
            assert self._affine_scale is not None and self._affine_clip is not None
            values = np.clip(
                (values - self._affine_mean) / self._affine_scale,
                -self._affine_clip,
                self._affine_clip,
            ).astype(np.float32, copy=False)

        for layer in self.layers:
            values = values @ layer.weights.T + layer.bias
            if layer.activation == "relu":
                values = np.maximum(values, 0.0)
            elif layer.activation == "tanh":
                values = np.tanh(values)
            values = np.asarray(values, dtype=np.float32)
            if not np.all(np.isfinite(values)):
                raise ValueError("artifact policy produced non-finite values")

        if values.shape[1] != self.action_size or np.any(values < -1.0) or np.any(values > 1.0):
            raise ValueError("artifact policy output must be two finite actions in [-1, 1]")
        return values


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON does not allow non-finite constant {value}")


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_bytes(raw: bytes, name: str) -> dict[str, Any]:
    try:
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"artifact JSON is invalid: {name}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"artifact JSON must be an object: {name}")
    return data


def _load_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"artifact JSON is invalid: {path.name}") from exc
    return _load_json_bytes(raw, path.name)


def _strict_keys(value: dict[str, Any], expected: set[str], name: str) -> None:
    unknown = set(value) - expected
    missing = expected - set(value)
    if unknown:
        raise ValueError(f"artifact.{name} has unknown fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"artifact.{name} is missing fields: {sorted(missing)}")


def _required_keys(value: dict[str, Any], required: set[str], allowed: set[str], name: str) -> None:
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ValueError(f"artifact.{name} has unknown fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"artifact.{name} is missing fields: {sorted(missing)}")


def _sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_bounded_file(path: Path, limit: int, name: str) -> bytes:
    try:
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
    except OSError as exc:
        raise ValueError(f"artifact file could not be read: {name}") from exc
    if len(raw) > limit:
        raise ValueError("artifact.resource_limit: artifact is too large")
    return raw


def _require_hash(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _require_finite_vector(value: Any, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return array


def _validate_paths(root: Path, limits: ArtifactLimits) -> dict[str, Path]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("artifact path must be a real directory")
    entries = list(root.iterdir())
    names = {entry.name for entry in entries}
    if names != _REQUIRED_FILES:
        raise ValueError(
            f"artifact must contain exactly {sorted(_REQUIRED_FILES)}; got {sorted(names)}"
        )
    result: dict[str, Path] = {}
    total_bytes = 0
    for name in sorted(_REQUIRED_FILES):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"artifact file must be a regular non-symlink file: {name}")
        size = path.stat().st_size
        total_bytes += size
        result[name] = path
    if total_bytes > limits.max_artifact_bytes:
        raise ValueError("artifact.resource_limit: artifact is too large")
    return result


def _validate_preprocessing(
    preprocessing: dict[str, Any], observation_size: int, normalizer: RunningObservationNormalizer | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    unknown = set(preprocessing) - _PREPROCESSING_KEYS
    if unknown or "kind" not in preprocessing:
        raise ValueError(f"artifact.preprocessing has invalid fields: {sorted(unknown)}")
    kind = preprocessing["kind"]
    if kind == "identity":
        if any(key in preprocessing for key in ("mean", "scale", "clip")):
            raise ValueError("identity preprocessing cannot include affine parameters")
        if normalizer is not None:
            raise ValueError("identity preprocessing cannot include a contract normalizer")
        return None, None, None
    if kind == "contract_normalizer":
        if normalizer is None or normalizer.training:
            raise ValueError("contract_normalizer requires a frozen normalizer")
        if any(key in preprocessing for key in ("mean", "scale", "clip")):
            raise ValueError("contract_normalizer cannot include affine parameters")
        return None, None, None
    if kind != "affine":
        raise ValueError(f"unsupported artifact preprocessing kind: {kind!r}")
    if not {"mean", "scale", "clip"}.issubset(preprocessing):
        raise ValueError("affine preprocessing requires mean, scale, and clip")
    if normalizer is not None:
        raise ValueError("affine preprocessing cannot include a contract normalizer")
    mean = _require_finite_vector(preprocessing["mean"], observation_size, "preprocessing.mean")
    scale = _require_finite_vector(preprocessing["scale"], observation_size, "preprocessing.scale")
    clip = _require_finite_vector(preprocessing["clip"], observation_size, "preprocessing.clip")
    if np.any(scale <= 0.0) or np.any(clip <= 0.0):
        raise ValueError("affine preprocessing scale and clip must be positive")
    return mean, scale, clip


def _read_zip_bytes(stream: Any, size: int, name: str) -> bytes:
    chunks = bytearray()
    try:
        remaining = size
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                break
            chunks.extend(chunk)
            remaining -= len(chunk)
    except Exception as exc:
        raise ValueError(f"artifact.weights: {name!r} could not be decompressed safely") from exc
    if remaining:
        raise ValueError(f"artifact.weights: {name!r} is truncated")
    return bytes(chunks)


def _inspect_npy_header(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> _NpyHeader:
    name = info.filename
    try:
        with archive.open(info, "r") as stream:
            prefix = _read_zip_bytes(stream, 8, name)
            if prefix[:6] != _NPY_MAGIC:
                raise ValueError(f"artifact.weights: {name!r} is not a numeric array")
            major, minor = prefix[6], prefix[7]
            if (major, minor) == (1, 0):
                length_raw = _read_zip_bytes(stream, 2, name)
                header_len = int.from_bytes(length_raw, "little")
                raw_prefix = prefix + length_raw
            elif (major, minor) in ((2, 0), (3, 0)):
                length_raw = _read_zip_bytes(stream, 4, name)
                header_len = int.from_bytes(length_raw, "little")
                raw_prefix = prefix + length_raw
            else:
                raise ValueError(f"artifact.weights: {name!r} has an unsupported npy version")
            if not 0 < header_len <= _MAX_NPY_HEADER_BYTES:
                raise ValueError(f"artifact.weights: {name!r} has an invalid npy header length")
            header_bytes = _read_zip_bytes(stream, header_len, name)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("artifact.weights: weights.npz could not be loaded safely") from exc
    try:
        header = ast.literal_eval(header_bytes.decode("utf-8" if major == 3 else "latin1"))
    except (UnicodeError, ValueError, SyntaxError, MemoryError, RecursionError) as exc:
        raise ValueError(f"artifact.weights: {name!r} has an invalid npy header") from exc
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise ValueError(f"artifact.weights: {name!r} has an invalid npy header")
    descr = header["descr"]
    if not isinstance(descr, str):
        raise ValueError("artifact.weights: arrays must have dtype float32")
    try:
        dtype = np.dtype(descr)
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact.weights: arrays must have dtype float32") from exc
    if dtype != np.dtype("float32"):
        raise ValueError("artifact.weights: arrays must have dtype float32")
    fortran_order = header["fortran_order"]
    if not isinstance(fortran_order, bool):
        raise ValueError(f"artifact.weights: {name!r} has an invalid npy header")
    shape = header["shape"]
    if not isinstance(shape, tuple) or any(type(dimension) is not int or dimension < 0 for dimension in shape):
        raise ValueError(f"artifact.weights: {name!r} has an invalid shape")
    return _NpyHeader(raw_prefix + header_bytes, shape, fortran_order)


def _read_npy_array(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, header: _NpyHeader,
) -> np.ndarray:
    name = info.filename
    payload_size = math.prod(header.shape) * 4
    try:
        with archive.open(info, "r") as stream:
            if _read_zip_bytes(stream, len(header.raw), name) != header.raw:
                raise ValueError(f"artifact.weights: {name!r} changed while loading")
            payload = _read_zip_bytes(stream, payload_size, name)
            try:
                trailing = stream.read(1)
            except Exception as exc:
                raise ValueError(f"artifact.weights: {name!r} could not be decompressed safely") from exc
            if trailing:
                raise ValueError(f"artifact.weights: {name!r} has trailing data")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("artifact.weights: weights.npz could not be loaded safely") from exc
    array = np.frombuffer(payload, dtype=np.float32)
    if header.fortran_order:
        array = array.reshape(header.shape, order="F")
    else:
        array = array.reshape(header.shape, order="C")
    return array.copy()


def _load_layers(
    manifest_layers: Any,
    weights_bytes: bytes,
    observation_size: int,
    limits: ArtifactLimits,
) -> tuple[_Layer, ...]:
    if not isinstance(manifest_layers, list) or not manifest_layers:
        raise ValueError("artifact.layers must be a non-empty list")
    if len(manifest_layers) > limits.max_layers:
        raise ValueError("artifact.resource_limit: too many layers")

    declared: list[tuple[int, str, str, str, str]] = []
    expected_keys: set[str] = set()
    for index, raw_layer in enumerate(manifest_layers):
        if not isinstance(raw_layer, dict):
            raise ValueError(f"artifact.layers[{index}] must be an object")
        _strict_keys(raw_layer, _LAYER_KEYS, f"layers[{index}]")
        name = raw_layer["name"]
        weights_name = raw_layer["weights"]
        bias_name = raw_layer["bias"]
        activation = raw_layer["activation"]
        if not all(isinstance(value, str) and value for value in (name, weights_name, bias_name)):
            raise ValueError(f"artifact.layers[{index}] names must be non-empty strings")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported artifact activation: {activation!r}")
        if weights_name == bias_name or weights_name in expected_keys or bias_name in expected_keys:
            raise ValueError("artifact layer weight keys must be unique")
        expected_keys.update((weights_name, bias_name))
        declared.append((index, name, weights_name, bias_name, activation))

    try:
        # Parse the exact bytes that were hash-verified, never the path again.
        archive = zipfile.ZipFile(io.BytesIO(weights_bytes), "r")
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, ValueError) as exc:
        raise ValueError("artifact.weights: weights.npz could not be loaded safely") from exc
    try:
        with archive:
            infos = archive.infolist()
            by_name: dict[str, zipfile.ZipInfo] = {}
            for info in infos:
                if info.is_dir() or not info.filename.endswith(".npy"):
                    raise ValueError("artifact.weights: archive keys do not match the manifest")
                key = info.filename[:-4]
                if key in by_name:
                    raise ValueError("artifact.weights: archive keys do not match the manifest")
                by_name[key] = info
            names = set(by_name)
            if names != expected_keys:
                missing = expected_keys - names
                if missing:
                    raise ValueError(
                        f"artifact.weights: missing declared array {sorted(missing)[0]!r}"
                    )
                raise ValueError("artifact.weights: archive keys do not match the manifest")
            if len(infos) != len(expected_keys):
                raise ValueError("artifact.weights: archive keys do not match the manifest")
            declared_total = 0
            for info in infos:
                if info.file_size < 0 or info.file_size > limits.max_artifact_bytes:
                    raise ValueError("artifact.resource_limit: weights.npz declared size is too large")
                declared_total += info.file_size
            if declared_total > limits.max_artifact_bytes:
                raise ValueError("artifact.resource_limit: weights.npz declared size is too large")

            headers: dict[str, _NpyHeader] = {}
            input_size = observation_size
            parameter_count = 0
            for index, name, weights_name, bias_name, activation in declared:
                for array_name in (weights_name, bias_name):
                    headers[array_name] = _inspect_npy_header(archive, by_name[array_name])
                weights_header = headers[weights_name]
                bias_header = headers[bias_name]
                if len(weights_header.shape) != 2 or len(bias_header.shape) != 1:
                    raise ValueError("artifact.weights: dense arrays have invalid rank")
                if weights_header.shape[1] != input_size or bias_header.shape != (weights_header.shape[0],):
                    raise ValueError("artifact.weights: dense array shapes do not chain")
                output_size = weights_header.shape[0]
                if output_size <= 0 or output_size > limits.max_layer_width:
                    raise ValueError("artifact.resource_limit: layer width is too large")
                parameter_count += math.prod(weights_header.shape) + math.prod(bias_header.shape)
                if parameter_count > limits.max_parameters:
                    raise ValueError("artifact.resource_limit: too many model parameters")
                for array_name in (weights_name, bias_name):
                    header = headers[array_name]
                    expected_size = len(header.raw) + math.prod(header.shape) * 4
                    if by_name[array_name].file_size != expected_size:
                        raise ValueError(
                            f"artifact.weights: {array_name!r} declared size does not match its header"
                        )
                    if expected_size > limits.max_artifact_bytes:
                        raise ValueError("artifact.resource_limit: weights.npz declared size is too large")
                input_size = output_size

            if input_size != 2:
                raise ValueError("artifact model must end with two action outputs")
            if manifest_layers[-1]["activation"] != "tanh":
                raise ValueError("artifact final activation must be tanh")

            layers: list[_Layer] = []
            for index, name, weights_name, bias_name, activation in declared:
                weights = _read_npy_array(archive, by_name[weights_name], headers[weights_name])
                bias = _read_npy_array(archive, by_name[bias_name], headers[bias_name])
                if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(bias)):
                    raise ValueError("artifact.weights: arrays must be finite")
                layers.append(_Layer(name, weights, bias, activation))
    finally:
        archive.close()
    return tuple(layers)


def _artifact_digest(contents: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name in sorted(contents):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(contents[name])
    return digest.hexdigest()


def load_participant_artifact(
    path: str | Path,
    *,
    limits: ArtifactLimits | None = None,
) -> ParticipantModelArtifact:
    """Validate and load a declarative artifact without executing participant code."""

    limits = limits or ArtifactLimits()
    limits.validate()
    root_path = Path(path)
    if root_path.is_symlink():
        raise ValueError("artifact path must be a real directory")
    root = root_path.resolve()
    files = _validate_paths(root, limits)
    manifest_raw = _read_bounded_file(
        files["manifest.json"], limits.max_artifact_bytes, "manifest.json"
    )
    manifest = _load_json_bytes(manifest_raw, "manifest.json")
    _strict_keys(manifest, _MANIFEST_KEYS, "manifest")
    if manifest["format"] != ARTIFACT_FORMAT or manifest["format_version"] != ARTIFACT_FORMAT_VERSION:
        raise ValueError("artifact.schema: unsupported model artifact format")
    _require_hash(manifest["environment_code_hash"], "manifest.environment_code_hash")
    weights_hash = _require_hash(manifest["weights_sha256"], "manifest.weights_sha256")
    contract_hash = _require_hash(manifest["training_contract_sha256"], "manifest.training_contract_sha256")
    weights_raw = _read_bounded_file(
        files["weights.npz"], limits.max_artifact_bytes, "weights.npz"
    )
    if hashlib.sha256(weights_raw).hexdigest() != weights_hash:
        raise ValueError("artifact.hash: weights.npz hash mismatch")
    contract_raw = _read_bounded_file(
        files["training_contract.json"], limits.max_artifact_bytes, "training_contract.json"
    )
    if hashlib.sha256(contract_raw).hexdigest() != contract_hash:
        raise ValueError("artifact.hash: training_contract.json hash mismatch")

    observation = manifest["observation"]
    if not isinstance(observation, dict):
        raise ValueError("artifact.observation must be an object")
    _required_keys(observation, _OBSERVATION_KEYS, _OBSERVATION_KEYS | _OBSERVATION_OPTIONAL_KEYS, "observation")
    if observation["schema_version"] != "1.0" or observation["dtype"] != "float32":
        raise ValueError("artifact.contract: unsupported observation schema")
    if type(observation["size"]) is not int or observation["size"] <= 0:
        raise ValueError("artifact.observation.size must be a positive integer")

    action = manifest["action"]
    if not isinstance(action, dict):
        raise ValueError("artifact.action must be an object")
    _strict_keys(action, _ACTION_KEYS, "action")
    if action["schema_version"] != "1.0" or action["size"] != 2 or action["dtype"] != "float32":
        raise ValueError("artifact.contract: unsupported action schema")
    if action["bounds"] != [[-1.0, 1.0], [-1.0, 1.0]] or action["output_activation"] != "tanh":
        raise ValueError("artifact.contract: action bounds or output activation mismatch")

    contract, normalizer = TrainingContract.from_dict(
        _load_json_bytes(contract_raw, "training_contract.json")
    )
    if contract.observation.size != observation["size"] or contract.observation.version != observation["schema_version"]:
        raise ValueError("artifact.contract: manifest and training contract disagree")
    if "ray_angles_deg" in observation and tuple(float(value) for value in observation["ray_angles_deg"]) != contract.observation.ray_angles_deg:
        raise ValueError("artifact.contract: manifest and training contract ray angles disagree")
    if "ray_count" in observation and observation["ray_count"] != len(contract.observation.ray_angles_deg):
        raise ValueError("artifact.contract: manifest ray count is inconsistent")
    if not contract.track_ids or len(contract.track_ids) != len(contract.track_hashes):
        raise ValueError("artifact.contract: training track IDs and hashes must be paired")
    if len(contract.track_hashes) != len(set(contract.track_hashes)):
        raise ValueError("artifact.contract: training track hashes must be unique")
    if normalizer is not None and normalizer.training:
        raise ValueError("artifact.contract: normalizer must be frozen")

    preprocessing = manifest["preprocessing"]
    if not isinstance(preprocessing, dict):
        raise ValueError("artifact.preprocessing must be an object")
    affine_mean, affine_scale, affine_clip = _validate_preprocessing(
        preprocessing, observation["size"], normalizer
    )
    layers = _load_layers(manifest["layers"], weights_raw, observation["size"], limits)
    return ParticipantModelArtifact(
        manifest=manifest,
        contract=contract,
        normalizer=normalizer,
        layers=layers,
        artifact_sha256=_artifact_digest(
            {
                "manifest.json": manifest_raw,
                "training_contract.json": contract_raw,
                "weights.npz": weights_raw,
            }
        ),
        limits=limits,
        _affine_mean=affine_mean,
        _affine_scale=affine_scale,
        _affine_clip=affine_clip,
    )


def save_layers(
    layers: list[tuple[np.ndarray, np.ndarray, str]] | tuple[tuple[np.ndarray, np.ndarray, str], ...],
    output: str | Path,
    contract: TrainingContract,
    *,
    preprocessing: dict[str, Any] | None = None,
    environment_code_hash: str | None = None,
) -> Path:
    """Write the safe declarative artifact for NumPy/sklearn-style models."""
    from .trajectory import engine_code_hash

    destination = Path(output).resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError("artifact output must be a new directory")
    if not isinstance(contract, TrainingContract):
        raise TypeError("contract must be a TrainingContract")
    if not layers:
        raise ValueError("layers must contain at least one dense layer")
    processing = preprocessing or {"kind": "identity"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        arrays: dict[str, np.ndarray] = {}
        manifest_layers: list[dict[str, str]] = []
        input_size = contract.observation.size
        for index, (raw_weights, raw_bias, activation) in enumerate(layers):
            weights = np.asarray(raw_weights, dtype=np.float32)
            bias = np.asarray(raw_bias, dtype=np.float32)
            if weights.ndim != 2 or bias.ndim != 1 or weights.shape[1] != input_size or bias.shape != (weights.shape[0],):
                raise ValueError(f"layer {index} has incompatible dense shapes")
            if activation not in _ACTIVATIONS:
                raise ValueError(f"unsupported artifact activation: {activation!r}")
            if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(bias)):
                raise ValueError("layer weights and biases must be finite")
            weights_name, bias_name = f"layer_{index}_weights", f"layer_{index}_bias"
            arrays[weights_name] = weights
            arrays[bias_name] = bias
            manifest_layers.append({"name": f"layer_{index}", "weights": weights_name, "bias": bias_name, "activation": activation})
            input_size = weights.shape[0]
        if input_size != 2 or manifest_layers[-1]["activation"] != "tanh":
            raise ValueError("artifact layers must end in two tanh actions")
        np.savez(temporary / "weights.npz", **arrays)
        contract.save(temporary / "training_contract.json")
        manifest = {
            "format": ARTIFACT_FORMAT,
            "format_version": ARTIFACT_FORMAT_VERSION,
            "environment_code_hash": environment_code_hash or engine_code_hash(),
            "observation": {
                "schema_version": contract.observation.version,
                "size": contract.observation.size,
                "dtype": contract.observation.dtype,
                "ray_angles_deg": list(contract.observation.ray_angles_deg),
                "ray_count": len(contract.observation.ray_angles_deg),
            },
            "action": {"schema_version": "1.0", "size": 2, "dtype": "float32", "bounds": [[-1.0, 1.0], [-1.0, 1.0]], "output_activation": "tanh"},
            "preprocessing": processing,
            "layers": manifest_layers,
            "weights_sha256": _sha256_bytes(temporary / "weights.npz"),
            "training_contract_sha256": _sha256_bytes(temporary / "training_contract.json"),
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        load_participant_artifact(temporary)
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


__all__ = ["ARTIFACT_FORMAT", "ARTIFACT_FORMAT_VERSION", "ArtifactLimits", "ParticipantModelArtifact", "load_participant_artifact", "save_layers"]
