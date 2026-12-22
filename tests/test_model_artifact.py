from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from racing_event.evaluation import evaluate_participant_artifact, validate_evaluation_contract
from racing_event import model_artifact
from racing_event.model_artifact import load_participant_artifact
from racing_event.observation import RunningObservationNormalizer, TrainingContract
from racing_event.track import TrackGeometry
from racing_event.trajectory import engine_code_hash
from racing_event.config import SimulationConfig
from racing_event.vector_env import VectorizedRacingEnv


ROOT = Path(__file__).resolve().parents[1]
TRACK = TrackGeometry.from_file(ROOT / "tests/fixtures/tracks/synthetic_oval.json")
FLOWING = TrackGeometry.from_file(ROOT / "tests/fixtures/tracks/synthetic_flowing.json")
CONFIG = SimulationConfig.from_file(ROOT / "config/simulation.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_artifact(
    root: Path,
    *,
    preprocessing: dict[str, object] | None = None,
    normalizer: RunningObservationNormalizer | None = None,
    layers: list[tuple[str, np.ndarray, np.ndarray, str]] | None = None,
) -> None:
    root.mkdir(parents=True)
    contract = TrainingContract.for_config(
        CONFIG,
        track_ids=(TRACK.track_id,),
        track_hashes=(TRACK.content_hash,),
    )
    contract.save(root / "training_contract.json", normalizer=normalizer)
    layers = layers or [
        ("dense_0", np.zeros((4, 23), dtype=np.float32), np.zeros(4, dtype=np.float32), "relu"),
        ("dense_1", np.zeros((2, 4), dtype=np.float32), np.zeros(2, dtype=np.float32), "tanh"),
    ]
    arrays: dict[str, np.ndarray] = {}
    manifest_layers: list[dict[str, str]] = []
    for name, weights, bias, activation in layers:
        weights_name = f"{name}_weights"
        bias_name = f"{name}_bias"
        arrays[weights_name] = weights
        arrays[bias_name] = bias
        manifest_layers.append({
            "name": name,
            "weights": weights_name,
            "bias": bias_name,
            "activation": activation,
        })
    np.savez(root / "weights.npz", **arrays)
    preprocessing = preprocessing or {"kind": "identity"}
    manifest = {
        "format": "synapse_numpy_mlp",
        "format_version": 1,
        "environment_code_hash": engine_code_hash(),
        "observation": {"schema_version": "1.0", "size": 23, "dtype": "float32"},
        "action": {
            "schema_version": "1.0",
            "size": 2,
            "dtype": "float32",
            "bounds": [[-1.0, 1.0], [-1.0, 1.0]],
            "output_activation": "tanh",
        },
        "preprocessing": preprocessing,
        "layers": manifest_layers,
        "weights_sha256": _sha256(root / "weights.npz"),
        "training_contract_sha256": _sha256(root / "training_contract.json"),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _npy_header_only(shape: tuple[int, ...]) -> bytes:
    header = repr({"descr": "<f4", "fortran_order": False, "shape": shape})
    total = 10 + len(header) + 1
    padding = (64 - total % 64) % 64
    encoded = (header + " " * padding + "\n").encode("latin1")
    return b"\x93NUMPY\x01\x00" + len(encoded).to_bytes(2, "little") + encoded


def _patch_zip_central_uncompressed_size(raw: bytearray, member: str, size: int) -> None:
    end_record = raw.rfind(b"PK\x05\x06")
    if end_record < 0:
        raise AssertionError("missing zip end record")
    cd_size = int.from_bytes(raw[end_record + 12:end_record + 16], "little")
    cd_offset = int.from_bytes(raw[end_record + 16:end_record + 20], "little")
    position = cd_offset
    while position < cd_offset + cd_size:
        if raw[position:position + 4] != b"PK\x01\x02":
            raise AssertionError("invalid zip central directory")
        name_length = int.from_bytes(raw[position + 28:position + 30], "little")
        extra_length = int.from_bytes(raw[position + 30:position + 32], "little")
        comment_length = int.from_bytes(raw[position + 32:position + 34], "little")
        name = bytes(raw[position + 46:position + 46 + name_length]).decode("ascii")
        if name == member:
            raw[position + 24:position + 28] = size.to_bytes(4, "little")
            return
        position += 46 + name_length + extra_length + comment_length
    raise AssertionError(f"missing zip member {member}")


def replace_weights(root: Path, raw: bytes) -> None:
    (root / "weights.npz").write_bytes(raw)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["weights_sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def replace_contract(root: Path, contract: dict[str, object]) -> None:
    path = root / "training_contract.json"
    path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["training_contract_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


class ModelArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_variable_mlp_is_deterministic_and_bounded(self) -> None:
        root = Path(self.temp.name) / "artifact"
        layers = [
            ("first", np.full((4, 23), 0.01, dtype=np.float32), np.zeros(4, dtype=np.float32), "relu"),
            ("last", np.full((2, 4), 0.02, dtype=np.float32), np.zeros(2, dtype=np.float32), "tanh"),
        ]
        write_artifact(root, layers=layers)
        artifact = load_participant_artifact(root)
        observations = np.ones((2, 23), dtype=np.float32)
        first = artifact(observations)
        second = artifact(observations)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (2, 2))
        self.assertTrue(np.all(first <= 1.0))
        self.assertEqual(len(artifact.artifact_sha256), 64)

    def test_frozen_normalizer_and_affine_preprocessing(self) -> None:
        root = Path(self.temp.name) / "normalized"
        normalizer = RunningObservationNormalizer(23)
        normalizer.update(np.ones((2, 23), dtype=np.float32))
        normalizer.freeze()
        write_artifact(root, normalizer=normalizer, preprocessing={"kind": "contract_normalizer"})
        artifact = load_participant_artifact(root)
        before = artifact.normalizer.state_dict() if artifact.normalizer is not None else None
        artifact(np.zeros((1, 23), dtype=np.float32))
        self.assertEqual(before, artifact.normalizer.state_dict() if artifact.normalizer is not None else None)

        affine_root = Path(self.temp.name) / "affine"
        write_artifact(
            affine_root,
            preprocessing={
                "kind": "affine",
                "mean": [0.0] * 23,
                "scale": [1.0] * 23,
                "clip": [1.0] * 23,
            },
        )
        self.assertEqual(load_participant_artifact(affine_root).observation_size, 23)

    def test_loader_rejects_extra_files_and_hash_changes(self) -> None:
        root = Path(self.temp.name) / "bad"
        write_artifact(root)
        (root / "reward.py").write_text("raise RuntimeError('must never import')\n")
        with self.assertRaisesRegex(ValueError, "exactly"):
            load_participant_artifact(root)
        (root / "reward.py").unlink()
        np.savez(root / "weights.npz", dense_0_weights=np.zeros((4, 23), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_participant_artifact(root)

    def test_loader_rejects_symlink_root_directory(self) -> None:
        root = Path(self.temp.name) / "artifact"
        write_artifact(root)
        linked = Path(self.temp.name) / "linked-artifact"
        linked.symlink_to(root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "real directory"):
            load_participant_artifact(linked)

    def test_rejects_npz_header_with_oversized_shape_before_reading_arrays(self) -> None:
        root = Path(self.temp.name) / "oversized-shape"
        write_artifact(root)
        crafted = io.BytesIO()
        with zipfile.ZipFile(crafted, "w") as archive:
            archive.writestr("dense_0_weights.npy", _npy_header_only((10**9, 23)))
            archive.writestr("dense_0_bias.npy", _npy_header_only((10**9,)))
            archive.writestr("dense_1_weights.npy", _npy_header_only((2, 4)))
            archive.writestr("dense_1_bias.npy", _npy_header_only((2,)))
        replace_weights(root, crafted.getvalue())
        with mock.patch(
            "racing_event.model_artifact._read_npy_array",
            side_effect=AssertionError("weights must not be materialized"),
        ):
            with self.assertRaisesRegex(ValueError, "layer width is too large"):
                load_participant_artifact(root)

    def test_rejects_npz_entry_declaring_oversized_uncompressed_payload(self) -> None:
        root = Path(self.temp.name) / "declared-bomb"
        write_artifact(root)
        raw = bytearray((root / "weights.npz").read_bytes())
        _patch_zip_central_uncompressed_size(raw, "dense_0_weights.npy", 256 * 1024 * 1024)
        replace_weights(root, bytes(raw))
        with mock.patch(
            "zipfile.ZipFile.open",
            side_effect=AssertionError("compressed payload must not be decompressed"),
        ):
            with self.assertRaisesRegex(ValueError, "declared size is too large"):
                load_participant_artifact(root)

    def test_rejects_huge_or_mismatched_normalizer_sizes(self) -> None:
        root = Path(self.temp.name) / "normalizer-limits"
        write_artifact(root)
        base_contract = json.loads((root / "training_contract.json").read_text())
        for size in (10**12, 22):
            with self.subTest(size=size):
                contract = copy.deepcopy(base_contract)
                contract["trainer"]["normalizer"] = {"size": size}
                replace_contract(root, contract)
                with mock.patch(
                    "racing_event.observation.RunningObservationNormalizer.from_state_dict"
                ) as construct:
                    with self.assertRaisesRegex(ValueError, "normalizer size"):
                        load_participant_artifact(root)
                    with self.assertRaisesRegex(ValueError, "normalizer size"):
                        TrainingContract.load(root / "training_contract.json")
                    with self.assertRaisesRegex(ValueError, "normalizer size"):
                        TrainingContract.from_dict(contract)
                construct.assert_not_called()

    def test_normalizer_state_rejects_unbounded_size_and_vector_mismatch(self) -> None:
        for size in (0, 257, 10**12):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "normalizer size"):
                    RunningObservationNormalizer.from_state_dict({
                        "size": size,
                        "epsilon": 1e-8,
                        "clip": 10.0,
                        "count": 0,
                        "mean": [],
                        "m2": [],
                        "training": False,
                    })
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            RunningObservationNormalizer.from_state_dict({
                "size": 2,
                "epsilon": 1e-8,
                "clip": 10.0,
                "count": 0,
                "mean": [0.0, 0.0, 0.0],
                "m2": [0.0, 0.0],
                "training": False,
            })

    def test_weights_are_parsed_from_the_hash_verified_bytes(self) -> None:
        root = Path(self.temp.name) / "weights-toctou"
        write_artifact(root)
        weights_path = root / "weights.npz"
        original_read = model_artifact._read_bounded_file
        swapped = False

        def read_then_swap(path: Path, limit: int, name: str) -> bytes:
            nonlocal swapped
            raw = original_read(path, limit, name)
            if name == "weights.npz" and not swapped:
                # Replace the file after it was hashed: parsing must still use
                # the verified in-memory bytes, not this new content.
                swapped = True
                np.savez(weights_path, dense_0_weights=np.zeros((4, 23), dtype=np.float32))
            return raw

        with mock.patch("racing_event.model_artifact._read_bounded_file", side_effect=read_then_swap):
            artifact = load_participant_artifact(root)
        self.assertTrue(swapped)
        self.assertEqual(len(artifact.layers), 2)

    def test_holdout_evaluation_does_not_execute_reward(self) -> None:
        root = Path(self.temp.name) / "holdout"
        write_artifact(root)
        artifact = load_participant_artifact(root)
        env = VectorizedRacingEnv(FLOWING, CONFIG, reward=None, n_envs=1)
        with self.assertRaises(ValueError):
            validate_evaluation_contract(env, artifact.contract, artifact.normalizer)
        result = evaluate_participant_artifact(env, artifact, max_steps=2)
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(result.trajectory_hash), 64)


if __name__ == "__main__":
    unittest.main()
