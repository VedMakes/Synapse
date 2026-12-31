"""Record what models see and answer, to keep the browser's copy identical.

Run this after an intended change to the observations, then update
``renderer/senses.js`` until ``tests/autopilot.test.cjs`` passes.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from racing_event.config import SimulationConfig
from racing_event.observation import observe
from racing_event.onnx_artifact import OPERATORS, validate_model
from racing_event.physics import CarState
from racing_event.track import TrackGeometry


ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = ROOT / "tests/fixtures/model_trace.json"
TRACK_PATH = ROOT / "tests/fixtures/tracks/synthetic_oval.json"
DRIVER_PATH = ROOT / "config/house_drivers/Mika.onnx"


def every_operator(size: int, rng: np.random.Generator) -> bytes:
    """Return a valid model that uses each allowed operator."""

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def table(name: str, *shape: int, kind: Any = np.float32) -> Any:
        return numpy_helper.from_array(rng.uniform(-0.5, 0.5, shape).astype(kind), name)

    node = helper.make_node
    nodes = [
        node("Sub", ["observations", "mean"], ["a"]),
        node("Div", ["a", "spread"], ["b"]),
        node("Clip", ["b", "low", ""], ["c"]),
        node("Cast", ["c"], ["d"], to=TensorProto.DOUBLE),
        node("MatMul", ["d", "first"], ["e"]),
        node("Cast", ["e"], ["f"], to=TensorProto.FLOAT),
        node("Relu", ["f"], ["g"]),
        node("Sigmoid", ["f"], ["h"]),
        node("Mul", ["g", "h"], ["i"]),
        node("Elu", ["i"], ["curved"], alpha=0.7),
        node("Min", ["curved", "f", "one"], ["j"]),
        node("Max", ["j", "bias"], ["k"]),
        node("Identity", ["k"], ["l"]),
        node("Add", ["l", "bias"], ["m"]),
        node("Gemm", ["m", "last", "end"], ["n"], alpha=1.5, beta=0.5, transB=1),
        node("Tanh", ["n"], ["actions"]),
    ]
    assert {item.op_type for item in nodes} == OPERATORS
    weights = [
        table("mean", size), numpy_helper.from_array(np.full(size, 0.4, np.float32), "spread"),
        numpy_helper.from_array(np.float32(-1.0), "low"), table("first", size, 8, kind=np.float64),
        numpy_helper.from_array(np.float32(1.0), "one"), table("bias", 8), table("last", 2, 8), table("end", 2),
    ]
    graph = helper.make_graph(
        nodes, "every_operator",
        [helper.make_tensor_value_info("observations", TensorProto.FLOAT, [1, size])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2])],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    return model.SerializeToString()


def answers(model: bytes, observations: np.ndarray) -> list[list[float]]:
    import onnxruntime as ort

    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return [session.run(["actions"], {"observations": row[None]})[0][0].tolist() for row in observations]


def record() -> dict[str, Any]:
    rng = np.random.default_rng(11)
    config = SimulationConfig()
    track = TrackGeometry.from_file(TRACK_PATH)
    states = []
    for point in track.centerline[rng.integers(0, len(track.centerline), 60)]:
        x, y = point + rng.uniform(-9.0, 9.0, 2)
        steering, pedal = rng.uniform(-1.0, 1.0, 2)
        states.append(CarState(
            x=x, y=y, heading=rng.uniform(-np.pi, np.pi), speed=rng.uniform(0.0, 85.0),
            lateral_velocity=rng.uniform(-9.0, 9.0), yaw_rate=rng.uniform(-6.0, 6.0),
            steering_angle=rng.uniform(-0.55, 0.55),
            previous_steering_command=steering, previous_longitudinal_command=pedal,
        ))
    observations = np.stack([observe(track, config, state, track.project((state.x, state.y))) for state in states])
    size = observations.shape[1]
    broad = every_operator(size, rng)
    validate_model(broad, size)
    return {
        "states": [asdict(state) for state in states],
        "observations": observations.tolist(),
        "driver": answers(DRIVER_PATH.read_bytes(), observations),
        "every_operator": {"model": base64.b64encode(broad).decode("ascii"), "actions": answers(broad, observations)},
    }


if __name__ == "__main__":
    TRACE_PATH.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    print(f"wrote {TRACE_PATH.relative_to(ROOT)}")
