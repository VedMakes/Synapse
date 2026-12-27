"""Export a Torch participant actor to the validated ONNX profile v1.

This lives in the packaged ``racing_event`` namespace so installed SDK users
can export submissions without the repository's ``tools`` directory. Torch and
ONNX are imported lazily: importing this module only needs NumPy.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile

from .onnx_artifact import FORMAT, load_onnx_artifact
from .trajectory import engine_code_hash


def _normalizer_values(normalizer):
    if normalizer is None:
        return None
    return normalizer.mean, normalizer.std, normalizer.clip


def write_onnx_package(model: bytes, contract, output: Path, *, source_kind: str = "synapse") -> Path:
    """Package an ONNX graph for the current engine, validate it, then publish it as ``output``."""
    if output.exists() or output.is_symlink():
        raise ValueError("ONNX output must be a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".onnx-", dir=output.parent))
    try:
        (temporary / "model.onnx").write_bytes(model)
        contract.save(temporary / "training_contract.json")
        manifest = {
            "format": FORMAT,
            "format_version": 1,
            "profile": "static_vector_cpu_opset17_v1",
            "environment_code_hash": engine_code_hash(),
            "source_kind": source_kind,
        }
        for name, key in (("model.onnx", "model_sha256"), ("training_contract.json", "training_contract_sha256")):
            manifest[key] = hashlib.sha256((temporary / name).read_bytes()).hexdigest()
        (temporary / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        load_onnx_artifact(temporary)
        os.rename(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return output


def export_torch_policy(policy, contract, normalizer, output: Path, *, source_kind: str = "synapse") -> Path:
    """Export a participant actor using the pinned generic Torch path."""
    import torch
    from torch import nn
    import onnx

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = policy.actor
            values = _normalizer_values(normalizer)
            self.register_buffer("mean", None if values is None else torch.as_tensor(values[0], dtype=torch.float64))
            self.register_buffer("scale", None if values is None else torch.as_tensor(values[1], dtype=torch.float64))
            self.register_buffer("clip", None if values is None else torch.as_tensor(values[2], dtype=torch.float64))

        def forward(self, observations):
            values = observations
            if self.mean is not None:
                values = values.to(torch.float64)
                values = (values - self.mean) / self.scale
                values = torch.maximum(torch.minimum(values, self.clip), -self.clip).to(torch.float32)
            return torch.tanh(self.actor(values))

    wrapper = Wrapper().eval()
    buffer = io.BytesIO()
    torch.onnx.export(
        wrapper,
        (torch.zeros((1, contract.observation.size), dtype=torch.float32),),
        buffer,
        input_names=["observations"],
        output_names=["actions"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    model = onnx.load_from_string(buffer.getvalue())
    # Torch may emit Constant nodes for scalar arithmetic. Convert the
    # safe tensor form into initializers before the strict profile check.
    retained = []
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.attribute) == 1 and node.attribute[0].name == "value":
            tensor = node.attribute[0].t
            tensor.name = node.output[0]
            model.graph.initializer.append(tensor)
        else:
            retained.append(node)
    del model.graph.node[:]
    model.graph.node.extend(retained)
    model.ir_version = 10
    del model.metadata_props[:]
    return write_onnx_package(model.SerializeToString(), contract, output, source_kind=source_kind)
