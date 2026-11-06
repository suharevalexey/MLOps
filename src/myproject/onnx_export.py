"""Export a trained classifier to ONNX and verify numerical equivalence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import mlflow
import mlflow.pytorch
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from myproject.config import load_params
from myproject.mlflow_utils import get_tracking_uri
from myproject.models import SimpleClassifier


def build_model(params: dict[str, Any]) -> SimpleClassifier:
    """Build an untrained classifier with the configured dimensions."""
    model_cfg = params["model"]
    return SimpleClassifier(
        in_features=int(model_cfg["in_features"]),
        num_classes=int(model_cfg["num_classes"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
    )


def load_checkpoint(model: nn.Module, checkpoint: str | Path) -> nn.Module:
    """Load a state dict and switch the model to evaluation mode."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(cast(dict[str, torch.Tensor], state))
    model.eval()
    return model


def load_mlflow_model(model_uri: str) -> nn.Module:
    """Load a PyTorch model from an MLflow run or Model Registry URI."""
    mlflow.set_tracking_uri(get_tracking_uri())
    loaded = cast(nn.Module, mlflow.pytorch.load_model(model_uri))
    loaded.eval()
    return loaded


def export_onnx(
    model: nn.Module,
    output_path: str | Path,
    in_features: int,
    opset_version: int = 18,
) -> Path:
    """Export an eval-mode model with a dynamic batch dimension."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, in_features)
    torch.onnx.export(
        model,
        (dummy_input,),
        str(destination),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,
    )
    onnx_model = onnx.load(str(destination))
    onnx.checker.check_model(onnx_model)
    return destination


def verify_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    in_features: int,
    batch_sizes: tuple[int, ...] = (1, 4, 32),
) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime outputs on deterministic inputs."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    maximum_error = 0.0
    torch.manual_seed(0)
    for batch_size in batch_sizes:
        sample = torch.randn(batch_size, in_features)
        with torch.no_grad():
            expected = model(sample).cpu().numpy()
        actual = session.run(None, {input_info.name: sample.numpy()})[0]
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(expected - actual))),
        )
    return {
        "max_abs_diff": maximum_error,
        "batch_sizes": list(batch_sizes),
        "input_name": input_info.name,
        "output_name": output_info.name,
        "input_shape": input_info.shape,
        "output_shape": output_info.shape,
    }


def _training_metadata(train_metrics_path: str | Path) -> dict[str, Any]:
    path = Path(train_metrics_path)
    if not path.exists():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return {
        "best_epoch": loaded.get("best_epoch"),
        "val_accuracy": loaded.get("best_val_accuracy"),
        "val_loss": loaded.get("best_val_loss"),
    }


def export_and_report(
    params: dict[str, Any],
    output_path: str | Path = "models/model.onnx",
    metadata_path: str | Path = "models/metadata.json",
    metrics_path: str | Path = "output/export_metrics.json",
    train_metrics_path: str | Path = "output/train_metrics.json",
    checkpoint: str | Path | None = "output/model.pt",
    model_uri: str | None = None,
    opset_version: int = 18,
) -> dict[str, Any]:
    """Export a model, verify it, and write metadata and metrics."""
    model_cfg = params["model"]
    in_features = int(model_cfg["in_features"])
    num_classes = int(model_cfg["num_classes"])
    hidden_dim = int(model_cfg["hidden_dim"])
    if model_uri is not None:
        model = load_mlflow_model(model_uri)
        source = "mlflow"
    else:
        model = load_checkpoint(build_model(params), checkpoint or "output/model.pt")
        source = "checkpoint"

    destination = export_onnx(model, output_path, in_features, opset_version)
    verification = verify_onnx(model, destination, in_features)
    metrics: dict[str, Any] = {
        **verification,
        "opset_version": opset_version,
        "onnx_size_bytes": destination.stat().st_size,
        "onnx_checker_passed": True,
        "in_features": in_features,
        "num_classes": num_classes,
        "hidden_dim": hidden_dim,
    }
    metadata: dict[str, Any] = {
        "model_name": "myproject-classifier",
        "model_class": "SimpleClassifier",
        "framework": "PyTorch",
        "in_features": in_features,
        "num_classes": num_classes,
        "hidden_dim": hidden_dim,
        "source": source,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "model_uri": model_uri,
        **verification,
        "opset_version": opset_version,
        "onnx_size_bytes": destination.stat().st_size,
        **_training_metadata(train_metrics_path),
    }

    metadata_destination = Path(metadata_path)
    metadata_destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_destination.write_text(
        json.dumps(metadata, indent=4) + "\n", encoding="utf-8"
    )
    metrics_destination = Path(metrics_path)
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.write_text(
        json.dumps(metrics, indent=4) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    """CLI entrypoint for ONNX export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="output/model.pt")
    parser.add_argument("--model-uri", default=None)
    parser.add_argument("--output", default="models/model.onnx")
    parser.add_argument("--metadata", default="models/metadata.json")
    parser.add_argument("--metrics", default="output/export_metrics.json")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    metadata = export_and_report(
        load_params(),
        output_path=args.output,
        metadata_path=args.metadata,
        metrics_path=args.metrics,
        checkpoint=args.checkpoint if args.model_uri is None else None,
        model_uri=args.model_uri,
        opset_version=args.opset,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
