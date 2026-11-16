"""Self-contained training and ONNX export entrypoint for Docker containers."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, cast

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from myproject.dataset import SyntheticDataset
from myproject.mlflow_utils import git_commit, mlflow_run
from myproject.models import SimpleClassifier
from myproject.onnx_export import export_onnx, verify_onnx


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(x)
        count += len(x)
    return total_loss / max(count, 1)


def _evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            output = model(x)
            loss = criterion(output, y)
            total_loss += float(loss.item()) * len(x)
            correct += int((output.argmax(dim=1) == y).sum().item())
            count += len(x)
    return {
        "loss": total_loss / max(count, 1),
        "accuracy": correct / max(count, 1),
    }


def train_and_export(
    output_dir: str | Path,
    *,
    epochs: int = 20,
    lr: float = 0.01,
    batch_size: int = 32,
    hidden_dim: int = 32,
    in_features: int = 8,
    num_classes: int = 2,
    num_samples: int = 400,
    seed: int = 42,
    device: str = "auto",
    model_version: str = "local",
    log_mlflow: bool | None = None,
    experiment_name: str = "myproject-docker",
) -> dict[str, Any]:
    """Train a classifier, save a checkpoint, and export a verified ONNX model."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if device == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)
    torch.manual_seed(seed)

    dataset = SyntheticDataset(
        num_samples=num_samples,
        in_features=in_features,
        num_classes=num_classes,
    )
    tensors = TensorDataset(dataset.x, dataset.y)
    train_size = max(1, int(0.8 * len(tensors)))
    val_size = len(tensors) - train_size
    if val_size < 1:
        raise ValueError("Need at least two samples to create a validation split")
    train_dataset, val_dataset = random_split(
        tensors,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = cast(
        DataLoader[tuple[torch.Tensor, torch.Tensor]],
        DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        ),
    )
    val_loader = cast(
        DataLoader[tuple[torch.Tensor, torch.Tensor]],
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
    )

    model = SimpleClassifier(
        in_features=in_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
    ).to(resolved_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    should_log = (
        bool(os.getenv("MLFLOW_TRACKING_URI")) if log_mlflow is None else log_mlflow
    )
    run_name = f"docker-train-lr{lr}-ep{epochs}-h{hidden_dim}"
    params = {
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "in_features": in_features,
        "num_classes": num_classes,
        "num_samples": num_samples,
        "seed": seed,
        "device": str(resolved_device),
    }
    best_state: dict[str, torch.Tensor] | None = None
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []

    with mlflow_run(
        enabled=should_log,
        experiment_name=experiment_name,
        run_name=run_name,
        params=params,
        tags={
            "container": "train",
            "model_type": "SimpleClassifier",
            "framework": "PyTorch",
            "git_commit": git_commit(),
        },
    ) as active_run:
        for epoch in range(epochs):
            train_loss = _train_epoch(
                model, train_loader, optimizer, criterion, resolved_device
            )
            val_metrics = _evaluate(model, val_loader, criterion, resolved_device)
            val_loss = val_metrics["loss"]
            val_accuracy = val_metrics["accuracy"]
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                }
            )
            if val_accuracy > best_accuracy or (
                val_accuracy == best_accuracy and val_loss < best_loss
            ):
                best_state = copy.deepcopy(model.state_dict())
                best_accuracy = val_accuracy
                best_loss = val_loss
                best_epoch = epoch + 1
            if active_run is not None:
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
                mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)
            print(
                f"epoch {epoch + 1}/{epochs} "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)
        model.to("cpu")
        model.eval()
        checkpoint_path = destination / "model.pt"
        torch.save(model.state_dict(), checkpoint_path)
        onnx_path = destination / "model.onnx"
        export_onnx(model, onnx_path, in_features, opset_version=18)
        verification = verify_onnx(model, onnx_path, in_features)
        metrics = {
            "best_epoch": best_epoch,
            "best_val_accuracy": best_accuracy,
            "best_val_loss": best_loss,
            "epochs": epochs,
            "history": history,
        }
        metadata: dict[str, Any] = {
            "model_name": "myproject-classifier",
            "model_class": "SimpleClassifier",
            "framework": "PyTorch",
            "model_version": model_version,
            "in_features": in_features,
            "num_classes": num_classes,
            "hidden_dim": hidden_dim,
            "learning_rate": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "device": str(resolved_device),
            "best_epoch": best_epoch,
            "val_accuracy": best_accuracy,
            "val_loss": best_loss,
            "source": "container_train",
            **verification,
            "opset_version": 18,
            "onnx_size_bytes": onnx_path.stat().st_size,
        }
        metadata_path = destination / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=4) + "\n", encoding="utf-8"
        )
        metrics_path = destination / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=4) + "\n", encoding="utf-8")
        if active_run is not None:
            mlflow.log_metric("best_val_accuracy", best_accuracy)
            mlflow.log_metric("best_val_loss", best_loss)
            mlflow.log_metric("best_epoch", best_epoch)
            mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
            mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
            mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
            mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")

    return metadata


def main() -> None:
    """CLI entrypoint for container training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="/models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--in-features", type=int, default=8)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--num-samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--model-version",
        default=os.getenv("MODEL_VERSION", "local"),
    )
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--experiment-name",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", "myproject-docker"),
    )
    args = parser.parse_args()
    metadata = train_and_export(
        args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        in_features=args.in_features,
        num_classes=args.num_classes,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
        model_version=args.model_version,
        log_mlflow=False if args.no_mlflow else None,
        experiment_name=args.experiment_name,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
