"""Evaluate a trained classifier on the held-out test split."""

import json
from pathlib import Path
from typing import Any, cast

import torch

from myproject.config import load_params
from myproject.data import load_csv, make_loader
from myproject.models import SimpleClassifier
from myproject.trainer import Trainer


def evaluate_checkpoint(
    params: dict[str, Any],
    checkpoint: str | Path = "output/model.pt",
    output_path: str | Path = "output/test_metrics.json",
) -> dict[str, float]:
    """Load a checkpoint and compute loss and accuracy on the test split."""
    data = params["data"]
    model_cfg = params["model"]
    train_cfg = params["train"]
    model = SimpleClassifier(
        in_features=int(model_cfg["in_features"]),
        num_classes=int(model_cfg["num_classes"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(cast(dict[str, torch.Tensor], state))

    test_x, test_y = load_csv(data["test_path"])
    loader = make_loader(
        test_x,
        test_y,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
    )
    raw_metrics = Trainer(model=model, lr=0.0).evaluate(loader)
    metrics = {
        "test_loss": raw_metrics["loss"],
        "test_accuracy": raw_metrics["accuracy"],
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=4) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    """Evaluate the default checkpoint and print the metrics."""
    metrics = evaluate_checkpoint(load_params())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
