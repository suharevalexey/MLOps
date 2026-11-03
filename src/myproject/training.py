"""DVC training stage with optional MLflow experiment logging."""

import copy
import json
from pathlib import Path
from typing import Any, cast

import mlflow
import mlflow.pytorch
import torch

from myproject.config import load_params
from myproject.data import load_csv, make_loader
from myproject.mlflow_utils import file_md5, git_commit, mlflow_run
from myproject.models import SimpleClassifier
from myproject.trainer import Trainer


def _train_loss(history: list[dict[str, float]] | dict[str, float]) -> float:
    if isinstance(history, dict):
        return history["loss"]
    return history[0]["loss"]


def train_and_save(
    params: dict[str, Any],
    output_dir: str | Path = "output",
    log_to_mlflow: bool | None = None,
) -> dict[str, Any]:
    """Train on CSV splits, keep the best validation checkpoint, and save metrics."""
    data = params["data"]
    model_cfg = params["model"]
    train_cfg = params["train"]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_x, train_y = load_csv(data["train_path"])
    val_x, val_y = load_csv(data["val_path"])
    in_features = int(model_cfg["in_features"])
    if train_x.shape[1] != in_features:
        raise ValueError(f"Expected {in_features} features, got {train_x.shape[1]}")

    num_classes = int(model_cfg["num_classes"])
    hidden_dim = int(model_cfg["hidden_dim"])
    lr = float(train_cfg["lr"])
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    seed = int(train_cfg["seed"])
    torch.manual_seed(seed)

    generator = torch.Generator().manual_seed(seed)
    train_loader = make_loader(
        train_x, train_y, batch_size, shuffle=True, generator=generator
    )
    val_loader = make_loader(val_x, val_y, batch_size, shuffle=False)
    model = SimpleClassifier(
        in_features=in_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
    )
    trainer = Trainer(model=model, lr=lr)

    should_log = (
        bool(train_cfg.get("log_mlflow", True))
        if log_to_mlflow is None
        else log_to_mlflow
    )
    experiment_name = str(train_cfg.get("experiment_name", "myproject-dvc"))
    run_name = str(train_cfg.get("run_name", "dvc-training"))
    run_name = f"{run_name}-lr{lr}-ep{epochs}-h{hidden_dim}"
    mlflow_params = {
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "seed": seed,
        "in_features": in_features,
        "num_classes": num_classes,
        "train_samples": int(train_x.shape[0]),
        "val_samples": int(val_x.shape[0]),
    }
    tags = {
        "model_type": "SimpleClassifier",
        "framework": "PyTorch",
        "task": "classification",
        "git_commit": git_commit(),
        "train_data_md5": file_md5(data["train_path"]),
        "val_data_md5": file_md5(data["val_path"]),
    }

    best_state: dict[str, torch.Tensor] | None = None
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []

    with mlflow_run(
        enabled=should_log,
        experiment_name=experiment_name,
        run_name=run_name,
        params=mlflow_params,
        tags=tags,
    ) as active_run:
        for epoch in range(epochs):
            fit_history = trainer.fit(train_loader, epochs=1)
            train_loss = _train_loss(fit_history)
            val_metrics = trainer.evaluate(val_loader)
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
            if val_accuracy > best_val_accuracy or (
                val_accuracy == best_val_accuracy and val_loss < best_val_loss
            ):
                best_state = copy.deepcopy(model.state_dict())
                best_val_accuracy = val_accuracy
                best_val_loss = val_loss
                best_epoch = epoch + 1

            if active_run is not None:
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
                mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)
            print(
                f"[{run_name}] epoch {epoch + 1}/{epochs} "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)

        metrics = {
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_accuracy,
            "best_val_loss": best_val_loss,
            "final_train_loss": history[-1]["train_loss"],
            "final_val_accuracy": history[-1]["val_accuracy"],
            "final_val_loss": history[-1]["val_loss"],
            "epochs": epochs,
        }
        torch.save(model.state_dict(), output_path / "model.pt")
        (output_path / "train_metrics.json").write_text(
            json.dumps(metrics, indent=4) + "\n", encoding="utf-8"
        )
        (output_path / "history.json").write_text(
            json.dumps(history, indent=4) + "\n", encoding="utf-8"
        )

        if active_run is not None:
            mlflow.log_metric("best_val_accuracy", best_val_accuracy)
            mlflow.log_metric("best_val_loss", best_val_loss)
            mlflow.log_metric("best_epoch", best_epoch)
            mlflow.log_artifact(
                str(output_path / "model.pt"), artifact_path="checkpoints"
            )
            mlflow.log_artifact(
                str(output_path / "train_metrics.json"), artifact_path="metrics"
            )
            mlflow.log_artifact(
                str(output_path / "history.json"), artifact_path="metrics"
            )
            mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")

    return cast(dict[str, Any], metrics)


def main() -> None:
    """Run training with the repository parameters."""
    params = load_params()
    metrics = train_and_save(params)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
