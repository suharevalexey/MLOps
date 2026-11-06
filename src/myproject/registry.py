"""Register the best finished training runs in the MLflow Model Registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from myproject.config import load_params
from myproject.mlflow_utils import (
    configure_console_encoding,
    get_tracking_uri,
    mlflow_available,
)

DEFAULT_MODEL_NAME = "myproject-classifier"


def _metric(run: Any, name: str, default: float) -> float:
    return float(run.data.metrics.get(name, default))


def _signature(run: Any) -> tuple[str, ...]:
    """Identify a training configuration to avoid duplicate model versions."""
    params = run.data.params
    tags = run.data.tags
    return (
        str(params.get("learning_rate")),
        str(params.get("epochs")),
        str(params.get("hidden_dim")),
        str(params.get("batch_size")),
        str(params.get("seed")),
        str(tags.get("train_data_md5", "")),
        str(tags.get("val_data_md5", "")),
    )


def select_best_runs(runs: list[Any], top_n: int = 2) -> list[Any]:
    """Sort finished runs by validation quality, keeping distinct configurations."""
    finished = [
        run
        for run in runs
        if run.info.status == "FINISHED" and "best_val_accuracy" in run.data.metrics
    ]
    ordered = sorted(
        finished,
        key=lambda run: (
            _metric(run, "best_val_accuracy", -1.0),
            -_metric(run, "best_val_loss", float("inf")),
        ),
        reverse=True,
    )
    selected: list[Any] = []
    seen: set[tuple[str, ...]] = set()
    for run in ordered:
        signature = _signature(run)
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(run)
        if len(selected) >= top_n:
            break
    return selected


def _register_run(
    client: MlflowClient,
    run: Any,
    model_name: str,
) -> Any:
    existing = {
        str(version.run_id): version
        for version in client.search_model_versions(f"name='{model_name}'")
    }
    run_id = str(run.info.run_id)
    version = existing.get(run_id)
    if version is None:
        model_uri = f"runs:/{run_id}/model"
        outputs = getattr(run, "outputs", None)
        model_outputs = getattr(outputs, "model_outputs", None) if outputs else None
        if model_outputs:
            model_uri = f"models:/{model_outputs[0].model_id}"
        version = mlflow.register_model(
            model_uri,
            name=model_name,
        )

    version_id = str(version.version)
    tags = run.data.tags
    client.set_model_version_tag(model_name, version_id, "source_run_id", run_id)
    client.set_model_version_tag(
        model_name,
        version_id,
        "git_commit",
        str(tags.get("git_commit", "unknown")),
    )
    client.set_model_version_tag(
        model_name,
        version_id,
        "val_accuracy",
        f"{_metric(run, 'best_val_accuracy', 0.0):.4f}",
    )
    client.set_model_version_tag(
        model_name,
        version_id,
        "val_loss",
        f"{_metric(run, 'best_val_loss', 0.0):.6f}",
    )
    client.set_model_version_tag(
        model_name,
        version_id,
        "train_data_md5",
        str(tags.get("train_data_md5", "unknown")),
    )
    client.set_model_version_tag(
        model_name,
        version_id,
        "val_data_md5",
        str(tags.get("val_data_md5", "unknown")),
    )
    client.update_model_version(
        model_name,
        version_id,
        description=(
            f"Run {run.info.run_name}: "
            f"val_accuracy={_metric(run, 'best_val_accuracy', 0.0):.4f}, "
            f"val_loss={_metric(run, 'best_val_loss', 0.0):.6f}"
        ),
    )
    return version


def register_best_models(
    experiment_name: str,
    model_name: str = DEFAULT_MODEL_NAME,
    top_n: int = 2,
    tracking_uri: str | None = None,
    output_path: str | Path = "output/registry.json",
) -> dict[str, Any]:
    """Register top runs, assign aliases, and write a local report."""
    if not mlflow_available(tracking_uri):
        raise RuntimeError(
            "MLflow tracking server is unavailable. Start it before registration."
        )
    mlflow.set_tracking_uri(tracking_uri or get_tracking_uri())
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment '{experiment_name}' was not found")

    runs = client.search_runs([experiment.experiment_id], max_results=1000)
    candidates = select_best_runs(runs, top_n=10)
    selected: list[Any] = []
    for run in candidates:
        if client.list_artifacts(run.info.run_id, "model"):
            selected.append(run)
        if len(selected) >= top_n:
            break
    if len(selected) < top_n:
        raise RuntimeError(
            f"Need {top_n} finished runs with a model artifact, found {len(selected)}"
        )

    versions = [_register_run(client, run, model_name) for run in selected]
    aliases = ["champion", "challenger"]
    for version, alias in zip(versions, aliases, strict=True):
        client.set_registered_model_alias(model_name, alias, str(version.version))
    client.set_registered_model_tag(model_name, "framework", "PyTorch")
    client.set_registered_model_tag(model_name, "task", "classification")
    client.set_registered_model_tag(model_name, "owner", "suharevalexey")

    report = {
        "tracking_uri": mlflow.get_tracking_uri(),
        "experiment_name": experiment_name,
        "model_name": model_name,
        "versions": [
            {
                "version": str(version.version),
                "run_id": str(run.info.run_id),
                "run_name": run.info.run_name,
                "alias": alias,
                "val_accuracy": run.data.metrics.get("best_val_accuracy"),
                "val_loss": run.data.metrics.get("best_val_loss"),
            }
            for version, run, alias in zip(versions, selected, aliases, strict=True)
        ],
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=4) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """CLI entrypoint for registering the best runs."""
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--top-n", type=int, default=2)
    args = parser.parse_args()
    experiment_name = args.experiment or str(load_params()["train"]["experiment_name"])
    report = register_best_models(
        experiment_name=experiment_name,
        model_name=args.model_name,
        top_n=args.top_n,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
