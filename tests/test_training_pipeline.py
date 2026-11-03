from pathlib import Path
from typing import Any

import pytest

from myproject.evaluate import evaluate_checkpoint
from myproject.profile import profile_training
from myproject.training import train_and_save


def _write_split(path: Path, rows: list[str]) -> None:
    path.write_text(
        "feature1,feature2,target\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )


def _pipeline_params(tmp_path: Path) -> dict[str, Any]:
    train_path = tmp_path / "train.csv"
    val_path = tmp_path / "val.csv"
    test_path = tmp_path / "test.csv"
    rows = [
        f"{value:.2f},{(value * 1.7) % 10:.2f},{int(value > 5)}"
        for value in range(1, 31)
    ]
    _write_split(train_path, rows[:20])
    _write_split(val_path, rows[20:26])
    _write_split(test_path, rows[26:])
    return {
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
        },
        "model": {"in_features": 2, "num_classes": 2, "hidden_dim": 8},
        "train": {
            "lr": 0.01,
            "epochs": 2,
            "batch_size": 8,
            "seed": 42,
            "log_mlflow": False,
        },
        "profile": {"warmup_steps": 0, "active_steps": 1, "debug": False},
    }


@pytest.mark.integration
def test_train_save_and_evaluate_checkpoint(tmp_path) -> None:
    params = _pipeline_params(tmp_path)
    output_dir = tmp_path / "output"

    metrics = train_and_save(params, output_dir=output_dir, log_to_mlflow=False)

    assert (output_dir / "model.pt").exists()
    assert (output_dir / "train_metrics.json").exists()
    assert (output_dir / "history.json").exists()
    assert metrics["best_epoch"] in {1, 2}
    assert 0.0 <= metrics["best_val_accuracy"] <= 1.0

    test_metrics = evaluate_checkpoint(
        params,
        checkpoint=output_dir / "model.pt",
        output_path=output_dir / "test_metrics.json",
    )
    assert set(test_metrics) == {"test_loss", "test_accuracy"}
    assert 0.0 <= test_metrics["test_accuracy"] <= 1.0


@pytest.mark.integration
def test_profile_training_writes_trace_and_summary(tmp_path) -> None:
    params = _pipeline_params(tmp_path)
    output_dir = tmp_path / "output"
    train_and_save(params, output_dir=output_dir, log_to_mlflow=False)

    summary = profile_training(
        params,
        checkpoint=output_dir / "model.pt",
        output_dir=tmp_path / "profile",
    )

    assert (tmp_path / "profile" / "trace.json").exists()
    assert (tmp_path / "profile" / "summary.json").exists()
    assert summary["active_steps"] == 1
    assert summary["device"] == "cpu"
    assert summary["non_finite_gradients"] is False
