from pathlib import Path
from typing import Any

import pytest

from myproject.onnx_export import export_and_report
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
        for value in range(1, 21)
    ]
    _write_split(train_path, rows[:12])
    _write_split(val_path, rows[12:16])
    _write_split(test_path, rows[16:])
    return {
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
        },
        "model": {"in_features": 2, "num_classes": 2, "hidden_dim": 8},
        "train": {
            "lr": 0.01,
            "epochs": 1,
            "batch_size": 8,
            "seed": 42,
            "log_mlflow": False,
        },
        "profile": {"warmup_steps": 0, "active_steps": 1, "debug": False},
    }


@pytest.mark.integration
def test_onnx_export_verification(tmp_path) -> None:
    params = _pipeline_params(tmp_path)
    training_dir = tmp_path / "training"
    train_and_save(params, output_dir=training_dir, log_to_mlflow=False)

    metadata = export_and_report(
        params,
        output_path=tmp_path / "model.onnx",
        metadata_path=tmp_path / "metadata.json",
        metrics_path=tmp_path / "export_metrics.json",
        train_metrics_path=training_dir / "train_metrics.json",
        checkpoint=training_dir / "model.pt",
    )

    assert (tmp_path / "model.onnx").exists()
    assert (tmp_path / "metadata.json").exists()
    assert metadata["opset_version"] == 18
    assert metadata["max_abs_diff"] < 1e-5
    assert metadata["onnx_size_bytes"] > 0
    assert metadata["in_features"] == 2
