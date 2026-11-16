import pytest

from myproject.container_train import train_and_export


@pytest.mark.integration
def test_container_train_exports_model_and_metadata(tmp_path) -> None:
    metadata = train_and_export(
        tmp_path,
        epochs=1,
        batch_size=8,
        hidden_dim=8,
        num_samples=32,
        log_mlflow=False,
        model_version="test-version",
    )

    assert (tmp_path / "model.onnx").exists()
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "metadata.json").exists()
    assert (tmp_path / "metrics.json").exists()
    assert metadata["model_version"] == "test-version"
    assert metadata["in_features"] == 8
    assert metadata["max_abs_diff"] < 1e-5
