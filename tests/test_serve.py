import json

import pytest
from fastapi.testclient import TestClient

from myproject.models import SimpleClassifier
from myproject.onnx_export import export_onnx
from myproject.serve import create_app


@pytest.fixture
def onnx_model(tmp_path):
    model = SimpleClassifier(in_features=8, num_classes=2, hidden_dim=8)
    model.eval()
    path = tmp_path / "model.onnx"
    export_onnx(model, path, in_features=8)
    return path


@pytest.mark.integration
def test_serve_health_and_predict(onnx_model) -> None:
    metadata_path = onnx_model.with_name("metadata.json")
    metadata_path.write_text(
        json.dumps({"model_version": "v-test"}),
        encoding="utf-8",
    )
    app = create_app(model_path=onnx_model)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["input_features"] == 8
    assert health.headers["X-Model-Version"] == "v-test"

    response = client.post("/predict", json={"features": [0.1] * 8})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {0, 1}
    assert len(body["probabilities"]) == 2
    assert sum(body["probabilities"]) == pytest.approx(1.0)
    assert response.headers["X-Model-Version"] == "v-test"


@pytest.mark.integration
def test_serve_feature_count_and_api_key(onnx_model) -> None:
    app = create_app(model_path=onnx_model, api_key="secret")
    client = TestClient(app)

    assert client.post("/predict", json={"features": [0.1] * 8}).status_code == 401
    assert (
        client.post(
            "/predict",
            json={"features": [0.1] * 3},
            headers={"X-API-Key": "secret"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/predict",
            json={"features": [0.1] * 8},
            headers={"X-API-Key": "secret"},
        ).status_code
        == 200
    )
