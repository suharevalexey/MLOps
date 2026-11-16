"""FastAPI inference service that loads the exported ONNX model."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel


class PredictRequest(BaseModel):
    """Request body with one flat feature vector."""

    features: list[float]


def _load_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def create_app(
    model_path: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Create the FastAPI application and load the ONNX session when possible."""
    resolved_model_path = Path(
        model_path or os.getenv("MODEL_PATH", "/models/model.onnx")
    )
    resolved_api_key = api_key if api_key is not None else os.getenv("API_KEY")
    metadata_path = Path(
        os.getenv(
            "MODEL_METADATA_PATH",
            str(resolved_model_path.with_name("metadata.json")),
        )
    )
    metadata = _load_metadata(metadata_path)
    model_version = os.getenv("MODEL_VERSION") or str(
        metadata.get("model_version", "unknown")
    )
    session: ort.InferenceSession | None = None
    load_error: str | None = None
    expected_features: int | None = None

    if resolved_model_path.exists():
        try:
            session = ort.InferenceSession(
                str(resolved_model_path),
                providers=["CPUExecutionProvider"],
            )
            input_shape = session.get_inputs()[0].shape
            if len(input_shape) > 1 and isinstance(input_shape[1], int):
                expected_features = int(input_shape[1])
        except Exception as exc:
            load_error = str(exc)
    else:
        load_error = f"Model file not found: {resolved_model_path}"

    app = FastAPI(title="myproject inference API", version="1.0.0")

    def check_api_key(x_api_key: str | None) -> None:
        if resolved_api_key and x_api_key != resolved_api_key:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key",
            )

    @app.get("/health")
    def health(response: Response) -> dict[str, Any]:
        response.headers["X-Model-Version"] = model_version
        if session is None:
            raise HTTPException(
                status_code=503,
                detail=load_error or "Model is not loaded",
            )
        return {
            "status": "ok",
            "model_path": str(resolved_model_path),
            "model_version": model_version,
            "input_features": expected_features,
        }

    @app.post("/predict")
    def predict(
        request: PredictRequest,
        response: Response,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        check_api_key(x_api_key)
        response.headers["X-Model-Version"] = model_version
        if session is None:
            raise HTTPException(
                status_code=503,
                detail=load_error or "Model is not loaded",
            )
        if expected_features is not None and len(request.features) != expected_features:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Expected {expected_features} features, "
                    f"got {len(request.features)}"
                ),
            )
        input_info = session.get_inputs()[0]
        input_array = np.asarray([request.features], dtype=np.float32)
        outputs = cast(
            list[np.ndarray],
            session.run(None, {input_info.name: input_array}),
        )
        logits = outputs[0][0]
        probabilities = _softmax(np.asarray(logits, dtype=np.float64))
        return {
            "prediction": int(np.argmax(probabilities)),
            "probabilities": probabilities.tolist(),
            "model_version": model_version,
        }

    return app


app = create_app()
