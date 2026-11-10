"""Minimal Flask application for the Docker Basics homework."""

import os
from datetime import UTC, datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request

app = Flask(__name__)
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))


@app.get("/")
def index() -> Response:
    """Return a simple greeting and the container hostname."""
    return jsonify(
        {
            "message": "Hello from Flask in Docker",
            "hostname": os.getenv("HOSTNAME", "unknown"),
        }
    )


@app.get("/health")
def health() -> Response:
    """Return a healthcheck response."""
    return jsonify({"status": "ok"})


@app.post("/echo")
def echo() -> Response:
    """Echo the received JSON payload."""
    payload = request.get_json(silent=True)
    return jsonify({"received": payload})


@app.post("/write")
def write() -> Response:
    """Append a timestamped record to the file stored in DATA_DIR."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(UTC).isoformat()} {request.get_json(silent=True)}"
    log_path = DATA_DIR / "visits.log"
    with log_path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    return jsonify({"saved_to": str(log_path), "line": line})


@app.get("/read")
def read() -> Response:
    """Return the lines previously written to DATA_DIR."""
    log_path = DATA_DIR / "visits.log"
    lines = (
        log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    )
    return jsonify({"lines": lines})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
