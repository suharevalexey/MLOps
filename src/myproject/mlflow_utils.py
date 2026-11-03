"""MLflow helpers shared by the pipeline stages."""

import hashlib
import os
import subprocess
import sys
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"


def configure_console_encoding() -> None:
    """Use UTF-8 for console streams on Windows so MLflow emoji output works."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def get_tracking_uri() -> str:
    """Return the configured MLflow tracking URI."""
    return os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def mlflow_available(uri: str | None = None) -> bool:
    """Check whether an HTTP tracking server responds to its health endpoint."""
    tracking_uri = uri or get_tracking_uri()
    if not tracking_uri.startswith(("http://", "https://")):
        return True
    try:
        with urllib.request.urlopen(
            tracking_uri.rstrip("/") + "/health", timeout=2
        ) as response:
            return response.getcode() == 200
    except Exception:
        return False


def configure_mlflow(experiment_name: str) -> None:
    """Point the client at the configured tracking server and experiment."""
    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(experiment_name)


@contextmanager
def mlflow_run(
    enabled: bool,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    tags: dict[str, str],
) -> Generator[Any, None, None]:
    """Open an MLflow run when logging is enabled and the server is reachable."""
    configure_console_encoding()
    if not enabled:
        yield None
        return
    if not mlflow_available():
        print("MLflow server is unavailable; training metrics are not logged.")
        yield None
        return

    configure_mlflow(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        yield run


def git_commit() -> str:
    """Return the current Git commit, or 'unknown' outside a repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def file_md5(path: str | Path) -> str:
    """Return the MD5 hex digest of a file."""
    digest = hashlib.md5()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()
