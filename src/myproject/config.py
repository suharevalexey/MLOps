"""Configuration helpers for the DVC pipeline."""

from pathlib import Path
from typing import Any, cast

import yaml


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load and validate parameters from a YAML file."""
    params_path = Path(path)
    with params_path.open(encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"{params_path} must contain a YAML mapping")
    return cast(dict[str, Any], loaded)
