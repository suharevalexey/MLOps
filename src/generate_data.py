"""Generate deterministic synthetic classification data for the DVC pipeline."""

import csv
import random
from pathlib import Path

from myproject.config import load_params


def main() -> None:
    """Generate raw CSV data from the parameters file."""
    data = load_params()["data"]
    seed = int(data["seed"])
    num_samples = int(data["num_samples"])
    features = int(data["features"])
    raw_path = Path(data["raw_path"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    header = [f"feature{index + 1}" for index in range(features)] + ["target"]
    with raw_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for _ in range(num_samples):
            values = [round(rng.uniform(0, 10), 2) for _ in range(features)]
            target = int(sum(values) > 5.0 * features)
            writer.writerow([*values, target])

    print(f"Raw data generated: {num_samples} samples -> {raw_path}")


if __name__ == "__main__":
    main()
