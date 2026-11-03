"""Split generated raw data into train, validation, and test CSV files."""

import csv
import random
from pathlib import Path

from myproject.config import load_params


def _write_split(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    """Create reproducible train/validation/test splits and summary metrics."""
    data = load_params()["data"]
    raw_path = Path(data["raw_path"])
    with raw_path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        rows = [row for row in reader if row]

    if header is None or not rows:
        raise ValueError(f"{raw_path} must contain a header and at least one row")

    random.Random(int(data["split_seed"])).shuffle(rows)
    total = len(rows)
    test_count = max(1, round(total * float(data["test_size"])))
    val_count = max(1, round(total * float(data["val_size"])))
    while test_count + val_count >= total:
        test_count = max(1, test_count - 1)
        val_count = max(1, val_count - 1)

    test_rows = rows[:test_count]
    val_rows = rows[test_count : test_count + val_count]
    train_rows = rows[test_count + val_count :]

    _write_split(Path(data["train_path"]), header, train_rows)
    _write_split(Path(data["val_path"]), header, val_rows)
    _write_split(Path(data["test_path"]), header, test_rows)

    metrics_path = Path("output/metrics.txt")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        "\n".join(
            [
                f"sample_count: {total}",
                f"train_count: {len(train_rows)}",
                f"val_count: {len(val_rows)}",
                f"test_count: {len(test_rows)}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"Data split: train={len(train_rows)}, "
        f"val={len(val_rows)}, test={len(test_rows)}"
    )


if __name__ == "__main__":
    main()
