"""Helpers for loading tabular CSV datasets."""

import csv
from pathlib import Path
from typing import cast

import torch
from torch.utils.data import DataLoader, TensorDataset

Batch = tuple[torch.Tensor, torch.Tensor]


def load_csv(path: str | Path) -> Batch:
    """Load all columns except the last one as features and the last as target."""
    csv_path = Path(path)
    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        rows = [row for row in reader if row]

    if header is None or len(header) < 2:
        raise ValueError(f"{csv_path} must contain at least one feature and a target")
    if not rows:
        raise ValueError(f"{csv_path} is empty")

    features = [[float(value) for value in row[:-1]] for row in rows]
    targets = [int(float(row[-1])) for row in rows]
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.long)
    return x, y


def make_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
) -> DataLoader[Batch]:
    """Create a DataLoader backed by feature and target tensors."""
    dataset = TensorDataset(x, y)
    return cast(
        DataLoader[Batch],
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
        ),
    )
