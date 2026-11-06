from types import SimpleNamespace

import pytest

from myproject.registry import select_best_runs


def _run(
    run_id: str,
    status: str,
    accuracy: float | None,
    loss: float,
    *,
    hidden_dim: str = "16",
    train_md5: str = "train-a",
    val_md5: str = "val-a",
) -> SimpleNamespace:
    metrics = {"best_val_loss": loss}
    if accuracy is not None:
        metrics["best_val_accuracy"] = accuracy
    return SimpleNamespace(
        info=SimpleNamespace(
            status=status,
            run_id=run_id,
            run_name=run_id,
        ),
        data=SimpleNamespace(
            metrics=metrics,
            params={
                "learning_rate": "0.01",
                "epochs": "10",
                "hidden_dim": hidden_dim,
                "batch_size": "8",
                "seed": "42",
            },
            tags={
                "train_data_md5": train_md5,
                "val_data_md5": val_md5,
            },
        ),
    )


@pytest.mark.unit
def test_select_best_runs_deduplicates_configurations() -> None:
    runs = [
        _run("best-a", "FINISHED", 0.95, 0.10),
        _run("best-b", "FINISHED", 0.95, 0.10),
        _run("second", "FINISHED", 0.90, 0.20, hidden_dim="32"),
        _run("failed", "FAILED", 1.0, 0.01),
        _run("missing", "FINISHED", None, 0.30, hidden_dim="64"),
    ]

    selected = select_best_runs(runs, top_n=2)

    assert [run.info.run_id for run in selected] == ["best-a", "second"]


@pytest.mark.unit
def test_select_best_runs_uses_loss_as_tiebreaker() -> None:
    runs = [
        _run("worse-loss", "FINISHED", 0.90, 0.30, hidden_dim="16"),
        _run("better-loss", "FINISHED", 0.90, 0.10, hidden_dim="32"),
    ]

    selected = select_best_runs(runs, top_n=1)

    assert selected[0].info.run_id == "better-loss"
