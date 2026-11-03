import pytest

from myproject.data import load_csv, make_loader


@pytest.mark.unit
def test_load_csv_reads_features_and_target(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text(
        "feature1,feature2,target\n1.5,2.5,0\n3.0,4.0,1\n",
        encoding="utf-8",
    )

    x, y = load_csv(path)

    assert x.shape == (2, 2)
    assert y.tolist() == [0, 1]
    assert x[0, 0].item() == pytest.approx(1.5)


@pytest.mark.unit
def test_load_csv_rejects_empty_file(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_csv(path)


@pytest.mark.unit
def test_make_loader_batches(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text(
        "feature1,feature2,target\n1.0,2.0,0\n3.0,4.0,1\n5.0,6.0,0\n",
        encoding="utf-8",
    )
    x, y = load_csv(path)

    loader = make_loader(x, y, batch_size=2, shuffle=False)
    batches = list(loader)

    assert len(batches) == 2
    assert batches[0][0].shape == (2, 2)
