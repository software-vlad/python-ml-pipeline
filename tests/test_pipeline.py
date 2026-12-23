"""Tests for pipeline.py: load, preprocess, train, evaluate, run."""
import json
import pickle

import pandas as pd
import pytest

from pipeline import evaluate, load_data, preprocess, run, train


@pytest.fixture
def sample_csv(tmp_path):
    """Binary classification: one informative feature, one noise feature."""
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 0.5, 5.0, 1.5, 4.5],
            "f2": [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5],
            "target": [0, 0, 1, 1, 0, 1, 0, 1],
        }
    )
    path = tmp_path / "sample.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_json(tmp_path):
    df = pd.DataFrame({"f1": [1, 2, 3, 4], "target": [0, 1, 1, 0]})
    path = tmp_path / "sample.json"
    path.write_text(df.to_json(orient="records"))
    return path


def test_load_data_csv(sample_csv):
    df = load_data(str(sample_csv))
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["f1", "f2", "target"]
    assert len(df) == 8


def test_load_data_json(sample_json):
    df = load_data(str(sample_json))
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4
    assert "target" in df.columns


def test_load_data_unsupported(tmp_path):
    path = tmp_path / "data.parquet"
    path.write_text("x")
    with pytest.raises(ValueError, match="Unsupported format"):
        load_data(str(path))


def test_preprocess_shapes_and_labels(sample_csv):
    X, y = preprocess(load_data(str(sample_csv)))
    assert X.shape == (8, 2)
    assert y.shape == (8,)
    assert set(pd.unique(y)) == {0, 1}


def test_preprocess_drops_na():
    df = pd.DataFrame({"f1": [1.0, None, 3.0], "f2": [1.0, 2.0, 3.0], "target": [0, 1, 0]})
    X, y = preprocess(df)
    assert len(X) == 2
    assert len(y) == 2


def test_preprocess_fills_na():
    df = pd.DataFrame({"f1": [1.0, 2.0], "f2": [None, 3.0], "target": [0, 1]})
    X, y = preprocess(df)
    assert len(X) == 1
    assert not pd.isna(X).any()


def test_train_produces_parameters():
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0, 0, 1, 1]
    model = train(X, y)
    assert set(model) == {"weights", "bias", "epochs"}
    assert len(model["weights"]) == 2
    assert model["epochs"] == 1000


def test_train_separable_data_high_accuracy():
    X = [[0.0], [1.0], [2.0], [3.0]]
    y = [0, 0, 1, 1]
    model = train(X, y)
    metrics = evaluate(model, X, y)
    assert metrics["accuracy"] == 1.0


def test_evaluate_accuracy():
    model = {"weights": [1.0], "bias": 0.0, "epochs": 100}
    X = [[0.0], [1.0]]
    y = [0, 1]
    metrics = evaluate(model, X, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["model_path"] is None


def test_run_end_to_end(sample_csv, tmp_path):
    out = tmp_path / "model.pkl"
    metrics = run(str(sample_csv), str(out))
    assert out.exists()
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["model_path"] == str(out)

    with open(out, "rb") as f:
        loaded = pickle.load(f)
    assert set(loaded) == {"weights", "bias", "epochs"}


def test_run_creates_parent_dirs(sample_csv, tmp_path):
    out = tmp_path / "nested" / "deep" / "model.pkl"
    run(str(sample_csv), str(out))
    assert out.exists()


def test_run_json_input(sample_json, tmp_path):
    out = tmp_path / "model.pkl"
    metrics = run(str(sample_json), str(out))
    assert out.exists()
    assert 0.0 <= metrics["accuracy"] <= 1.0