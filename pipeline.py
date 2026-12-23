"""Python ML pipeline: load data -> preprocess -> train -> evaluate -> save."""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".json"):
        return pd.read_json(path)
    raise ValueError(f"Unsupported format: {path}")


def preprocess(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    df = df.dropna()
    df = df.fillna(0)
    X = df.drop(columns=["target"]).values
    y = df["target"].values
    return X, y


def train(X: np.ndarray, y: np.ndarray) -> dict:
    # Simple logistic regression via gradient descent (no sklearn dependency)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, d = X.shape
    weights = np.zeros(d)
    bias = 0.0
    lr = 0.01
    epochs = 1000
    for _ in range(epochs):
        z = X @ weights + bias
        p = 1 / (1 + np.exp(-z))
        grad_w = X.T @ (p - y) / n
        grad_b = np.mean(p - y)
        weights -= lr * grad_w
        bias -= lr * grad_b
    return {"weights": weights.tolist(), "bias": float(bias), "epochs": epochs}


def evaluate(model: dict, X: np.ndarray, y: np.ndarray) -> dict:
    weights = np.array(model["weights"])
    bias = model["bias"]
    p = 1 / (1 + np.exp(-(X @ weights + bias)))
    pred = (p > 0.5).astype(int)
    accuracy = float(np.mean(pred == y))
    return {"accuracy": accuracy, "model_path": None}


def run(input_path: str, output_path: str) -> dict:
    df = load_data(input_path)
    X, y = preprocess(df)
    model = train(X, y)
    metrics = evaluate(model, X, y)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(model, f)
    metrics["model_path"] = output_path
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV or JSON")
    parser.add_argument("--output", default="model.pkl", help="Output model path")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output), indent=2))
