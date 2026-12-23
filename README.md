<div align="center">

# Python ML Pipeline Starter

**A minimal, dependency-light ML pipeline: load → preprocess → train → evaluate → save.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)](tests/)
[![Dependencies](https://img.shields.io/badge/deps-numpy%20%2B%20pandas-orange)](requirements.txt)

</div>

A clean, testable starter for a supervised binary-classification pipeline. CSV or JSON input, gradient-descent logistic regression, accuracy evaluation, and a pickled model — no scikit-learn required.

## Features

- **Input flexibility** — CSV and JSON via `load_data`
- **Preprocessing** — drops missing rows (`dropna`) and fills remaining NaNs (`fillna(0)`)
- **Training** — logistic regression with full-batch gradient descent (NumPy only)
- **Evaluation** — accuracy on the training data
- **Serialization** — pickled model with weights, bias, and epoch count
- **CLI + programmatic API** — same pipeline, two entry points
- **Tested** — 12 pytest cases covering load/preprocess/train/evaluate/end-to-end

## Requirements

- Python 3.10+
- numpy >= 1.24
- pandas >= 2.0

## Installation

```bash
git clone https://github.com/software-vlad/python-ml-pipeline.git
cd python-ml-pipeline
python -m pip install -r requirements.txt
```

## Usage

### CLI

```bash
python pipeline.py --input data.csv --output model.pkl
```

Output:

```json
{
  "accuracy": 1.0,
  "model_path": "model.pkl"
}
```

| Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--input` | yes | — | Input file: `.csv` or `.json` |
| `--output` | no | `model.pkl` | Output model path (parent dirs are created) |

### Programmatic API

```python
from pipeline import load_data, preprocess, train, evaluate, run

# 1. Load
df = load_data("data.csv")

# 2. Preprocess
X, y = preprocess(df)

# 3. Train
model = train(X, y)

# 4. Evaluate
metrics = evaluate(model, X, y)
print(metrics)  # {'accuracy': 0.9, 'model_path': None}

# 5. Or run the full pipeline in one call (also saves the model)
metrics = run("data.csv", "model.pkl")
print(metrics)  # {'accuracy': 0.9, 'model_path': 'model.pkl'}
```

## API Reference

| Function | Signature | Description | Returns |
| --- | --- | --- | --- |
| `load_data` | `load_data(path: str) -> pd.DataFrame` | Load a `.csv` or `.json` file into a DataFrame. | `pd.DataFrame` |
| `preprocess` | `preprocess(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]` | Drop rows with NaN, fill remaining NaNs with 0, split features and target. | `(X, y)` |
| `train` | `train(X: np.ndarray, y: np.ndarray) -> dict` | Train logistic regression via gradient descent (1000 epochs, lr=0.01). | `{"weights": list, "bias": float, "epochs": int}` |
| `evaluate` | `evaluate(model: dict, X: np.ndarray, y: np.ndarray) -> dict` | Predict with a threshold of 0.5 and compute accuracy. | `{"accuracy": float, "model_path": None \| str}` |
| `run` | `run(input_path: str, output_path: str) -> dict` | Full pipeline: load → preprocess → train → evaluate → pickle model. | `{"accuracy": float, "model_path": str}` |

## Project Layout

```
.
├── pipeline.py          # End-to-end pipeline and CLI
├── tests/
│   └── test_pipeline.py # pytest suite
├── requirements.txt     # Runtime dependencies
├── pytest.ini           # pytest config (pythonpath=.)
├── .gitignore
├── LICENSE
└── README.md
```

## Testing

```bash
python -m pytest -q
```

## Limitations

- Training data is used for evaluation (no train/test split), so accuracy is in-sample.
- Binary classification only; no class weighting or regularization.
- No feature scaling or categorical encoding.

## Keywords

`machine-learning`, `ml-pipeline`, `pipeline`, `data-preprocessing`, `training`, `evaluation`, `gradient-descent`, `logistic-regression`, `numpy`, `pandas`, `pytest`, `starter-template`, `cli`, `python`
