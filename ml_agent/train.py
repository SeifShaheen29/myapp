"""Training entrypoint.

Usage:
    # Train on the bundled Iris demo dataset
    python -m ml_agent.train

    # Train on your own CSV (last column is the label by default)
    python -m ml_agent.train --csv data/my_data.csv --target label
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris

from ml_agent.agent import MLAgent

DEFAULT_MODEL_PATH = Path(__file__).parent / "artifacts" / "model.joblib"


def _load_iris_df() -> tuple[pd.DataFrame, pd.Series]:
    data = load_iris(as_frame=True)
    X = data.data
    y = data.target.map(dict(enumerate(data.target_names)))
    return X, y


def _load_csv(path: Path, target: str | None) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if target is None:
        target = df.columns[-1]
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {path}")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ML agent.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to a CSV dataset.")
    parser.add_argument("--target", type=str, default=None, help="Target column name.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained model.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    if args.csv is not None:
        X, y = _load_csv(args.csv, args.target)
        print(f"Loaded {len(X)} rows from {args.csv}")
    else:
        X, y = _load_iris_df()
        print(f"Loaded Iris demo dataset ({len(X)} rows)")

    agent = MLAgent()
    result = agent.train(X, y, test_size=args.test_size)

    print(f"\nAccuracy: {result.accuracy:.4f}")
    print(f"Train/Test split: {result.n_train}/{result.n_test}")
    print("\nClassification report:")
    print(json.dumps(result.report, indent=2))

    agent.save(args.out)
    print(f"\nSaved model to {args.out}")


if __name__ == "__main__":
    main()
