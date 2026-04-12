"""Reusable ML agent wrapper.

Wraps a scikit-learn pipeline so the same object is used for training,
evaluation, persistence, and prediction. Swap the estimator in
`_build_pipeline` to change the underlying model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainResult:
    accuracy: float
    report: dict[str, Any]
    n_train: int
    n_test: int
    feature_names: list[str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)


class MLAgent:
    """A minimal, production-ready ML agent."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.feature_names: list[str] = []
        self.class_names: list[str] = []

    # ------------------------------------------------------------------ build
    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    # ------------------------------------------------------------------ train
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
    ) -> TrainResult:
        self.feature_names = list(X.columns)
        self.class_names = sorted(str(c) for c in y.unique())

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_train, y_train)

        preds = self.pipeline.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds, output_dict=True)

        return TrainResult(
            accuracy=float(acc),
            report=report,
            n_train=len(X_train),
            n_test=len(X_test),
            feature_names=self.feature_names,
            class_names=self.class_names,
        )

    # ---------------------------------------------------------------- predict
    def predict(self, records: list[dict[str, float]]) -> list[dict[str, Any]]:
        if self.pipeline is None:
            raise RuntimeError("Model is not trained or loaded.")

        df = pd.DataFrame(records)
        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        df = df[self.feature_names]

        preds = self.pipeline.predict(df)
        probs = self.pipeline.predict_proba(df)
        classes = [str(c) for c in self.pipeline.classes_]

        results: list[dict[str, Any]] = []
        for pred, row in zip(preds, probs):
            results.append(
                {
                    "prediction": str(pred),
                    "probabilities": {
                        cls: float(p) for cls, p in zip(classes, row)
                    },
                }
            )
        return results

    # ------------------------------------------------------------------- I/O
    def save(self, path: str | Path) -> None:
        if self.pipeline is None:
            raise RuntimeError("Nothing to save — model is not trained.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "feature_names": self.feature_names,
                "class_names": self.class_names,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "MLAgent":
        bundle = joblib.load(Path(path))
        agent = cls()
        agent.pipeline = bundle["pipeline"]
        agent.feature_names = bundle["feature_names"]
        agent.class_names = bundle["class_names"]
        return agent
