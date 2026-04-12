"""FastAPI server for live model inference.

Run locally:
    uvicorn ml_agent.app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health    -> liveness + model metadata
    POST /predict   -> batch predictions
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml_agent.agent import MLAgent

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "artifacts" / "model.joblib"))

app = FastAPI(title="ML Agent", version="1.0.0")

_agent: MLAgent | None = None


def get_agent() -> MLAgent:
    global _agent
    if _agent is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {MODEL_PATH}. Run `python -m ml_agent.train` first.",
            )
        _agent = MLAgent.load(MODEL_PATH)
    return _agent


class PredictRequest(BaseModel):
    records: list[dict[str, float]] = Field(
        ...,
        description="List of feature dicts. Keys must match the model's feature names.",
        examples=[[{"sepal length (cm)": 5.1, "sepal width (cm)": 3.5,
                    "petal length (cm)": 1.4, "petal width (cm)": 0.2}]],
    )


class PredictResponse(BaseModel):
    predictions: list[dict[str, Any]]


@app.on_event("startup")
def _warmup() -> None:
    # Best-effort preload so the first request isn't slow.
    if MODEL_PATH.exists():
        get_agent()


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = MODEL_PATH.exists()
    info: dict[str, Any] = {"status": "ok", "model_loaded": loaded}
    if loaded:
        agent = get_agent()
        info["feature_names"] = agent.feature_names
        info["class_names"] = agent.class_names
    return info


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if not req.records:
        raise HTTPException(status_code=400, detail="`records` must not be empty.")
    agent = get_agent()
    try:
        preds = agent.predict(req.records)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return PredictResponse(predictions=preds)
