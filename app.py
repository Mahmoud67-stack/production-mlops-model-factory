import os

from factory import Registry, drift, probability
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Model Factory")


class Prediction(BaseModel):
    features: list[float] = Field(min_length=1, max_length=100)


class Batch(BaseModel):
    rows: list[list[float]] = Field(min_length=10, max_length=1000)


def active(use_case):
    try:
        return Registry(os.environ.get("MODEL_DB", "models.db")).active(use_case)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/health")
def health():
    return {"status": "up"}


@app.post("/{use_case}/predict")
def predict(use_case: str, body: Prediction):
    version, model = active(use_case)
    try:
        return {"version": version, "probability": probability(model, body.features)}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/{use_case}/drift")
def monitor(use_case: str, body: Batch):
    version, model = active(use_case)
    try:
        return {
            "version": version,
            "observations": len(body.rows),
            "signals": drift(model, body.rows),
        }
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
