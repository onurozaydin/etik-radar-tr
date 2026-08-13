"""FastAPI interface for EtikRadar."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .model import EtikRadarModel


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=5, max_length=20_000)


@lru_cache(maxsize=1)
def get_model() -> EtikRadarModel:
    path = Path(os.getenv("ETIK_RADAR_MODEL", "artifacts/model.joblib"))
    return EtikRadarModel.load(path)


app = FastAPI(title="EtikRadar TR", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> dict:
    return get_model().predict(payload.text).to_dict()

