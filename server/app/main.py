"""FastAPI application for SignLang v2."""
from __future__ import annotations

import os
from typing import List, Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.labels import LABELS, VALID_LABEL_IDS
from app.ml.dataset import (
    append_v2_samples,
    delete_v2_samples_for_label,
    get_label_counts,
)
from app.ml.trainer import load_or_bootstrap_weights, train_and_export
from app.services.corrector import correct_korean_text

app = FastAPI(
    title="SignLang v2 API",
    version="2.0.0",
    description="Korean Sign Language (Fingerspelling) Training, Weights & Text Correction API",
)

_default_origins = "http://localhost:5173,http://127.0.0.1:5173"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class SampleUploadRequest(BaseModel):
    label_id: int
    landmarks_list: List[List[List[float]]] = Field(..., min_length=1, max_length=200)


class TrainRequest(BaseModel):
    mode: Literal["auto", "legacy15", "enhanced94"] = "auto"


class CorrectRequest(BaseModel):
    text: str = Field(..., max_length=1000)


@app.get("/api/health")
def health():
    weights = load_or_bootstrap_weights()
    return {
        "status": "ok",
        "feature_mode": weights["feature_mode"],
        "model_version": weights["version"],
        "metrics": weights["metrics"],
    }


@app.get("/api/labels")
def list_labels():
    counts = get_label_counts()
    items = []
    for spec in LABELS:
        items.append(
            {
                "id": spec.id,
                "symbol": spec.symbol,
                "name": spec.name,
                "category": spec.category,
                "legacy_count": counts["legacy15"].get(spec.id, 0),
                "v2_count": counts["enhanced94"].get(spec.id, 0),
            }
        )
    return {
        "labels": items,
        "total_legacy_samples": sum(counts["legacy15"].values()),
        "total_v2_samples": sum(counts["enhanced94"].values()),
    }


@app.post("/api/samples")
def upload_samples(req: SampleUploadRequest):
    if req.label_id not in VALID_LABEL_IDS:
        raise HTTPException(status_code=400, detail=f"Invalid label_id: {req.label_id}")
    try:
        added = append_v2_samples(req.label_id, req.landmarks_list)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"label_id": req.label_id, "added": added}


@app.delete("/api/samples/{label_id}")
def delete_samples(label_id: int):
    if label_id not in VALID_LABEL_IDS:
        raise HTTPException(status_code=400, detail=f"Invalid label_id: {label_id}")
    deleted = delete_v2_samples_for_label(label_id)
    return {"label_id": label_id, "deleted": deleted}


@app.post("/api/model/train")
def train_model(req: TrainRequest):
    try:
        payload = train_and_export(mode=req.mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "version": payload["version"],
        "feature_mode": payload["feature_mode"],
        "input_dim": payload["input_dim"],
        "metrics": payload["metrics"],
    }


@app.get("/api/model/weights")
def get_model_weights():
    try:
        return load_or_bootstrap_weights()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/correct")
async def correct_text(req: CorrectRequest):
    return await correct_korean_text(req.text)
