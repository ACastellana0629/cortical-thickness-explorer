"""HW4-only routes. Existing HW2 FastAPI endpoints stay unchanged.

A trained anatomy model, train-derived preprocessing, and aggregate evaluation
files must already exist under hw4/. No raw or participant-level data is served.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from hw4.model import AnatomyAwareMLP

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "hw4/models/anatomy_model.pt"
PREPROCESSING_FILE = ROOT / "hw4/models/anatomy_preprocessing.json"
SUMMARY_FILE = ROOT / "hw4/results/summary.csv"
router = APIRouter(tags=["HW4 anatomy-aware model"])


class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(description="68 cortical thicknesses in mm")


@lru_cache(maxsize=1)
def load_artifacts():
    if not MODEL_FILE.exists() or not PREPROCESSING_FILE.exists():
        raise FileNotFoundError("Train the HW4 model first: python -m hw4.run_experiments")
    checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
    meta = json.loads(PREPROCESSING_FILE.read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]
    if checkpoint["feature_names"] != feature_names:
        raise ValueError("Checkpoint and preprocessing feature order mismatch")
    model = AnatomyAwareMLP(
        feature_names,
        groups=checkpoint["groups"],
        width=checkpoint["width"],
        global_width=checkpoint["global_width"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    mean = np.asarray(meta["mean"], dtype=np.float32)
    scale = np.asarray(meta["scale"], dtype=np.float32)
    if mean.shape != (68,) or scale.shape != (68,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid train-derived standardizer")
    return model, feature_names, meta["class_names"], mean, scale, checkpoint


@router.get("/hw4/model-info")
def hw4_model_info():
    try:
        model, features, classes, _, _, checkpoint = load_artifacts()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "model": "AnatomyAwareMLP",
        "input_features": len(features),
        "output_classes": classes,
        "group_sizes": {key: len(val) for key, val in checkpoint["groups"].items()},
        "selection_seed": checkpoint["selection_seed"],
        "best_epoch": checkpoint["best_epoch"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "disclaimer": "Educational research prototype, not a medical diagnosis.",
    }


@router.get("/hw4/comparison")
def hw4_comparison():
    if not SUMMARY_FILE.exists():
        raise HTTPException(status_code=503, detail="HW4 summary.csv missing; run training first")
    with SUMMARY_FILE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    allowed = {"architecture", "parameters", "n_seeds", "test_accuracy_mean", "test_macro_f1_mean", "test_mci_recall_mean", "validation_macro_f1_mean"}
    return [{key: float(value) if key not in ("architecture",) else value
             for key, value in r.items() if key in allowed} for r in rows]


@router.post("/predict-hw4")
def predict_hw4(request: PredictionRequest):
    try:
        model, names, classes, mean, scale, _ = load_artifacts()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    missing = [name for name in names if name not in request.features]
    extra = [name for name in request.features if name not in names]
    if missing or extra:
        raise HTTPException(status_code=422, detail={
            "message": "Feature names must match the 68 required cortical regions",
            "missing_features": missing,
            "unexpected_features": extra,
        })
    values = np.asarray([request.features[n] for n in names], dtype=np.float32)
    if not np.isfinite(values).all() or (values <= 0).any() or (values > 6).any():
        raise HTTPException(status_code=422, detail="Thickness must be finite, > 0, and <= 6 mm")
    x = torch.tensor((values - mean) / scale, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).tolist()
    index = int(np.argmax(probs))
    return {
        "predicted_class": classes[index],
        "probabilities": {name: round(float(p), 6) for name, p in zip(classes, probs)},
        "model": "AnatomyAwareMLP",
        "feature_count": len(names),
        "disclaimer": "Research and educational prototype only. Predictions are not medical diagnoses.",
    }
