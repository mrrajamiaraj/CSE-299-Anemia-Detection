"""FastAPI service that classifies a Complete Blood Count with a saved Random Forest."""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("cbc-api")

BASE_DIR = Path(__file__).resolve().parent
MODEL_FP = Path(os.getenv("MODEL_PATH", BASE_DIR / "rf_blood_model.joblib"))
LE_FP = Path(os.getenv("LE_PATH", BASE_DIR / "rf_label_encoder.joblib"))
META_FP = Path(os.getenv("META_PATH", BASE_DIR / "rf_metadata.json"))


def _load(path: Path, what: str):
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the {what} from {path}: {exc}. "
            "Install the pinned versions in requirements.txt; the file only loads "
            "with the scikit-learn release that saved it."
        ) from exc


model = _load(MODEL_FP, "model")
label_encoder = _load(LE_FP, "label encoder")

DEFAULT_FEATURES = [
    "WBC", "LYMp", "NEUTp", "LYMn", "NEUTn", "RBC", "HGB",
    "HCT", "MCV", "MCH", "MCHC", "PLT", "PDW", "PCT",
]
try:
    meta = json.loads(META_FP.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    logger.warning("No readable metadata at %s; using the default feature order.", META_FP)
    meta = {}

FEATURES: List[str] = meta.get("features", DEFAULT_FEATURES)
CLASSES: List[str] = meta.get("classes", list(label_encoder.classes_))
TARGET: str = meta.get("target", "Diagnosis")

app = FastAPI(title="CBC Random Forest Predictor", version="1.1.0")

# The API has no cookies or logins, so credentials stay off. (Browsers reject a wildcard
# origin combined with credentials anyway.) Set ALLOWED_ORIGINS to a comma-separated list
# to restrict which sites may call it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _count(description: str, maximum: float):
    """A blood value: finite, not negative, and below a generous physical ceiling."""
    return Field(..., ge=0, le=maximum, allow_inf_nan=False, description=description)


class CBCInput(BaseModel):
    """Units match the training data. WBC, LYMn, NEUTn and PLT are in 10^3/uL, not cells/uL."""

    model_config = ConfigDict(extra="forbid")

    WBC: float = _count("White blood cells, 10^3/uL", 1000)
    LYMp: float = _count("Lymphocytes, %", 100)
    NEUTp: float = _count("Neutrophils, %", 100)
    LYMn: float = _count("Lymphocytes, 10^3/uL", 1000)
    NEUTn: float = _count("Neutrophils, 10^3/uL", 1000)
    RBC: float = _count("Red blood cells, 10^6/uL", 15)
    HGB: float = _count("Haemoglobin, g/dL", 30)
    HCT: float = _count("Haematocrit, %", 100)
    MCV: float = _count("Mean corpuscular volume, fL", 200)
    MCH: float = _count("Mean corpuscular haemoglobin, pg", 100)
    MCHC: float = _count("Mean corpuscular haemoglobin concentration, g/dL", 60)
    PLT: float = _count("Platelets, 10^3/uL", 5000)
    PDW: float = _count("Platelet distribution width", 100)
    PCT: float = _count("Plateletcrit, %", 10)


class PredictResponse(BaseModel):
    predicted_class: str
    probabilities: Dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "features": FEATURES, "classes": CLASSES, "target": TARGET}


@app.post("/predict", response_model=PredictResponse)
def predict(inp: CBCInput):
    row = pd.DataFrame([[getattr(inp, name) for name in FEATURES]], columns=FEATURES)
    try:
        probabilities = model.predict_proba(row)[0]
    except Exception as exc:
        # The input is already validated, so a failure here is ours: 500, not 400.
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="The model could not score this input.") from exc
    return {
        "predicted_class": str(label_encoder.classes_[int(probabilities.argmax())]),
        "probabilities": {
            str(name): float(p) for name, p in zip(label_encoder.classes_, probabilities)
        },
    }
