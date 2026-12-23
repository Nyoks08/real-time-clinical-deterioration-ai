
from pathlib import Path
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd


# Repository configuration
BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models" / "trained"

BASE_MODEL_PATH = MODELS_DIR / "xgboost_base_model.pkl"
CALIBRATOR_PATH = MODELS_DIR / "xgboost_isotonic_calibrator.pkl"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.pkl"
TRAIN_MEDIANS_PATH = MODELS_DIR / "train_medians.pkl"

DECISION_THRESHOLD = 0.50


@lru_cache(maxsize=1)
def load_artifacts():
    """Load previously trained model artifacts."""

    return {
        "model": joblib.load(BASE_MODEL_PATH),
        "calibrator": joblib.load(CALIBRATOR_PATH),
        "features": list(joblib.load(FEATURE_COLUMNS_PATH)),
        "medians": joblib.load(TRAIN_MEDIANS_PATH),
    }


def preprocess_input(payload: dict[str, Any]) -> pd.DataFrame:
    """Align pre-engineered inputs with the training feature schema."""

    artifacts = load_artifacts()
    features = artifacts["features"]
    medians = artifacts["medians"]

    unexpected = set(payload) - set(features)

    if unexpected:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected)}"
        )

    row = {
        feature: payload.get(feature, np.nan)
        for feature in features
    }

    df = pd.DataFrame([row], columns=features)
    df = df.apply(pd.to_numeric, errors="raise")
    df = df.fillna(medians)

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite features remain.")

    return df


def predict_mortality(payload: dict[str, Any]) -> dict:
    """Generate experimental mortality model scores."""

    artifacts = load_artifacts()

    model = artifacts["model"]
    calibrator = artifacts["calibrator"]

    df = preprocess_input(payload)

    raw_probability = float(
        model.predict_proba(df)[0, 1]
    )

    calibrated_probability = float(
        calibrator.predict([raw_probability])[0]
    )

    if not 0 <= calibrated_probability <= 1:
        raise ValueError("Invalid calibrated probability.")

    return {
        "model": "xgboost",
        "target": "mortality",
        "raw_probability": raw_probability,
        "calibrated_probability": calibrated_probability,
        "decision_threshold": DECISION_THRESHOLD,
        "predicted_class": int(
            calibrated_probability >= DECISION_THRESHOLD
        ),
        "research_only": True,
        "warning": (
            "Retrospective research prototype. "
            "Not validated for real-time clinical decisions."
        ),
    }
