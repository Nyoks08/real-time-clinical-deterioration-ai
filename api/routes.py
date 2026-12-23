
import logging

from fastapi import APIRouter, HTTPException

from api.schemas import PatientInput, PredictionResponse
from api.services import generate_prediction
from src.predict import load_artifacts


router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/")
def root():
    return {
        "message": "Clinical Deterioration Research API",
        "status": "running",
        "research_only": True
    }


@router.get("/health")
def health():
    try:
        artifacts = load_artifacts()

        return {
            "status": "ok",
            "model_loaded": True,
            "calibrator_loaded": True,
            "feature_count": len(artifacts["features"]),
            "target": "mortality",
            "research_only": True
        }

    except Exception:
        logger.exception("Artifact loading failed")

        raise HTTPException(
            status_code=503,
            detail="Model artifacts unavailable."
        )


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PatientInput):
    try:
        return generate_prediction(payload)

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid model inputs."
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts unavailable."
        )

    except Exception:
        logger.exception("Inference failed")

        raise HTTPException(
            status_code=500,
            detail="Model inference failed."
        )

