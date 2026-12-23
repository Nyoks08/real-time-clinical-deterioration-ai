
from api.schemas import PatientInput, PredictionResponse
from src.predict import predict_mortality


def generate_prediction(
    payload: PatientInput
) -> PredictionResponse:
    """Execute the experimental model inference pipeline."""

    features = payload.model_dump(exclude_none=True)

    result = predict_mortality(features)

    return PredictionResponse(**result)
