
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class PatientInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    age: float = Field(ge=0)
    gender: Literal[0, 1]

    hospitaladmitoffset: float
    hospitaldischargeoffset: float

    mean_hr: float | None = None
    max_hr: float | None = None
    min_hr: float | None = None
    mean_resp: float | None = None
    mean_spo2: float | None = None
    mean_temp: float | None = None

    temp_missing: Literal[0, 1]
    resp_missing: Literal[0, 1]


class PredictionResponse(BaseModel):
    model: str
    target: str

    raw_probability: float = Field(ge=0, le=1)
    calibrated_probability: float = Field(ge=0, le=1)

    decision_threshold: float
    predicted_class: Literal[0, 1]

    research_only: bool
    warning: str
