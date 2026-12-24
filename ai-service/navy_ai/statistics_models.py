from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class AnomalyStatus(str, Enum):

    WITHIN_THRESHOLD = "WITHIN_THRESHOLD"

    REVIEW_REQUIRED = "REVIEW_REQUIRED"

    INSUFFICIENT_VARIABILITY = "INSUFFICIENT_VARIABILITY"


class StatisticalSummary(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    count: int = Field(gt=0)

    minimum: float

    maximum: float

    mean: float

    median: float

    variance: float = Field(ge=0)

    standard_deviation: float = Field(ge=0)

    data_range: float = Field(ge=0)


class AnomalyResult(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False
    )

    transaction_id: str = Field(min_length=1)

    amount: float

    historical_mean: float

    historical_std: float

    z_score: float | None = None

    threshold: float = Field(gt=0)

    status: AnomalyStatus

    reason: str