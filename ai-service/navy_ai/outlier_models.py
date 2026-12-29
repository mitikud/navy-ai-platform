from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class OutlierMethod(str, Enum):

    IQR = "iqr"

    ZSCORE = "zscore"

    PERCENTILE = "percentile"


class OutlierConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    method: OutlierMethod = OutlierMethod.IQR

    iqr_multiplier: float = Field(
        default=1.5,
        gt=0
    )

    zscore_threshold: float = Field(
        default=3.0,
        gt=0
    )

    tail_probability: float = Field(
        default=0.01,
        gt=0,
        lt=0.5
    )


class OutlierBounds(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    lower: float

    upper: float