from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


class LossType(str, Enum):

    MAE = "mae"

    MSE = "mse"

    RMSE = "rmse"

    HUBER = "huber"

    BINARY_CROSS_ENTROPY = (
        "binary_cross_entropy"
    )

    BINARY_CROSS_ENTROPY_LOGITS = (
        "binary_cross_entropy_logits"
    )

    CATEGORICAL_CROSS_ENTROPY = (
        "categorical_cross_entropy"
    )

    CATEGORICAL_CROSS_ENTROPY_LOGITS = (
        "categorical_cross_entropy_logits"
    )


class LossConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    loss_type: LossType

    delta: float = Field(
        default=1.0,
        gt=0
    )

    epsilon: float = Field(
        default=1e-15,
        ge=1e-15,
        lt=0.5
    )


class LossReport(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False
    )

    loss_type: LossType

    sample_count: int = Field(gt=0)

    loss: float = Field(ge=0)