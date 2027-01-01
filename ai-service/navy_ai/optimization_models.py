from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


class OptimizerType(str, Enum):

    GRADIENT_DESCENT = "gradient_descent"

    MOMENTUM = "momentum"

    RMSPROP = "rmsprop"

    ADAM = "adam"


class ObjectiveType(str, Enum):

    MSE = "mse"

    BINARY_CROSS_ENTROPY = (
        "binary_cross_entropy"
    )


class StopReason(str, Enum):

    MAX_EPOCHS = "max_epochs"

    CONVERGED = "converged"

    EARLY_STOPPING = "early_stopping"


class OptimizationConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    optimizer: OptimizerType = (
        OptimizerType.ADAM
    )

    objective: ObjectiveType = (
        ObjectiveType.MSE
    )

    learning_rate: float = Field(
        default=0.01,
        gt=0
    )

    epochs: int = Field(
        default=500,
        gt=0
    )

    batch_size: int | None = Field(
        default=32,
        gt=0
    )

    beta1: float = Field(
        default=0.9,
        ge=0,
        lt=1
    )

    beta2: float = Field(
        default=0.999,
        ge=0,
        lt=1
    )

    epsilon: float = Field(
        default=1e-8,
        gt=0
    )

    gradient_tolerance: float = Field(
        default=1e-8,
        ge=0
    )

    gradient_clip_norm: float | None = Field(
        default=None,
        gt=0
    )

    patience: int | None = Field(
        default=None,
        gt=0
    )

    min_delta: float = Field(
        default=1e-6,
        ge=0
    )

    shuffle: bool = True

    restore_best_weights: bool = True

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )


class EpochRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    epoch: int = Field(gt=0)

    training_loss: float = Field(ge=0)

    validation_loss: float | None = Field(
        default=None,
        ge=0
    )

    gradient_norm: float = Field(ge=0)

    parameter_updates: int = Field(gt=0)


class OptimizationResult(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    weights: tuple[float, ...]

    bias: float

    epochs_completed: int = Field(gt=0)

    best_epoch: int = Field(gt=0)

    best_loss: float = Field(ge=0)

    stop_reason: StopReason

    history: tuple[EpochRecord, ...]