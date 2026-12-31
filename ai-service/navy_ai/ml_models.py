from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class MLTask(str, Enum):

    CLASSIFICATION = "classification"

    REGRESSION = "regression"


class BaselineStrategy(str, Enum):

    MOST_FREQUENT = "most_frequent"

    PRIOR = "prior"

    STRATIFIED = "stratified"

    UNIFORM = "uniform"

    MEAN = "mean"

    MEDIAN = "median"


class BaselineConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True
    )

    task: MLTask

    strategy: BaselineStrategy

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )

    @model_validator(mode="after")
    def validate_strategy(self):

        classification_strategies = {
            BaselineStrategy.MOST_FREQUENT,
            BaselineStrategy.PRIOR,
            BaselineStrategy.STRATIFIED,
            BaselineStrategy.UNIFORM
        }

        regression_strategies = {
            BaselineStrategy.MEAN,
            BaselineStrategy.MEDIAN
        }

        if (
            self.task == MLTask.CLASSIFICATION
            and self.strategy
            not in classification_strategies
        ):

            raise ValueError(
                "Invalid classification strategy"
            )

        if (
            self.task == MLTask.REGRESSION
            and self.strategy
            not in regression_strategies
        ):

            raise ValueError(
                "Invalid regression strategy"
            )

        return self


class ClassificationReport(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False
    )

    sample_count: int

    accuracy: float

    precision: float

    recall: float

    f1: float

    balanced_accuracy: float | None

    average_precision: float | None

    true_positive: int

    true_negative: int

    false_positive: int

    false_negative: int


class RegressionReport(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False
    )

    sample_count: int

    mae: float

    mse: float

    rmse: float

    r2: float | None