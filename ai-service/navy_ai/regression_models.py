from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


class RegressionMethod(str, Enum):

    OLS = "ols"

    PSEUDOINVERSE = "pseudoinverse"

    GRADIENT_DESCENT = "gradient_descent"

    RIDGE = "ridge"

    LASSO = "lasso"

    ELASTIC_NET = "elastic_net"


class RegressionConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    method: RegressionMethod = (
        RegressionMethod.OLS
    )

    alpha: float = Field(
        default=0.1,
        ge=0
    )

    l1_ratio: float = Field(
        default=0.5,
        ge=0,
        le=1
    )

    polynomial_degree: int = Field(
        default=1,
        ge=1,
        le=5
    )

    max_expanded_features: int = Field(
        default=1000,
        gt=0
    )

    standardize: bool = True

    learning_rate: float = Field(
        default=0.01,
        gt=0
    )

    max_iterations: int = Field(
        default=5000,
        gt=0
    )

    tolerance: float = Field(
        default=1e-8,
        gt=0
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )


class RegressionMetrics(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    sample_count: int

    feature_count: int

    mae: float

    mse: float

    rmse: float

    r_squared: float | None

    adjusted_r_squared: float | None

    mean_residual: float

    residual_std: float


class RegressionTrainingResult(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    method: RegressionMethod

    sample_count: int

    feature_count: int

    matrix_rank: int

    iterations: int

    converged: bool

    objective_value: float