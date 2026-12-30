from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class SelectionMethod(str, Enum):

    VARIANCE = "variance"
    CORRELATION = "correlation"
    CHI_SQUARE = "chi_square"
    ANOVA = "anova"
    MUTUAL_INFORMATION = "mutual_information"
    RFE = "rfe"
    L1 = "l1"
    RANDOM_FOREST = "random_forest"


class SelectionConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    method: SelectionMethod

    k: int = Field(default=5, gt=0)

    variance_threshold: float = Field(
        default=0.0,
        ge=0
    )

    correlation_threshold: float = Field(
        default=0.95,
        gt=0,
        le=1
    )

    regularization_c: float = Field(
        default=0.1,
        gt=0
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )


class ReductionMethod(str, Enum):

    PCA = "pca"
    SVD = "svd"


class ReductionConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    method: ReductionMethod

    n_components: int = Field(
        default=2,
        gt=0
    )

    standardize: bool = True

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )