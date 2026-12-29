from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class TransformationMethod(str, Enum):

    STANDARD = "standard"

    MIN_MAX = "min_max"

    ROBUST = "robust"

    MAX_ABS = "max_abs"

    LOG1P = "log1p"

    BOX_COX = "box_cox"

    YEO_JOHNSON = "yeo_johnson"

    QUANTILE_UNIFORM = "quantile_uniform"

    QUANTILE_NORMAL = "quantile_normal"

    PASSTHROUGH = "passthrough"


class TransformationConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    column: str = Field(min_length=1)

    method: TransformationMethod

    feature_range: tuple[float, float] = (
        0.0, 1.0
    )

    quantile_range: tuple[float, float] = (
        25.0, 75.0
    )

    n_quantiles: int = Field(
        default=100,
        gt=0
    )

    standardize: bool = True

    clip: bool = False

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )

    @model_validator(mode="after")
    def validate_ranges(
        self
    ) -> "TransformationConfig":

        minimum, maximum = self.feature_range

        if minimum >= maximum:

            raise ValueError(
                "Feature range must be increasing"
            )

        lower, upper = self.quantile_range

        if not 0 <= lower < upper <= 100:

            raise ValueError(
                "Invalid quantile range"
            )

        if (
            self.clip
            and self.method != TransformationMethod.MIN_MAX
        ):

            raise ValueError(
                "Clipping is only supported for min-max"
            )

        return self