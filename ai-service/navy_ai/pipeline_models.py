from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)

from navy_ai.selection_models import (
    SelectionConfig,
    ReductionConfig
)


class PipelineConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    name: str = Field(
        default="navyai-fraud-preprocessor",
        min_length=1
    )

    version: str = Field(
        default="1.0.0",
        min_length=1
    )

    numerical_features: tuple[str, ...]

    categorical_features: tuple[str, ...] = ()

    binary_features: tuple[str, ...] = ()

    outlier_features: tuple[str, ...] = ()

    log_features: tuple[str, ...] = ()

    outlier_multiplier: float = Field(
        default=1.5,
        gt=0
    )

    selection: SelectionConfig | None = None

    reduction: ReductionConfig | None = None

    @property
    def input_features(self) -> tuple[str, ...]:

        return (
            self.numerical_features
            + self.categorical_features
            + self.binary_features
        )

    @model_validator(mode="after")
    def validate_configuration(self):

        features = self.input_features

        if not features:
            raise ValueError(
                "At least one feature is required"
            )

        if len(features) != len(set(features)):
            raise ValueError(
                "Duplicate feature configuration"
            )

        forbidden = {
            "transaction_id",
            "customer_id",
            "timestamp",
            "is_fraud"
        }

        if set(features) & forbidden:
            raise ValueError(
                "Identifiers and target labels "
                "cannot be input features"
            )

        if not set(self.outlier_features).issubset(
            self.numerical_features
        ):
            raise ValueError(
                "Outlier features must be numerical"
            )

        if not set(self.log_features).issubset(
            self.numerical_features
        ):
            raise ValueError(
                "Log features must be numerical"
            )

        return self