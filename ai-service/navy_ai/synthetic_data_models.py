from datetime import date

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class SyntheticDataConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False
    )

    customer_count: int = Field(
        default=1000,
        gt=0,
        le=1_000_000
    )

    transaction_count: int = Field(
        default=10000,
        gt=0,
        le=5_000_000
    )

    seed: int = Field(
        default=42,
        ge=0
    )

    fraud_rate: float = Field(
        default=0.02,
        ge=0,
        le=1
    )

    missing_rate: float = Field(
        default=0.01,
        ge=0,
        le=1
    )

    duplicate_rate: float = Field(
        default=0.01,
        ge=0,
        le=1
    )

    anomaly_rate: float = Field(
        default=0.005,
        ge=0,
        le=1
    )

    start_date: date = date(2026, 1, 1)

    end_date: date = date(2026, 12, 31)

    @model_validator(mode="after")
    def validate_date_range(
        self
    ) -> "SyntheticDataConfig":

        if self.end_date < self.start_date:

            raise ValueError(
                "End date cannot precede start date"
            )

        return self