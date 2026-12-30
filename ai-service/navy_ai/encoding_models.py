from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class EncodingMethod(str, Enum):

    ONE_HOT = "one_hot"

    ORDINAL = "ordinal"

    FREQUENCY = "frequency"


class EncodingConfig(BaseModel):

    model_config = ConfigDict(frozen=True)

    column: str = Field(min_length=1)

    method: EncodingMethod

    ordinal_categories: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_configuration(
        self
    ) -> "EncodingConfig":

        if self.method == EncodingMethod.ORDINAL:

            if not self.ordinal_categories:

                raise ValueError(
                    "Ordinal categories are required"
                )

            if len(self.ordinal_categories) != len(
                set(self.ordinal_categories)
            ):

                raise ValueError(
                    "Ordinal categories must be unique"
                )

        elif self.ordinal_categories:

            raise ValueError(
                "Ordinal categories are only valid "
                "for ordinal encoding"
            )

        reserved = {
            "__MISSING__",
            "__UNKNOWN__"
        }

        if reserved.intersection(
            self.ordinal_categories
        ):

            raise ValueError(
                "Reserved category names are not allowed"
            )

        return self