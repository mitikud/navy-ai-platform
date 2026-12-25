import math

from abc import ABC, abstractmethod

from navy_ai.statistics_math import (
    mean,
    standard_deviation,
    validate_values
)

def percentile(
    values: list[float],
    p: float
) -> float:

    validate_values(values)

    if not math.isfinite(p) or not 0 <= p <= 100:
        raise ValueError("Invalid percentile")

    ordered = sorted(values)

    position = (len(ordered) - 1) * p / 100

    lower = math.floor(position)

    upper = math.ceil(position)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (ordered[upper] - ordered[lower])
    )

class BaseScaler(ABC):

    def __init__(self):

        self._fitted = False

        self._center = 0.0

        self._scale = 1.0

    @abstractmethod
    def fit(
        self,
        values: list[float]
    ) -> "BaseScaler":

        pass

    def _set_parameters(
        self,
        center: float,
        scale: float
    ) -> None:

        validate_values([center, scale])

        if scale < 0:
            raise ValueError(
                "Scale cannot be negative"
            )

        self._center = center

        # Avoid division by zero
        self._scale = (
            scale if scale != 0 else 1.0
        )

        self._fitted = True

    def _check_fitted(self) -> None:

        if not self._fitted:

            raise RuntimeError(
                "Scaler must be fitted first"
            )

    def transform(
        self,
        values: list[float]
    ) -> list[float]:

        self._check_fitted()

        validate_values(values)

        return [
            (value - self._center)
            / self._scale
            for value in values
        ]

    def fit_transform(
        self,
        values: list[float]
    ) -> list[float]:

        return self.fit(values).transform(values)

    def inverse_transform(
        self,
        values: list[float]
    ) -> list[float]:

        self._check_fitted()

        validate_values(values)

        return [
            value * self._scale + self._center
            for value in values
        ]

    @property
    def center(self) -> float:

        self._check_fitted()

        return self._center

    @property
    def scale(self) -> float:

        self._check_fitted()

        return self._scale

class MinMaxScaler(BaseScaler):

    def fit(
        self,
        values: list[float]
    ) -> "MinMaxScaler":

        validate_values(values)

        minimum = min(values)

        maximum = max(values)

        self._set_parameters(
            center=minimum,
            scale=maximum - minimum
        )

        return self

class StandardScaler(BaseScaler):

    def fit(
        self,
        values: list[float]
    ) -> "StandardScaler":

        validate_values(values)

        self._set_parameters(
            center=mean(values),
            scale=standard_deviation(values)
        )

        return self

class RobustScaler(BaseScaler):

    def fit(
        self,
        values: list[float]
    ) -> "RobustScaler":

        validate_values(values)

        q1 = percentile(values, 25)

        q2 = percentile(values, 50)

        q3 = percentile(values, 75)

        self._set_parameters(
            center=q2,
            scale=q3 - q1
        )

        return self