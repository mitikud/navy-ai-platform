import math

from collections import Counter
from collections.abc import Hashable
from typing import TypeVar


T = TypeVar("T", bound=Hashable)


def validate_values(values: list[float]) -> None:

    if not values:
        raise ValueError("Dataset cannot be empty")

    if not all(math.isfinite(value) for value in values):
        raise ValueError(
            "Dataset contains non-finite values"
        )


def mean(values: list[float]) -> float:

    validate_values(values)

    return math.fsum(values) / len(values)


def median(values: list[float]) -> float:

    validate_values(values)

    ordered = sorted(values)

    count = len(ordered)

    middle = count // 2

    if count % 2 == 1:

        return ordered[middle]

    return (
        ordered[middle - 1] +
        ordered[middle]
    ) / 2


def mode(values: list[T]) -> list[T]:

    if not values:
        raise ValueError("Dataset cannot be empty")

    frequencies = Counter(values)

    highest_frequency = max(
        frequencies.values()
    )

    return [
        value
        for value, count in frequencies.items()
        if count == highest_frequency
    ]


def data_range(values: list[float]) -> float:

    validate_values(values)

    return max(values) - min(values)


def variance(
    values: list[float],
    sample: bool = False
) -> float:

    validate_values(values)

    count = len(values)

    if sample and count < 2:

        raise ValueError(
            "Sample variance requires at least two values"
        )

    average = mean(values)

    squared_differences = (
        (value - average) ** 2
        for value in values
    )

    denominator = count - 1 if sample else count

    return math.fsum(
        squared_differences
    ) / denominator


def standard_deviation(
    values: list[float],
    sample: bool = False
) -> float:

    return math.sqrt(
        variance(values, sample)
    )


def normal_pdf(
    value: float,
    average: float,
    std: float
) -> float:

    validate_values([value, average, std])

    if std <= 0:

        raise ValueError(
            "Standard deviation must be positive"
        )

    coefficient = 1 / (
        std * math.sqrt(2 * math.pi)
    )

    exponent = -0.5 * (
        (value - average) / std
    ) ** 2

    return coefficient * math.exp(exponent)


def z_score(
    value: float,
    average: float,
    std: float
) -> float:

    validate_values([value, average, std])

    if std <= 0:

        raise ValueError(
            "Standard deviation must be positive"
        )

    return (value - average) / std