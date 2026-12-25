import math

from navy_ai.statistics_math import (
    mean,
    standard_deviation,
    validate_values
)

def validate_pair(
    x: list[float],
    y: list[float]
) -> None:

    validate_values(x)

    validate_values(y)

    if len(x) != len(y):
        raise ValueError(
            "Features must have equal lengths"
        )

def covariance(
    x: list[float],
    y: list[float],
    sample: bool = False
) -> float:

    validate_pair(x, y)

    count = len(x)

    if sample and count < 2:
        raise ValueError(
            "Sample requires at least two observations"
        )

    mean_x = mean(x)

    mean_y = mean(y)

    denominator = (
        count - 1 if sample else count
    )

    return math.fsum(
        (a - mean_x) * (b - mean_y)
        for a, b in zip(x, y)
    ) / denominator

def pearson_correlation(
    x: list[float],
    y: list[float]
) -> float:

    validate_pair(x, y)

    if len(x) < 2:
        raise ValueError(
            "Correlation requires at least two observations"
        )

    std_x = standard_deviation(x)

    std_y = standard_deviation(y)

    if std_x == 0 or std_y == 0:
        raise ValueError(
            "Correlation is undefined for constant features"
        )

    result = covariance(x, y) / (
        std_x * std_y
    )

    return max(-1.0, min(1.0, result))

def correlation_matrix(
    features: dict[str, list[float]]
) -> dict[str, dict[str, float]]:

    if not features:
        raise ValueError("Features cannot be empty")

    return {
        name_x: {
            name_y: pearson_correlation(
                values_x,
                values_y
            )
            for name_y, values_y in features.items()
        }
        for name_x, values_x in features.items()
    }