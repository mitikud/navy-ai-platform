import math

from collections import Counter


def mean(values: list[float]) -> float:

    if not values:
        raise ValueError("Dataset cannot be empty")

    return math.fsum(values) / len(values)


def median(values: list[float]) -> float:

    if not values:
        raise ValueError("Dataset cannot be empty")

    ordered = sorted(values)

    middle = len(ordered) // 2

    if len(ordered) % 2 == 1:
        return ordered[middle]

    return (
        ordered[middle - 1] +
        ordered[middle]
    ) / 2


def mode(values: list[float]) -> list[float]:

    if not values:
        raise ValueError("Dataset cannot be empty")

    frequencies = Counter(values)

    maximum = max(frequencies.values())

    return [
        value
        for value, count in frequencies.items()
        if count == maximum
    ]


def variance(values: list[float]) -> float:

    average = mean(values)

    return math.fsum(
        (value - average) ** 2
        for value in values
    ) / len(values)


def standard_deviation(
    values: list[float]
) -> float:

    return math.sqrt(variance(values))


def z_score(
    value: float,
    average: float,
    std: float
) -> float:

    if std <= 0:
        raise ValueError(
            "Standard deviation must be positive"
        )

    return (value - average) / std


if __name__ == "__main__":

    transactions = [
        100, 200, 300, 400, 500
    ]

    average = mean(transactions)

    std = standard_deviation(transactions)

    print("Mean:", average)

    print("Median:", median(transactions))

    print("Mode:", mode(transactions))

    print("Variance:", variance(transactions))

    print("Standard deviation:", std)

    print("Z-score:", z_score(1000, average, std))