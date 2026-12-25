import math


def percentile(
    values: list[float],
    p: float
) -> float:

    if not values:
        raise ValueError("Dataset cannot be empty")

    if not 0 <= p <= 100:
        raise ValueError(
            "Percentile must be between 0 and 100"
        )

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * p / 100

    lower = math.floor(position)

    upper = math.ceil(position)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction
        * (ordered[upper] - ordered[lower])
    )


def robust_scale(
    values: list[float]
) -> list[float]:

    q1 = percentile(values, 25)

    median = percentile(values, 50)

    q3 = percentile(values, 75)

    iqr = q3 - q1

    if iqr == 0:
        iqr = 1.0

    return [
        (value - median) / iqr
        for value in values
    ]


if __name__ == "__main__":

    transactions = [
        100, 200, 300,
        400, 500, 10000
    ]

    print("Q1:", percentile(transactions, 25))

    print("Median:", percentile(transactions, 50))

    print("Q3:", percentile(transactions, 75))

    print("Scaled:", robust_scale(transactions))