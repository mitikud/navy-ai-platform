import math


def pearson_correlation(
    x: list[float],
    y: list[float]
) -> float:

    if len(x) < 2 or len(x) != len(y):
        raise ValueError(
            "Invalid dataset dimensions"
        )

    mean_x = math.fsum(x) / len(x)

    mean_y = math.fsum(y) / len(y)

    centered_x = [
        value - mean_x
        for value in x
    ]

    centered_y = [
        value - mean_y
        for value in y
    ]

    numerator = math.fsum(
        a * b
        for a, b in zip(
            centered_x,
            centered_y
        )
    )

    denominator = (
        math.sqrt(
            math.fsum(a ** 2 for a in centered_x)
        )
        * math.sqrt(
            math.fsum(b ** 2 for b in centered_y)
        )
    )

    if denominator == 0:
        raise ValueError(
            "Correlation is undefined for constant features"
        )

    result = numerator / denominator

    # Handle small floating-point errors
    return max(-1.0, min(1.0, result))


if __name__ == "__main__":

    income = [30, 40, 50, 60, 70]

    spending = [1, 2, 3, 4, 5]

    debt = [5, 4, 3, 2, 1]

    print(
        "Income and spending:",
        pearson_correlation(income, spending)
    )

    print(
        "Income and debt:",
        pearson_correlation(income, debt)
    )