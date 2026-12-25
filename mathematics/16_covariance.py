import math


def covariance(
    x: list[float],
    y: list[float],
    sample: bool = False
) -> float:

    if not x or len(x) != len(y):
        raise ValueError(
            "Invalid dataset dimensions"
        )

    count = len(x)

    if sample and count < 2:
        raise ValueError(
            "Sample requires at least two values"
        )

    mean_x = math.fsum(x) / count

    mean_y = math.fsum(y) / count

    products = (
        (a - mean_x) * (b - mean_y)
        for a, b in zip(x, y)
    )

    denominator = (
        count - 1 if sample else count
    )

    return math.fsum(products) / denominator


if __name__ == "__main__":

    income = [30, 40, 50, 60, 70]

    spending = [1, 2, 3, 4, 5]

    print(
        "Population covariance:",
        covariance(income, spending)
    )

    print(
        "Sample covariance:",
        covariance(
            income,
            spending,
            sample=True
        )
    )