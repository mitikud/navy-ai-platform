import math


def standardize(
    values: list[float]
) -> list[float]:

    if not values:
        raise ValueError("Dataset cannot be empty")

    average = math.fsum(values) / len(values)

    variance = math.fsum(
        (value - average) ** 2
        for value in values
    ) / len(values)

    std = math.sqrt(variance)

    if std == 0:
        return [0.0 for _ in values]

    return [
        (value - average) / std
        for value in values
    ]
def inverse_standardize(
    value: float,
    average: float,
    std: float
) -> float:

    return value * std + average

if __name__ == "__main__":

    values = [100, 200, 300, 400, 500]

    for value in standardize(values):

        print(f"{value:.6f}")