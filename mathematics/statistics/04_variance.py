# 1. What is variance?
# Variance measures how spread out numerical observations are around their mean.

# Two datasets can have exactly the same mean but completely different distributions.

import math

def variance(
    values: list[float],
    sample: bool = False
) -> float:

    if not values:
        raise ValueError("Dataset cannot be empty")

    count = len(values)

    if sample and count < 2:
        raise ValueError(
            "Sample variance requires at least two values"
        )

    average = sum(values) / count

    squared_differences = [
        (value - average) ** 2
        for value in values
    ]

    denominator = count - 1 if sample else count

    return sum(squared_differences) / denominator

def standard_deviation(
    values: list[float],
    sample: bool = False
) -> float:

    return math.sqrt(
        variance(values, sample)
    )

if __name__ == "__main__":

    transactions = [100, 200, 300, 400, 500]

    print("Population:", variance(transactions))
    print("Population standard_deviation:", standard_deviation(transactions))

    print("Sample:", variance(transactions, sample=True))
    print("Sample standard_deviation:", standard_deviation(transactions, sample=True))