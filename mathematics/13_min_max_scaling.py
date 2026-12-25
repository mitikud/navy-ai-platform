from statistics import mean


def min_max_scale(
    values: list[float]
) -> list[float]:

    if not values:
        raise ValueError("Dataset cannot be empty")

    minimum = min(values)

    maximum = max(values)

    data_range = maximum - minimum

    # Handle constant features
    if data_range == 0:
        return [0.0 for _ in values]

    return [
        (value - minimum) / data_range
        for value in values
    ]

def inverse_min_max(
    value: float,
    minimum: float,
    maximum: float
) -> float:

    return (
        value * (maximum - minimum)
        + minimum
    )

if __name__ == "__main__":

    incomes = [
        45000,
        75000,
        110000,
        150000
    ]

    scaled = min_max_scale(incomes)

    for original, normalized in zip(
        incomes,
        scaled
    ):

        print(
            f"{original} -> {normalized:.6f}"
        )
    print(f"{mean(scaled)}")


    