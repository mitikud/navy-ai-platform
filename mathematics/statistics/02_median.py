def median(values: list[float]) -> float:

    if not values:
        raise ValueError("Dataset cannot be empty")

    # Sort without modifying the original list
    ordered = sorted(values)

    count = len(ordered)

    middle = count // 2

    # Odd number of observations
    if count % 2 == 1:

        return ordered[middle]

    # Even number of observations
    return (
        ordered[middle - 1] +
        ordered[middle]
    ) / 2


if __name__ == "__main__":

    print(median([500, 100, 300, 200, 400]))

    print(median([100, 200, 300, 400]))