def mean(values: list[float]) -> float:

    if not values:
        raise ValueError("Dataset cannot be empty")

    total = sum(values)

    count = len(values)

    return total / count


if __name__ == "__main__":

    transactions = [100, 200, 300, 400, 500]

    result = mean(transactions)

    print(f"Average transaction: ${result:.2f}")