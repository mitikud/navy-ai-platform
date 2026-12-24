from collections import Counter


def mode(values: list) -> list:

    if not values:
        raise ValueError("Dataset cannot be empty")

    frequencies = Counter(values)

    highest_frequency = max(
        frequencies.values()
    )

    return [
        value
        for value, count in frequencies.items()
        if count == highest_frequency
    ]


if __name__ == "__main__":

    categories = [
        "GROCERY",
        "GROCERY",
        "FUEL",
        "RESTAURANT",
        "GROCERY",
        "FUEL"
    ]

    print(mode(categories))