def hypothesis(
    x: float,
    weight: float,
    bias: float
) -> float:

    return weight * x + bias


def main() -> None:

    prediction = hypothesis(
        x=5,
        weight=150,
        bias=50
    )

    print("Predicted amount:", prediction)


if __name__ == "__main__":
    main()