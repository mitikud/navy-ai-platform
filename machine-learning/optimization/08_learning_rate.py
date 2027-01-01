def train(learning_rate, epochs=30):

    weight = 0.0

    for _ in range(epochs):

        gradient = 2 * (weight - 3)

        weight -= learning_rate * gradient

    return weight, (weight - 3) ** 2


def main():

    for rate in [0.001, 0.01, 0.1, 0.5, 1.0, 1.1]:

        weight, loss = train(rate)

        print(
            f"Rate={rate:.3f}, "
            f"Weight={weight:.6f}, "
            f"Loss={loss:.6f}"
        )


if __name__ == "__main__":
    main()