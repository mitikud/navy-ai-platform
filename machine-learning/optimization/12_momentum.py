def main():

    weight = -5.0

    velocity = 0.0

    learning_rate = 0.1

    beta = 0.9

    for _ in range(300):

        gradient = 2 * (weight - 3)

        velocity = (
            beta * velocity
            + (1 - beta) * gradient
        )

        weight -= learning_rate * velocity

    print("Final weight:", weight)

    print("Final loss:", (weight - 3) ** 2)


if __name__ == "__main__":
    main()