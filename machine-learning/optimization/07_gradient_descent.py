def objective(w):

    return (w - 3) ** 2


def gradient(w):

    return 2 * (w - 3)


def main():

    weight = 0.0

    learning_rate = 0.1

    epochs = 100

    for epoch in range(epochs):

        grad = gradient(weight)

        weight -= learning_rate * grad

        if epoch % 10 == 0:

            print(
                f"Epoch={epoch + 1:3d}, "
                f"Weight={weight:.6f}, "
                f"Loss={objective(weight):.8f}"
            )

    print("Final weight:", weight)


if __name__ == "__main__":
    main()