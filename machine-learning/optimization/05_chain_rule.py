def forward(x):

    z = 3 * x + 2

    loss = z ** 2

    return z, loss


def backward(x):

    z, _ = forward(x)

    dloss_dz = 2 * z

    dz_dx = 3

    return dloss_dz * dz_dx


def main():

    x = 2

    z, loss = forward(x)

    print("Intermediate value:", z)

    print("Loss:", loss)

    print("Gradient:", backward(x))


if __name__ == "__main__":
    main()