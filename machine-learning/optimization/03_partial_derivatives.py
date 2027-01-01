def objective(w, b):

    return w ** 2 + 3 * b ** 2


def derivative_weight(w):

    return 2 * w


def derivative_bias(b):

    return 6 * b


def main():

    w = 2
    b = 3

    print("Loss:", objective(w, b))

    print(
        "Weight derivative:",
        derivative_weight(w)
    )

    print(
        "Bias derivative:",
        derivative_bias(b)
    )


if __name__ == "__main__":
    main()