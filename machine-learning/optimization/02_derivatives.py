def function(x):

    return x ** 2


def analytical_derivative(x):

    return 2 * x


def numerical_derivative(x, h=1e-5):

    return (
        function(x + h)
        - function(x - h)
    ) / (2 * h)


def main():

    x = 3.0

    print(
        "Analytical:",
        analytical_derivative(x)
    )

    print(
        "Numerical:",
        numerical_derivative(x)
    )


if __name__ == "__main__":
    main()