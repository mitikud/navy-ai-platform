import numpy as np


def main() -> None:

    # Legacy approach
    # np.random.seed(42)

    # Modern recommended approach
    rng = np.random.default_rng(42)

    # Random floating-point values
    print("Random floats:")
    print(rng.random(5))

    # Random customer ages: 18 through 80
    ages = rng.integers(
        low=18,
        high=81,
        size=10
    )

    print("Customer ages:", ages)

    # Random credit scores: 300 through 850
    credit_scores = rng.integers(
        low=300,
        high=851,
        size=10
    )

    print("Credit scores:", credit_scores)

    # Generate a matrix of random values
    matrix = rng.random(
        size=(3, 4)
    )

    print("Random matrix:")
    print(matrix)

    print("Matrix shape:", matrix.shape)

    # Random three-dimensional tensor
    tensor = rng.random(
        size=(2, 3, 4)
    )

    print("Tensor:")
    print(tensor)

    print("Tensor shape:", tensor.shape)


if __name__ == "__main__":
    main()