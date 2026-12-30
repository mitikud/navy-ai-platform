import numpy as np

from sklearn.preprocessing import Normalizer


def main() -> None:

    X = np.array([
        [3, 4],
        [6, 8],
        [1, 2],
        [0, 0]
    ], dtype=np.float64)

    l1 = Normalizer(norm="l1")

    l2 = Normalizer(norm="l2")

    X_l1 = l1.fit_transform(X)

    X_l2 = l2.fit_transform(X)

    print("Original vectors:")
    print(X)

    print("\nL1 normalized vectors:")
    print(X_l1.round(4))

    print("\nL2 normalized vectors:")
    print(X_l2.round(4))

    print("\nL2 magnitudes:")
    print(np.linalg.norm(X_l2, axis=1))

    print("\nCosine similarity using dot product:")

    print(np.dot(X_l2[0], X_l2[1]))


if __name__ == "__main__":
    main()