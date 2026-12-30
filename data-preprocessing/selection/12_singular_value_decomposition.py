import numpy as np

from sklearn.decomposition import TruncatedSVD


def main() -> None:

    X = np.array([
        [5, 3, 0, 1],
        [4, 0, 0, 1],
        [1, 1, 0, 5],
        [1, 0, 0, 4],
        [0, 1, 5, 4]
    ], dtype=np.float64)

    U, singular_values, VT = np.linalg.svd(
        X,
        full_matrices=False
    )

    print("Original matrix:")
    print(X)

    print("\nSingular values:")
    print(singular_values)

    k = 2

    reconstructed = (
        U[:, :k]
        @ np.diag(singular_values[:k])
        @ VT[:k, :]
    )

    print("\nRank-2 approximation:")
    print(reconstructed.round(4))

    print("\nReconstruction error:")
    print(np.linalg.norm(
        X - reconstructed
    ))

    reducer = TruncatedSVD(
        n_components=2,
        random_state=42
    )

    reduced = reducer.fit_transform(X)

    print("\nReduced matrix:")
    print(reduced.round(4))

    print("\nReduced shape:")
    print(reduced.shape)


if __name__ == "__main__":
    main()