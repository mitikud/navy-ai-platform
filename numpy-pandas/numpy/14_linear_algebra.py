import numpy as np


def main() -> None:

    vector = np.array([3, 4])

    print("L1 norm:", np.linalg.norm(vector, ord=1))
    print("L2 norm:", np.linalg.norm(vector))
    print("Maximum norm:", np.linalg.norm(vector, ord=np.inf))

    normalized = vector / np.linalg.norm(vector)

    print("Normalized:", normalized)

    A = np.array([
        [2, 1],
        [1, 3]
    ], dtype=np.float64)

    b = np.array([5, 6])

    print("Determinant:", np.linalg.det(A))

    print("Matrix rank:", np.linalg.matrix_rank(A))

    inverse = np.linalg.inv(A)

    print("Inverse:")
    print(inverse)

    print("Identity verification:")
    print(A @ inverse)

    solution = np.linalg.solve(A, b)

    print("Solution:", solution)

    print("Solution verification:", A @ solution)

    # Singular matrix
    singular = np.array([
        [1, 2],
        [2, 4]
    ])

    print(
        "Singular matrix rank:",
        np.linalg.matrix_rank(singular)
    )

    print("Pseudoinverse:")
    print(np.linalg.pinv(singular))


if __name__ == "__main__":
    main()