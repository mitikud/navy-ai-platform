import numpy as np


def main() -> None:

    A = np.array([
        [1, 2],
        [3, 4]
    ])

    B = np.array([
        [5, 6],
        [7, 8]
    ])

    print("Addition:")
    print(A + B)

    print("Element-wise multiplication:")
    print(A * B)

    print("Matrix multiplication:")
    print(A @ B)

    print("Transpose:")
    print(A.T)

    print("Trace:", np.trace(A))

    X = np.array([
        [0.8, 0.4, 0.6],
        [0.3, 0.9, 0.2]
    ])

    W = np.array([
        [0.5, 0.2],
        [-0.2, 0.7],
        [0.9, -0.3]
    ])

    b = np.array([0.1, 0.2])

    Z = X @ W + b

    output = np.exp(
        -np.logaddexp(0, -Z)
    )

    print("Input shape:", X.shape)
    print("Weight shape:", W.shape)
    print("Bias shape:", b.shape)

    print("Weighted output:")
    print(Z)

    print("Activated output:")
    print(output)


if __name__ == "__main__":
    main()