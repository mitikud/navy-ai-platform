import numpy as np


def main() -> None:

    values = np.arange(1, 13)

    print("Original:", values)

    matrix = values.reshape(3, 4)

    print("Matrix:")
    print(matrix)

    print("Matrix shape:", matrix.shape)

    # Automatically infer one dimension
    inferred = values.reshape(-1, 3)

    print("Inferred:", inferred)
    print("Inferred shape:", inferred.shape)

    # Three-dimensional tensor
    tensor = values.reshape(2, 2, 3)

    print("Tensor:")
    print(tensor)

    # Flatten the matrix
    print("Flatten:", matrix.flatten())
    print("Ravel:", matrix.ravel())
    print("Reshape:", matrix.reshape(-1))

    # Transpose
    print("Transposed:")
    print(matrix.T)

    print("Transposed shape:", matrix.T.shape)

    # Add a batch dimension
    customer = np.array([
        25, 45000, 650
    ])

    batch = np.expand_dims(customer, axis=0)

    print("Customer shape:", customer.shape)
    print("Batch shape:", batch.shape)

    # Remove the batch dimension
    restored = np.squeeze(batch, axis=0)

    print("Restored shape:", restored.shape)


if __name__ == "__main__":
    main()