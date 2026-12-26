import numpy as np


def main() -> None:

    dataset = np.array([
        [1, 2],
        [2, 3],
        [3, 5],
        [4, 7],
        [5, 8]
    ], dtype=np.float64)

    # Step 1: Center the data
    centered = dataset - dataset.mean(axis=0)

    # Step 2: Calculate covariance matrix
    covariance = np.cov(
        centered,
        rowvar=False
    )

    # Step 3: Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    # Step 4: Sort eigenvalues descending
    indices = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[indices]

    eigenvectors = eigenvectors[:, indices]

    # Step 5: Select the first component
    principal_component = eigenvectors[:, :1]

    # Step 6: Project data
    transformed = centered @ principal_component

    explained_variance = (
        eigenvalues / eigenvalues.sum()
    )

    print("Original dataset:")
    print(dataset)

    print("Covariance matrix:")
    print(covariance)

    print("Eigenvalues:", eigenvalues)

    print("Eigenvectors:")
    print(eigenvectors)

    print("Explained variance:", explained_variance)

    print("Reduced dataset:")
    print(transformed)

    print("Original shape:", dataset.shape)

    print("Reduced shape:", transformed.shape)


if __name__ == "__main__":
    main()