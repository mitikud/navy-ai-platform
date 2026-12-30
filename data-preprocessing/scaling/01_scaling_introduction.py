import numpy as np

from sklearn.preprocessing import StandardScaler


def main() -> None:

    X = np.array([
        [25, 45000, 650, 1000],
        [35, 75000, 720, 5000],
        [45, 95000, 780, 9000],
        [55, 120000, 800, 15000]
    ], dtype=np.float64)

    print("Original dataset:")
    print(X)

    print("\nOriginal feature ranges:")
    print(np.ptp(X, axis=0))

    original_distance = np.linalg.norm(
        X[0] - X[1]
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    scaled_distance = np.linalg.norm(
        X_scaled[0] - X_scaled[1]
    )

    print("\nScaled dataset:")
    print(X_scaled.round(4))

    print("\nOriginal distance:")
    print(original_distance)

    print("\nScaled distance:")
    print(scaled_distance)


if __name__ == "__main__":
    main()