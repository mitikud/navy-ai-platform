import numpy as np

from sklearn.preprocessing import MaxAbsScaler


def main() -> None:

    X = np.array([
        [-500],
        [-250],
        [0],
        [100],
        [500]
    ], dtype=np.float64)

    scaler = MaxAbsScaler()

    result = scaler.fit_transform(X)

    print("Maximum absolute value:")
    print(scaler.max_abs_)

    print("\nScaled values:")
    print(result)

    print("\nRestored values:")
    print(scaler.inverse_transform(result))


if __name__ == "__main__":
    main()