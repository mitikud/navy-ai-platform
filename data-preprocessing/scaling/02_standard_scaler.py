import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


def main() -> None:

    train = pd.DataFrame({
        "age": [25, 35, 45, 55],
        "income": [45000, 75000, 95000, 120000]
    })

    test = pd.DataFrame({
        "age": [30, 60],
        "income": [60000, 150000]
    })

    scaler = StandardScaler()

    X_train = scaler.fit_transform(train)

    X_test = scaler.transform(test)

    print("Learned means:")
    print(scaler.mean_)

    print("\nLearned standard deviations:")
    print(scaler.scale_)

    print("\nScaled training data:")
    print(X_train.round(4))

    print("\nScaled testing data:")
    print(X_test.round(4))

    print("\nTraining mean after scaling:")
    print(X_train.mean(axis=0))

    print("\nTraining standard deviation:")
    print(X_train.std(axis=0))

    restored = scaler.inverse_transform(X_test)

    print("\nRestored testing data:")
    print(restored)

    np.testing.assert_allclose(
        restored,
        test.to_numpy()
    )


if __name__ == "__main__":
    main()