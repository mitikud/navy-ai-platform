import pandas as pd

from sklearn.preprocessing import MinMaxScaler


def main() -> None:

    train = pd.DataFrame({
        "credit_score": [300, 500, 650, 720, 850]
    })

    test = pd.DataFrame({
        "credit_score": [200, 600, 900]
    })

    scaler = MinMaxScaler(
        feature_range=(0, 1),
        clip=False
    )

    print("Training data:")
    print(scaler.fit_transform(train))

    print("\nTesting data:")
    print(scaler.transform(test))

    print("\nTraining minimum:")
    print(scaler.data_min_)

    print("\nTraining maximum:")
    print(scaler.data_max_)

    clipped_scaler = MinMaxScaler(
        feature_range=(0, 1),
        clip=True
    )

    clipped_scaler.fit(train)

    print("\nClipped testing data:")
    print(clipped_scaler.transform(test))


if __name__ == "__main__":
    main()