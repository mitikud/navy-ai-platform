import pandas as pd


def main() -> None:

    train = pd.Series([
        100, 120, 130, 140, 150,
        160, 180, 200, 5000
    ])

    test = pd.Series([
        50, 150, 300, 10000
    ])

    # Learn boundaries from training data
    lower = train.quantile(0.05)

    upper = train.quantile(0.95)

    # Apply the same boundaries
    train_clipped = train.clip(lower, upper)

    test_clipped = test.clip(lower, upper)

    print("Lower boundary:", lower)

    print("Upper boundary:", upper)

    print("\nTraining data:")

    print(pd.DataFrame({
        "original": train,
        "clipped": train_clipped
    }))

    print("\nTesting data:")

    print(pd.DataFrame({
        "original": test,
        "clipped": test_clipped
    }))


if __name__ == "__main__":
    main()