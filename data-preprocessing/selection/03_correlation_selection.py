import pandas as pd


def main() -> None:

    X = pd.DataFrame({
        "amount_cents": [
            10000, 20000, 50000, 100000, 200000
        ],
        "count_1h": [1, 3, 2, 10, 4],
        "new_device": [0, 1, 0, 0, 1]
    })

    X["amount_dollars"] = (
        X["amount_cents"] / 100
    )

    correlation = X.corr().abs()

    threshold = 0.95

    selected = []
    removed = []

    # Keep the first feature in each correlated group.
    for column in X.columns:

        redundant = any(
            correlation.loc[column, previous]
            >= threshold
            for previous in selected
        )

        if redundant:
            removed.append(column)
        else:
            selected.append(column)

    print("Correlation matrix:")
    print(correlation.round(4))

    print("\nSelected features:")
    print(selected)

    print("\nRemoved features:")
    print(removed)

    print("\nFinal dataset:")
    print(X[selected])


if __name__ == "__main__":
    main()