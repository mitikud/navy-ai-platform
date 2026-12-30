import pandas as pd

from sklearn.feature_selection import VarianceThreshold


def main() -> None:

    X = pd.DataFrame({
        "amount": [100, 200, 500, 1000, 2000],
        "count_1h": [1, 2, 3, 5, 10],
        "constant_feature": [1, 1, 1, 1, 1],
        "rare_event": [0, 0, 0, 0, 1]
    })

    selector = VarianceThreshold(
        threshold=0.0
    )

    transformed = selector.fit_transform(X)

    selected = selector.get_feature_names_out()

    print("Feature variances:")
    print(pd.Series(
        selector.variances_,
        index=X.columns
    ))

    print("\nSelected features:")
    print(selected)

    print("\nTransformed dataset:")
    print(pd.DataFrame(
        transformed,
        columns=selected
    ))


if __name__ == "__main__":
    main()