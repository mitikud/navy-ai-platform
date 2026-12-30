import pandas as pd

from sklearn.feature_selection import (
    SelectKBest,
    f_classif
)


def main() -> None:

    X = pd.DataFrame({
        "amount": [
            100, 150, 200, 250,
            2000, 2500, 3000, 5000
        ],
        "count_1h": [
            1, 2, 1, 3, 10, 15, 20, 25
        ],
        "customer_age": [
            25, 40, 35, 50, 30, 45, 55, 20
        ]
    })

    y = [0, 0, 0, 0, 1, 1, 1, 1]

    selector = SelectKBest(
        score_func=f_classif,
        k=2
    )

    selector.fit(X, y)

    report = pd.DataFrame({
        "feature": X.columns,
        "f_score": selector.scores_,
        "p_value": selector.pvalues_
    })

    print(report.sort_values(
        "f_score",
        ascending=False
    ))

    print("\nSelected features:")
    print(selector.get_feature_names_out())


if __name__ == "__main__":
    main()