import pandas as pd

from sklearn.feature_selection import (
    SelectKBest,
    chi2
)


def main() -> None:

    X = pd.DataFrame({
        "new_device": [0, 0, 1, 0, 1, 1, 0, 1],
        "foreign": [0, 0, 0, 1, 1, 1, 0, 1],
        "mobile": [1, 0, 1, 0, 1, 0, 1, 0],
        "count_1h": [1, 2, 10, 1, 20, 15, 2, 30]
    })

    y = [0, 0, 1, 0, 1, 1, 0, 1]

    selector = SelectKBest(
        score_func=chi2,
        k=2
    )

    selector.fit(X, y)

    report = pd.DataFrame({
        "feature": X.columns,
        "chi_square": selector.scores_,
        "p_value": selector.pvalues_,
        "selected": selector.get_support()
    })

    print(report.sort_values(
        "chi_square",
        ascending=False
    ))

    print("\nSelected features:")
    print(selector.get_feature_names_out())


if __name__ == "__main__":
    main()