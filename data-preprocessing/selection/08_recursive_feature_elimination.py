import pandas as pd

from sklearn.datasets import make_classification
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main() -> None:

    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=4,
        n_redundant=2,
        random_state=42
    )

    columns = [
        f"feature_{i}"
        for i in range(X.shape[1])
    ]

    X = pd.DataFrame(
        X,
        columns=columns
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    estimator = LogisticRegression(
        max_iter=2000,
        random_state=42
    )

    selector = RFE(
        estimator=estimator,
        n_features_to_select=4,
        step=1
    )

    selector.fit(X_scaled, y)

    report = pd.DataFrame({
        "feature": columns,
        "ranking": selector.ranking_,
        "selected": selector.support_
    })

    print(report.sort_values("ranking"))


if __name__ == "__main__":
    main()