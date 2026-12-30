import pandas as pd

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier


def main() -> None:

    X, y = make_classification(
        n_samples=2000,
        n_features=10,
        n_informative=4,
        n_redundant=2,
        random_state=42
    )

    columns = [
        f"feature_{i}"
        for i in range(X.shape[1])
    ]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=1
    )

    model.fit(X, y)

    report = pd.DataFrame({
        "feature": columns,
        "importance": model.feature_importances_
    })

    report = report.sort_values(
        "importance",
        ascending=False
    )

    print(report)

    print("\nTop five features:")
    print(report.head(5))


if __name__ == "__main__":
    main()