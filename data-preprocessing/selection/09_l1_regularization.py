import numpy as np
import pandas as pd
from navy_ai.sklearn_compat import (
    create_l1_logistic_regression
)
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectFromModel
# from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main() -> None:

    X, y = make_classification(
        n_samples=1500,
        n_features=15,
        n_informative=4,
        n_redundant=2,
        random_state=42
    )

    X_scaled = StandardScaler().fit_transform(X)

    # model = LogisticRegression(
    # l1_ratio=1.0,
    # solver="saga",
    # alpha=10.0,
    # max_iter=10000,
    # tol=1e-4,
    # random_state=42
    # )

    model = create_l1_logistic_regression(
        regularization_c=0.1,
        random_state=42
    )

    model.fit(X_scaled, y)

    selector = SelectFromModel(
        model,
        prefit=True,
        threshold=1e-6
    )

    report = pd.DataFrame({
        "feature": [
            f"feature_{i}"
            for i in range(X.shape[1])
        ],
        "coefficient": model.coef_[0],
        "importance": np.abs(model.coef_[0]),
        "selected": selector.get_support()
    })

    print(report.sort_values(
        "importance",
        ascending=False
    ))


if __name__ == "__main__":
    main()