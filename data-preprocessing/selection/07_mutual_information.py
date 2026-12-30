import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    mutual_info_classif
)


def main() -> None:

    rng = np.random.default_rng(42)

    deviation = rng.uniform(
        -10, 10, 2000
    )

    noise = rng.normal(
        0, 1, 2000
    )

    # Nonlinear target relationship
    y = (
        np.abs(deviation) > 7
    ).astype(int)

    X = pd.DataFrame({
        "deviation": deviation,
        "random_noise": noise
    })

    scores = mutual_info_classif(
        X,
        y,
        random_state=42
    )

    report = pd.DataFrame({
        "feature": X.columns,
        "mutual_information": scores,
        "pearson_correlation": [
            X[column].corr(pd.Series(y))
            for column in X.columns
        ]
    })

    print(report.sort_values(
        "mutual_information",
        ascending=False
    ))


if __name__ == "__main__":
    main()