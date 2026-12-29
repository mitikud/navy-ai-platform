import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


def main() -> None:

    rng = np.random.default_rng(42)

    train = pd.DataFrame({
        "amount": rng.lognormal(5, 0.5, 1000),

        "transaction_count": rng.poisson(3, 1000),

        "new_device": rng.binomial(1, 0.1, 1000),

        "foreign_transaction": rng.binomial(
            1, 0.05, 1000
        )
    })

    test = pd.DataFrame({
        "amount": [200, 250, 300],

        "transaction_count": [2, 25, 50],

        "new_device": [0, 1, 1],

        "foreign_transaction": [0, 1, 1]
    })

    model = IsolationForest(
        n_estimators=100,
        contamination=0.02,
        random_state=42
    )

    model.fit(train)

    result = test.copy()

    result["is_outlier"] = (
        model.predict(test) == -1
    )

    result["anomaly_score"] = (
        -model.decision_function(test)
    )

    print(result)


if __name__ == "__main__":
    main()