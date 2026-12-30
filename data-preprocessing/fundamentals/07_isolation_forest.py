import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


def main() -> None:

    rng = np.random.default_rng(42)

    # Generate typical transactions
    normal = rng.normal(
        loc=200,
        scale=30,
        size=(100, 1)
    )

    # Generate unusual transactions
    unusual = np.array([
        [1000],
        [2000],
        [5000]
    ])

    X = np.vstack([normal, unusual])

    model = IsolationForest(
        n_estimators=100,
        contamination=0.03,
        random_state=42
    )

    predictions = model.fit_predict(X)

    scores = model.decision_function(X)

    df = pd.DataFrame({
        "amount": X.ravel(),
        "prediction": predictions,
        "anomaly_score": -scores
    })

    df["is_outlier"] = (
        df["prediction"] == -1
    )

    print(df.tail(10))

    print("\nDetected anomalies:")

    print(df[df["is_outlier"]])


if __name__ == "__main__":
    main()