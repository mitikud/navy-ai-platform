import numpy as np
import pandas as pd

from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def main() -> None:

    rng = np.random.default_rng(42)

    normal = rng.normal(
        loc=[200, 5],
        scale=[30, 1],
        size=(100, 2)
    )

    unusual = np.array([
        [2000, 30],
        [5000, 50]
    ])

    X = np.vstack([normal, unusual])

    # LOF is distance-based, so scaling matters
    X_scaled = StandardScaler().fit_transform(X)

    model = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.02
    )

    predictions = model.fit_predict(X_scaled)

    df = pd.DataFrame(
        X,
        columns=["amount", "frequency"]
    )

    df["is_outlier"] = predictions == -1

    df["anomaly_score"] = (
        -model.negative_outlier_factor_
    )

    print(df[df["is_outlier"]])


if __name__ == "__main__":
    main()