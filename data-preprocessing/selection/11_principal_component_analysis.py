import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main() -> None:

    rng = np.random.default_rng(42)

    income = rng.normal(
        75000, 15000, 1000
    )

    X = pd.DataFrame({
        "income": income,
        "monthly_income": income / 12,
        "balance": income * 0.2
                   + rng.normal(0, 1000, 1000),
        "spending": income * 0.05
                    + rng.normal(0, 500, 1000),
        "credit_score": rng.normal(
            700, 50, 1000
        )
    })

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    pca = PCA(
        n_components=0.95,
        svd_solver="full"
    )

    transformed = pca.fit_transform(
        X_scaled
    )

    print("Original shape:")
    print(X.shape)

    print("\nReduced shape:")
    print(transformed.shape)

    print("\nExplained variance ratios:")
    print(pca.explained_variance_ratio_)

    print("\nCumulative explained variance:")
    print(np.cumsum(
        pca.explained_variance_ratio_
    ))

    print("\nPrincipal components:")
    print(pd.DataFrame(
        pca.components_,
        columns=X.columns
    ))

    reconstructed = pca.inverse_transform(
        transformed
    )

    error = np.mean(
        (X_scaled - reconstructed) ** 2
    )

    print("\nReconstruction error:")
    print(error)


if __name__ == "__main__":
    main()