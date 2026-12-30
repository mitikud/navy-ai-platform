import numpy as np
import pandas as pd

from scipy.stats import yeojohnson, skew
from sklearn.preprocessing import PowerTransformer


def main() -> None:

    values = np.array([
        -10000, -500, -100,
        0, 100, 200, 500,
        1000, 5000, 50000
    ], dtype=np.float64)

    transformed, lambda_value = (
        yeojohnson(values)
    )

    print("Learned lambda:")
    print(lambda_value)

    print("\nOriginal skewness:")
    print(skew(values))

    print("\nTransformed skewness:")
    print(skew(transformed))

    print(pd.DataFrame({
        "original": values,
        "transformed": transformed
    }))

    transformer = PowerTransformer(
        method="yeo-johnson",
        standardize=False
    )

    X = values.reshape(-1, 1)

    result = transformer.fit_transform(X)

    restored = transformer.inverse_transform(
        result
    )

    np.testing.assert_allclose(
        restored,
        X,
        atol=1e-7
    )


if __name__ == "__main__":
    main()