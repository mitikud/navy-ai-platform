import numpy as np

from scipy.stats import skew
from sklearn.preprocessing import QuantileTransformer


def main() -> None:

    rng = np.random.default_rng(42)

    train = rng.lognormal(
        mean=5,
        sigma=1.5,
        size=(1000, 1)
    )

    test = np.array([
        [10],
        [100],
        [1000],
        [10000]
    ])

    uniform = QuantileTransformer(
        n_quantiles=100,
        output_distribution="uniform",
        random_state=42
    )

    normal = QuantileTransformer(
        n_quantiles=100,
        output_distribution="normal",
        random_state=42
    )

    X_uniform = uniform.fit_transform(train)

    X_normal = normal.fit_transform(train)

    print("Original skewness:")
    print(skew(train.ravel()))

    print("\nUniform transformed skewness:")
    print(skew(X_uniform.ravel()))

    print("\nNormal transformed skewness:")
    print(skew(X_normal.ravel()))

    print("\nUniform test values:")
    print(uniform.transform(test))

    print("\nNormal test values:")
    print(normal.transform(test))


if __name__ == "__main__":
    main()