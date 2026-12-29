import numpy as np

from scipy.stats import boxcox, skew
from scipy.special import inv_boxcox


def main() -> None:

    rng = np.random.default_rng(42)

    amounts = rng.lognormal(
        mean=5,
        sigma=1.2,
        size=1000
    )

    transformed, lambda_value = boxcox(amounts)

    restored = inv_boxcox(
        transformed,
        lambda_value
    )

    print("Learned lambda:")
    print(lambda_value)

    print("\nOriginal skewness:")
    print(skew(amounts))

    print("\nTransformed skewness:")
    print(skew(transformed))

    np.testing.assert_allclose(
        restored,
        amounts
    )


if __name__ == "__main__":
    main()