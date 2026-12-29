import numpy as np
import pandas as pd


def main() -> None:

    amounts = np.array([
        0, 10, 100, 1000, 10000, 100000
    ], dtype=np.float64)

    transformed = np.log1p(amounts)

    restored = np.expm1(transformed)

    result = pd.DataFrame({
        "original": amounts,
        "log_transformed": transformed,
        "restored": restored
    })

    print(result.round(4))

    np.testing.assert_allclose(
        restored,
        amounts
    )


if __name__ == "__main__":
    main()