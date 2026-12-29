import numpy as np

from scipy.stats.mstats import winsorize


def main() -> None:

    amounts = np.array([
        10, 100, 120, 130, 140,
        150, 160, 180, 200, 5000
    ], dtype=np.float64)

    # Replace extreme observations in both tails
    result = winsorize(
        amounts,
        limits=(0.10, 0.10)
    )

    print("Original:", amounts)

    print("Winsorized:", np.asarray(result))

    print("Original mean:", amounts.mean())

    print("Winsorized mean:", result.mean())


if __name__ == "__main__":
    main()