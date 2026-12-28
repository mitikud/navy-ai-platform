import numpy as np


def main() -> None:

    amounts = np.array([
        100, 200, 300, 400, 500
    ], dtype=np.float64)

    print("Mean:", np.mean(amounts))
    print("Median:", np.median(amounts))
    print("Minimum:", np.min(amounts))
    print("Maximum:", np.max(amounts))
    print("Range:", np.ptp(amounts))

    print("Population variance:", np.var(amounts))
    print("Sample variance:", np.var(amounts, ddof=1))

    print("Standard deviation:", np.std(amounts))

    print(
        "Percentiles:",
        np.percentile(amounts, [25, 50, 75])
    )

    outlier_data = np.array([
        100, 200, 300, 400, 500, 10000
    ])

    q1, q3 = np.percentile(
        outlier_data,
        [25, 75]
    )

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = outlier_data[
        (outlier_data < lower) |
        (outlier_data > upper)
    ]

    print("IQR:", iqr)
    print("Outliers:", outliers)

    customers = np.array([
        [25, 45000, 650],
        [35, 75000, 720],
        [45, 95000, 780],
        [55, 120000, 800]
    ])

    print("Feature means:", customers.mean(axis=0))

    print("Covariance matrix:")
    print(np.cov(customers, rowvar=False))

    print("Correlation matrix:")
    print(np.corrcoef(customers, rowvar=False))

    missing_data = np.array([
        100, np.nan, 300
    ])

    print("Ordinary mean:", np.mean(missing_data))

    print("NaN-aware mean:", np.nanmean(missing_data))

    scores = np.array([0.8, 0.6, 0.9])

    weights = np.array([0.5, 0.3, 0.2])

    print(
        "Weighted average:",
        np.average(scores, weights=weights)
    )


if __name__ == "__main__":
    main()