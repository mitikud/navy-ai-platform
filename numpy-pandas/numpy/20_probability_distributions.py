import numpy as np


def summarize(
    name: str,
    values: np.ndarray
) -> None:

    print(f"\n--- {name} ---")

    print("Count:", values.size)
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Mean:", values.mean())
    print("Median:", np.median(values))
    print("Standard deviation:", values.std())

    print(
        "Percentiles:",
        np.percentile(values, [25, 50, 75, 95, 99])
    )


def main() -> None:

    rng = np.random.default_rng(42)

    uniform = rng.uniform(
        low=10,
        high=1000,
        size=10000
    )

    normal = rng.normal(
        loc=75000,
        scale=15000,
        size=10000
    )

    lognormal = rng.lognormal(
        mean=4.5,
        sigma=1.0,
        size=10000
    )

    summarize("Uniform distribution", uniform)

    summarize("Normal distribution", normal)

    summarize("Lognormal distribution", lognormal)


if __name__ == "__main__":
    main()