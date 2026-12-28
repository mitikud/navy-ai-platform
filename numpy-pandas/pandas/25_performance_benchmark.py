from time import perf_counter
from statistics import median

import numpy as np
import pandas as pd


def benchmark(operation, repeats=3):

    durations = []

    for _ in range(repeats):

        start = perf_counter()

        operation()

        durations.append(
            perf_counter() - start
        )

    return median(durations)


def main() -> None:

    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "amount_cents": rng.integers(
            100,
            1000000,
            size=500000
        )
    })

    def python_loop():

        return [
            amount / 100
            for amount in df["amount_cents"]
        ]

    def pandas_apply():

        return df["amount_cents"].apply(
            lambda amount: amount / 100
        )

    def vectorized():

        return df["amount_cents"] / 100

    # Verify equivalent numerical results
    np.testing.assert_allclose(
        python_loop(),
        vectorized().to_numpy()
    )

    np.testing.assert_allclose(
        pandas_apply().to_numpy(),
        vectorized().to_numpy()
    )

    loop_time = benchmark(python_loop)

    apply_time = benchmark(pandas_apply)

    vector_time = benchmark(vectorized)

    print(f"Rows: {len(df):,}")

    print(
        f"Python loop: {loop_time:.6f} seconds"
    )

    print(
        f"Pandas apply: {apply_time:.6f} seconds"
    )

    print(
        f"Vectorized: {vector_time:.6f} seconds"
    )

    print(
        "Vectorization speedup:",
        round(loop_time / vector_time, 2),
        "times"
    )

    print("\nMemory usage:")

    print(
        df.memory_usage(deep=True)
    )


if __name__ == "__main__":
    main()