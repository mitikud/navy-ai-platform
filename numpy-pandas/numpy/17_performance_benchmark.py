import statistics
import timeit

import numpy as np


def main() -> None:

    size = 1_000_000

    python_values = list(range(size))

    numpy_values = np.arange(
        size,
        dtype=np.float64
    )

    def python_operation():

        return [
            value * 2
            for value in python_values
        ]

    def numpy_operation():

        return numpy_values * 2

    # Verify equivalent numerical results
    np.testing.assert_allclose(
        python_operation(),
        numpy_operation()
    )

    # Warm-up
    python_operation()
    numpy_operation()

    # Repeat the benchmark
    python_times = timeit.repeat(
        python_operation,
        repeat=5,
        number=3
    )

    numpy_times = timeit.repeat(
        numpy_operation,
        repeat=5,
        number=3
    )

    python_time = statistics.median(
        python_times
    ) / 3

    numpy_time = statistics.median(
        numpy_times
    ) / 3

    speedup = python_time / numpy_time

    print(f"Dataset size: {size:,}")

    print(
        f"Python execution: {python_time:.6f}s"
    )

    print(
        f"NumPy execution: {numpy_time:.6f}s"
    )

    print(f"Speedup: {speedup:.2f}x")

    print(
        f"NumPy buffer: {numpy_values.nbytes:,} bytes"
    )


if __name__ == "__main__":
    main()