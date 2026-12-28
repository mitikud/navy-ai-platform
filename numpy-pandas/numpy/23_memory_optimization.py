import numpy as np


def main() -> None:

    size = 1_000_000

    data_types = [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64
    ]

    for dtype in data_types:

        values = np.zeros(
            size,
            dtype=dtype
        )

        print(
            f"{values.dtype}: "
            f"{values.nbytes:,} bytes"
        )

    # Integer overflow demonstration
    small_integers = np.array(
        [120, 125, 127],
        dtype=np.int8
    )

    print(
        "Integer overflow:",
        small_integers + np.int8(10)
    )

    # Numerical precision
    float32 = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32
    )

    float64 = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float64
    )

    print("Float32 sum:", float32.sum())

    print("Float64 sum:", float64.sum())

    # Memory layout
    matrix = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ], dtype=np.int32)

    print("Matrix strides:", matrix.strides)

    print(
        "C contiguous:",
        matrix.flags.c_contiguous
    )

    fortran_matrix = np.asfortranarray(
        matrix
    )

    print(
        "Fortran strides:",
        fortran_matrix.strides
    )

    print(
        "Fortran contiguous:",
        fortran_matrix.flags.f_contiguous
    )

    # Reuse an existing output buffer
    amounts = np.array(
        [100, 200, 300],
        dtype=np.float64
    )

    fees = np.empty_like(amounts)

    np.multiply(
        amounts,
        0.02,
        out=fees
    )

    print("Fees:", fees)


if __name__ == "__main__":
    main()